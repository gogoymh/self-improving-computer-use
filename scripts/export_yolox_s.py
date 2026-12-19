"""Export Megvii YOLOX-S topology and seeded initialization for the native engine.

Requires the official YOLOX 0.3.0 checkout on PYTHONPATH. No pretrained weights.
"""

import argparse
import json
import operator
from pathlib import Path

import torch
from safetensors.torch import save_file
from torch import nn
from torch.fx import Tracer
from yolox.models import YOLOPAFPN, YOLOXHead
from yolox.models.network_blocks import BaseConv, Focus


class RawHead(nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone = YOLOPAFPN(0.33, 0.50)
        self.head = YOLOXHead(1, 0.50)
        for module in self.modules():
            if isinstance(module, nn.BatchNorm2d):
                module.eps, module.momentum = 1e-3, 0.03
        self.head.initialize_biases(0.01)

    def forward(self, x):
        features = self.backbone(x)
        outputs = []
        for i in range(3):
            stem = self.head.stems[i](features[i])
            reg = self.head.reg_convs[i](stem)
            cls = self.head.cls_convs[i](stem)
            outputs.append(
                torch.cat(
                    [
                        self.head.reg_preds[i](reg),
                        self.head.obj_preds[i](reg),
                        self.head.cls_preds[i](cls),
                    ],
                    dim=1,
                )
            )
        return tuple(outputs)


class Blocks(Tracer):
    def is_leaf_module(self, module, name):
        return isinstance(module, (Focus, BaseConv)) or super().is_leaf_module(
            module, name
        )


def plan(model):
    ops = []
    indices = {}
    for n in Blocks().trace(model).nodes:
        if n.op == "placeholder":
            indices[n] = 0
            continue
        if n.op == "output":
            return dict(ops=ops, outputs=[indices[v] for v in n.args[0]])
        if n.op == "call_module":
            mod = model.get_submodule(n.target)
            spec = dict(input=indices[n.args[0]])
            if isinstance(mod, (BaseConv, Focus, nn.Conv2d)):
                focus = isinstance(mod, Focus)
                base = mod.conv if focus else mod
                bn = isinstance(base, BaseConv)
                conv = base.conv if bn else base
                spec.update(
                    op="conv",
                    name=n.target + (".conv" if focus else ""),
                    focus=focus,
                    normalized=bn,
                    stride=conv.stride[0],
                    pad=conv.padding[0],
                    groups=conv.groups,
                )
            elif isinstance(mod, nn.MaxPool2d):
                spec.update(op="pool", kernel=mod.kernel_size)
            elif isinstance(mod, nn.Upsample):
                spec.update(op="up")
            else:
                raise ValueError(mod)
        elif n.op == "call_function" and n.target == torch.cat:
            spec = dict(op="cat", inputs=[indices[v] for v in n.args[0]])
        elif n.op == "call_function" and n.target == operator.add:
            spec = dict(op="add", a=indices[n.args[0]], b=indices[n.args[1]])
        else:
            raise ValueError(n.format_node())
        ops.append(spec)
        indices[n] = len(ops)
    raise ValueError("missing head outputs")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--graph", type=Path, required=True)
    p.add_argument("--reference", type=Path)
    args = p.parse_args()
    torch.manual_seed(args.seed)
    torch.set_num_threads(2)
    model = RawHead().eval()
    graph = json.dumps(plan(model), indent=2) + "\n"
    if args.graph.exists() and args.graph.read_text() != graph:
        raise ValueError("graph differs")
    if not args.graph.exists():
        args.graph.write_text(graph)
    if args.output.exists():
        raise FileExistsError(args.output)
    save_file(
        {
            "yolox_s_v1." + k: v
            for k, v in model.state_dict().items()
            if not k.endswith("num_batches_tracked")
        },
        args.output,
    )
    if args.reference:
        with torch.no_grad():
            x = torch.randn(1, 3, 64, 64)
            tensors = {"input": x, **{f"level{i}": v for i, v in enumerate(model(x))}}
            save_file(tensors, args.reference)
    print(sum(p.numel() for p in model.parameters()), "trainable parameters")
