"""Pack `dump_activations` JSONL (opt-<split>.jsonl or zoom-<split>.jsonl) into compact .npz + meta JSON.

Usage: to_npz.py opt train val    or    to_npz.py zoom train val
"""
import json, os, sys

import numpy as np

root = os.environ.get("WSP_V2_CACHE", "data/cache/wsp-v2/").rstrip("/") + "/"
prefix = sys.argv[1]
for s in sys.argv[2:]:
    L, H, O, M = [], [], [], []
    for line in open(root + f"{prefix}-{s}.jsonl"):
        d = json.loads(line)
        n = d["num_options"]
        lg = np.full(8, -1e9, np.float32)
        lg[:n] = d["logits"]
        L.append(lg)
        H.append(np.asarray(d["last_hidden"], np.float16))
        oh = np.zeros((8, 2048), np.float16)
        oh[:n] = np.asarray(d["option_hiddens"], np.float16)
        O.append(oh)
        M.append(dict(kind=d["kind"], benchmark=d["benchmark"], sample_id=d["sample_id"],
                      correct=d["correct"], n=n, candidate=d.get("candidate")))
    np.savez(root + f"{prefix}-{s}.npz", logits=np.stack(L), last=np.stack(H), opts=np.stack(O))
    json.dump(M, open(root + f"{prefix}-{s}.npz.meta.json", "w"))
    print(prefix, s, len(M))
