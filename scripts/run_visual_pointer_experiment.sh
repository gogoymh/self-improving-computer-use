#!/usr/bin/env bash
# WCD-78. Run from the repository root, with a Metal build of sicu.
set -euo pipefail

stage=${1:?expected train, fit, val, or confirm}
work=${2:-target/wcd78}
sicu=${SICU_BINARY:-target/release/sicu}
base=${SICU_BASE_MODEL:-"$HOME/.cache/huggingface/hub/models--vllm-sr--d3.1-nano/snapshots/2235850e24a41221d669e87578e87f845dd3388b"}
vlx=${SICU_VLX_MODEL:-"$HOME/.cache/huggingface/hub/models--omlab--VLX-Decide-1.0-2B/snapshots/722d3d681936bdd8c662fde74d673a9407034d73"}
fit_benchmarks=screenspot-v2,screenspot-pro,osworld-g,multimodal-mind2web
benchmarks=$fit_benchmarks,ui-vision,venusbench-gd,omniact
manifest=reports/split-manifest-v2.json
data=data/benchmarks_v2
device=${SICU_DEVICE:-metal}
mkdir -p "$work"

verify_frozen_checkpoint() {
    local name=$1 path=$2
    jq -er --arg name "$name" \
        '.provenance.checkpoints[$name].files_sha256 | to_entries[] | "\(.value)  \(.key)"' \
        "$work/val-decision.json" | (cd "$path" && shasum -a 256 --check --quiet)
    if [[ -f "$path/pointer.safetensors" ]]; then
        jq -e --arg name "$name" \
            '.provenance.checkpoints[$name].files_sha256 | has("pointer.safetensors")' \
            "$work/val-decision.json" >/dev/null
    fi
}

case $stage in
    train)
        "$sicu" tune --base-model-dir "$base" --strategy finetune --mode lora_back \
            --epochs 1 --batch-size 8 --max-steps 32 --lora-rank 16 --learning-rate 0.0001 \
            --swapped-weight 4 --shortcut-final-pairs 1050 --use-vision \
            --grounding-mode zoom-shortlist --zoom-weight 0.7 --zoom-shortlist-k 8 \
            --zoom-early-exit 1.01 --zoom-verify-cap 0.75 --device "$device" \
            --data-root "$data" --benchmarks "$benchmarks" --split-manifest "$manifest" \
            --lora-save-epochs "$work/adapters" --lora-resume "$work/resume" --no-test \
            --out-dir "$work/accepted-lora" --report-out "$work/lora-val.json" \
            --recipe-out "$work/lora-recipe.json" --edit-id wcd78-visual
        ;;
    fit)
        adapter="$work/adapters/epoch-1.json"
        "$sicu" tune_apply --base-model-dir "$base" --recipe "$adapter" --out-dir "$work/lora" \
            > "$work/lora-schema.json"
        dump=(--model-dir "$work/lora" --data-root "$data" --benchmarks "$fit_benchmarks"
              --eval-split train --max-samples 64 --device "$device" --tokens-only)
        "$sicu" dump_activations "${dump[@]}" --out "$work/opt-train"
        "$sicu" dump_activations "${dump[@]}" --zoom-prompts --out "$work/zoom-train"
        export WSP_V2_CACHE="$work"
        python3 scripts/wsp_v2_fit/to_npz.py opt train
        python3 scripts/wsp_v2_fit/to_npz.py zoom train
        python3 scripts/wsp_v2_fit/fit_pointer.py --train-only --fit-manifest "$manifest" \
            --p 32 --l2 0.3 --swap 4 --steps 250 --lr 0.01 --factors-out "$work/pointer.npz"
        python3 - "$adapter" "$work/pointer-template.json" <<'PY'
import json
from pathlib import Path
import sys

adapter = json.loads(Path(sys.argv[1]).read_text())
template = {
    "schema_version": "wsp-edit-ir/1",
    "recipe_id": "wcd78-visual-pointer",
    "base_model": adapter["recipe_id"],
    "description": "Rank-32 visual option pointer fitted on the merged d3.1-nano LoRA.",
    "agent_backend": "sicu-wsp",
    "ops": [],
}
Path(sys.argv[2]).write_text(json.dumps(template))
PY
        python3 scripts/wsp_v2_fit/make_recipe.py "$work/pointer.npz" \
            "$work/pointer-template.json" "$work/pointer-recipe.json"
        "$sicu" tune_apply --base-model-dir "$work/lora" --recipe "$work/pointer-recipe.json" \
            --out-dir "$work/candidate" > "$work/pointer-schema.json"
        ;;
    val|confirm)
        if [[ "$stage" == val ]]; then
            models=base,public,vlx,lora,wsp
            procedures=single,short,full,swapped
        else
            jq -e '.val_decision.adopted and .decision == "awaiting_confirm"' \
                "$work/val-decision.json" >/dev/null
            verify_frozen_checkpoint public artifacts/v1
            verify_frozen_checkpoint vlx "$vlx"
            verify_frozen_checkpoint lora "$work/lora"
            verify_frozen_checkpoint candidate "$work/candidate"
            models=public,vlx,lora,wsp
            procedures=single,short,full
        fi
        "$sicu" confirm_eval --base-model-dir "$base" --v1-model-dir artifacts/v1 \
            --vlx-model-dir "$vlx" --lora-model-dir "$work/lora" --wsp-model-dir "$work/candidate" \
            --models "$models" --procedures "$procedures" --eval-split "$stage" --seed 42 \
            --device "$device" --image-profile fast-cpu --data-root "$data" --benchmarks "$benchmarks" \
            --zoom-weight 0.7 --zoom-shortlist-k 8 --zoom-early-exit 1.01 --zoom-verify-cap 0.75 \
            --full-zoom-weight 0.75 --full-early-exit 1.01 --predictions-out "$work/$stage.jsonl"
        ;;
    *)
        printf '%s\n' "Unknown stage: $stage" >&2
        exit 2
        ;;
esac
