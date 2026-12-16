#!/bin/sh
# Reproduce the adopted v2 pointer (round 11 of reports/wsp-v2-report.json) from dumped activations.
# 1. Dump train/val activations with `wsp-cu-dm dump_activations` into data/cache/wsp-v2/{opt,zoom}-<split>.jsonl
# 2. Then run this script from the repository root. Needs Python 3 with NumPy (BSD-3-Clause).
set -e
D=$(dirname "$0")
OUT=${WSP_V2_CACHE:-data/cache/wsp-v2}/fit
mkdir -p "$OUT"
python3 "$D/to_npz.py" opt train val
python3 "$D/to_npz.py" zoom train val
J="--kproj 4 --wg 0 --wz 0 --l2 0.3 --swap 1.0 --steps 250 --quiet 1"
for b in 0 1 2 3 4 5; do python3 -W ignore "$D/fit_pointer.py" $J --seedboot $b --p 40 --out "$OUT/bag_$b.npz"; done
for p in 32 40 48; do python3 -W ignore "$D/fit_pointer.py" $J --p $p --out "$OUT/ens_$p.npz"; done
python3 "$D/ensemble.py" "$OUT/pointer.npz" "$OUT"/bag_*.npz "$OUT"/ens_*.npz
python3 "$D/make_recipe.py" "$OUT/pointer.npz" recipes/wsp-v2-recipe.json "$OUT/wsp-v2-recipe.json"
