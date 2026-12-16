"""Write the `add_pointer` Weight-Edit IR recipe from pointer.npz (query/key [64, 2048], BF16-exact).

Usage: make_recipe.py POINTER.npz TEMPLATE_RECIPE.json OUT_RECIPE.json
The template supplies recipe_id, base_model and description; only the op payload is replaced.
"""
import base64, json, sys

import numpy as np


def b64_bf16(a):
    u = np.ascontiguousarray(a, np.float32).view(np.uint32)
    assert np.all((u & 0xFFFF) == 0), "values are not BF16-exact; run ensemble.py first"
    return base64.b64encode((u >> 16).astype("<u2").tobytes()).decode()


P = np.load(sys.argv[1])
recipe = json.load(open(sys.argv[2]))
q, k = P["query"], P["key"]
recipe["ops"] = [{"op": "add_pointer", "dim": int(q.shape[0]), "hidden": int(q.shape[1]), "gate": 8.0,
                  "query_bf16_b64": b64_bf16(q), "key_bf16_b64": b64_bf16(k)}]
json.dump(recipe, open(sys.argv[3], "w"), indent=1)
print("wrote", sys.argv[3])
