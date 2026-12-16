"""Average the fitted A matrices, truncate to rank 64 by SVD and round to BF16 -> pointer.npz.

Usage: ensemble.py OUT.npz FIT1.npz FIT2.npz ...
"""
import sys

import numpy as np


def bf16(x):
    b = np.asarray(x, np.float32).view(np.uint32).copy()
    b = ((b + 0x7FFF + ((b >> 16) & 1)) >> 16) << 16
    return b.view(np.float32)


A = sum(np.load(f)["A"] for f in sys.argv[2:]) / len(sys.argv[2:])
U, s, Vt = np.linalg.svd(A)
r = 64
query = bf16(np.sqrt(s[:r])[:, None] * U[:, :r].T)
key = bf16(np.sqrt(s[:r])[:, None] * Vt[:r])
np.savez(sys.argv[1], query=query, key=key)
print("rank", r, "max |query|", float(np.abs(query).max()), "max |key|", float(np.abs(key).max()))
