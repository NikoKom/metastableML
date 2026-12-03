import numpy as np


def nearly_uncoupled(block_sizes, noise=1e-2, rng=None, permute=True):
    rng = np.random.default_rng(rng)
    n = sum(block_sizes)
    A = np.zeros((n, n))
    labels = np.repeat(np.arange(len(block_sizes)), block_sizes)
    i = 0
    for b in block_sizes:
        A[i:i + b, i:i + b] = rng.random((b, b))
        i += b
    A /= A.sum(axis=1, keepdims=True)
    A += noise * rng.random((n, n))
    A /= A.sum(axis=1, keepdims=True)
    if permute:
        p = rng.permutation(n)
        A, labels = A[np.ix_(p, p)], labels[p]
    return A, labels
