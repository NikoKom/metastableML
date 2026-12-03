import numpy as np

def avg_row_sum(A, idx):
    return A[np.ix_(idx, idx)].sum() / len(idx)

def coupling_matrix(A, blocks):
    return np.array([[A[np.ix_(bi, bj)].sum() / len(bi) for bj in blocks] for bi in blocks])

def svd_bisection(A, delta=0.5, side="left"):
    blocks = []

    def rec(idx):
        if len(idx) < 2:
            blocks.append(idx)
            return
        U, s, Vt = np.linalg.svd(A[np.ix_(idx, idx)])
        v = U[:, 1] if side == "left" else Vt[1]
        order = np.argsort(v)
        k = np.searchsorted(v[order], 0.0)
        I1, I2 = idx[order[:k]], idx[order[k:]]
        if (len(I1) and len(I2)
                and avg_row_sum(A, I1) > 1 - delta
                and avg_row_sum(A, I2) > 1 - delta):
            rec(I1)
            rec(I2)
        else:
            blocks.append(idx)

    rec(np.arange(A.shape[0]))
    return blocks
