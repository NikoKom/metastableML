import numpy as np
import scipy.linalg as sla
import scipy.sparse as sp
from sklearn.cluster import KMeans


def stationary_distribution(P):
    P = P.toarray() if sp.issparse(P) else np.asarray(P, dtype=float)
    w, V = sla.eig(P.T)
    pi = np.abs(V[:, np.argmin(np.abs(w - 1))].real)
    return pi / pi.sum()


def flow_graph(P, pi=None):
    P = P.toarray() if sp.issparse(P) else np.asarray(P, dtype=float)
    if pi is None:
        pi = stationary_distribution(P)
    W = pi[:, None] * P
    W = (W + W.T) / 2
    return W, W.sum(axis=1)


def _discretize_kmeans(Xt, k, seed):
    return KMeans(k, n_init=20, random_state=seed).fit_predict(Xt)


def _discretize_qr(Xt, k):
    _, R, perm = sla.qr(Xt.T, pivoting=True, mode="economic")
    Rhat = np.linalg.solve(R[:, :k], R)          # [I, R11^{-1} R12] u pivotiranom poretku
    lab = np.empty(Xt.shape[0], int)
    lab[perm] = np.argmax(np.abs(Rhat), axis=0)
    return lab


def _discretize_als(Xt, k, max_iter=200):
    n = Xt.shape[0]
    # početni Q: k redaka od X~ što bliže ortogonalnih (Yu i Shi)
    rows = [0]
    c = np.zeros(n)
    for _ in range(1, k):
        c += np.abs(Xt @ Xt[rows[-1]])
        rows.append(int(np.argmin(c)))
    Q = Xt[rows].T
    lab = None
    for _ in range(max_iter):
        new = np.argmax(Xt @ Q, axis=1)          # korak 1: najbolji X za fiksni Q
        if lab is not None and np.array_equal(new, lab):
            break
        lab = new
        X = np.zeros((n, k)); X[np.arange(n), lab] = 1
        U, _, Vt = np.linalg.svd(Xt.T @ X)       # korak 2: Prokrust, Q = U V^T
        Q = U @ Vt
    return lab


def spectral_clustering(P, k=None, method="kmeans", seed=0, kmax=20, return_info=False):
    W, d = flow_graph(P)
    s = 1 / np.sqrt(d)
    H = s[:, None] * W * s[None, :]
    lam, V = np.linalg.eigh(H)
    lam, V = lam[::-1], V[:, ::-1]               # silazno; lam[0] = 1
    if k is None:
        m = min(kmax, len(lam) - 1)
        k = int(np.argmax(lam[1:m] - lam[2:m + 1])) + 2
    Z = s[:, None] * V[:, :k]
    Xt = Z / np.linalg.norm(Z, axis=1, keepdims=True)
    if method == "kmeans":
        lab = _discretize_kmeans(Xt, k, seed)
    elif method == "qr":
        lab = _discretize_qr(Xt, k)
    elif method == "als":
        lab = _discretize_als(Xt, k)
    else:
        raise ValueError(method)
    if return_info:
        return lab, {"eigenvalues": lam[:kmax], "k": k, "pi": d / d.sum()}
    return lab
