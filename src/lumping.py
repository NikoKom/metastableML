import numpy as np

from spectral import stationary_distribution


def blocks_from_labels(labels, pi=None):
    blocks = [np.where(labels == c)[0] for c in np.unique(labels)]
    if pi is not None:
        blocks.sort(key=lambda b: -pi[b].sum())
    return blocks


def lumped_matrix(P, blocks, pi=None):
    P = np.asarray(P, dtype=float)
    if pi is None:
        pi = stationary_distribution(P)
    K = len(blocks)
    P_hat = np.empty((K, K))
    for I, bI in enumerate(blocks):
        w = pi[bI] / pi[bI].sum()
        for J, bJ in enumerate(blocks):
            P_hat[I, J] = w @ P[np.ix_(bI, bJ)].sum(axis=1)
    return P_hat, np.array([pi[b].sum() for b in blocks])


def pi_norm_coupling(P, blocks, pi=None):
    return lumped_matrix(P, blocks, pi)[0]


def residence_times(P_hat):
    return 1.0 / (1.0 - np.diag(P_hat))


def implied_timescales(P, k=10):
    lam = np.sort(np.abs(np.linalg.eigvals(np.asarray(P, dtype=float))))[::-1]
    lam = lam[1:k + 1]
    return -1.0 / np.log(lam)


def _start(pi, block):
    p0 = np.zeros(len(pi))
    p0[block] = pi[block] / pi[block].sum()
    return p0


def evolve_blocks(P, blocks, pi, start, steps):
    P = np.asarray(P, dtype=float)
    p = _start(pi, np.asarray(blocks[start]))
    out = np.empty((steps + 1, len(blocks)))
    for t in range(steps + 1):
        out[t] = [p[b].sum() for b in blocks]
        p = p @ P
    return out


def mean_hitting_times(P, blocks, pi, target):
    P = np.asarray(P, dtype=float)
    n = len(P)
    T = np.asarray(blocks[target])
    Q = np.setdiff1d(np.arange(n), T)
    h = np.zeros(n)
    if len(Q):
        h[Q] = np.linalg.solve(np.eye(len(Q)) - P[np.ix_(Q, Q)], np.ones(len(Q)))
    return np.array([_start(pi, np.asarray(b)) @ h for b in blocks])


def hitting_probabilities(P, blocks, pi, target, avoid):
    P = np.asarray(P, dtype=float)
    n = len(P)
    T, Av = np.asarray(blocks[target]), np.asarray(blocks[avoid])
    Q = np.setdiff1d(np.arange(n), np.concatenate([T, Av]))
    u = np.zeros(n)
    u[T] = 1.0
    if len(Q):
        u[Q] = np.linalg.solve(np.eye(len(Q)) - P[np.ix_(Q, Q)], P[np.ix_(Q, T)].sum(axis=1))
    return np.array([_start(pi, np.asarray(b)) @ u for b in blocks])
