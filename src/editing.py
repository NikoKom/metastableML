"""Ručno uređivanje particije stanja (za GUI).

Particija se čuva kao lista blokova; svaki blok je lista indeksa stanja.
Poredak blokova u listi je poredak u kojem se prikazuju u preslaganoj matrici.
Sve funkcije vraćaju novu listu i ne mijenjaju ulaz.
"""
import numpy as np


def blocks_from_labels(labels):
    labels = np.asarray(labels)
    return [list(map(int, np.where(labels == c)[0])) for c in dict.fromkeys(labels.tolist())]


def labels_from_blocks(blocks, n):
    """Lista blokova -> oznake stanja 0..K-1."""
    lab = np.full(n, -1, dtype=int)
    for k, b in enumerate(blocks):
        lab[b] = k
    if (lab < 0).any():
        raise ValueError("neka stanja nisu ni u jednom bloku")
    return lab


def permutation(blocks):
    return np.concatenate([np.asarray(b, dtype=int) for b in blocks])


def move_block(blocks, i, step):
    j = i + step
    if not 0 <= j < len(blocks):
        return [list(b) for b in blocks]
    out = [list(b) for b in blocks]
    out[i], out[j] = out[j], out[i]
    return out


def merge_blocks(blocks, i, j):
    if i == j:
        return [list(b) for b in blocks]
    i, j = sorted((i, j))
    out = [list(b) for b in blocks]
    out[i] = out[i] + out[j]
    del out[j]
    return out


def split_block(P, blocks, i):
    b = np.asarray(blocks[i], dtype=int)
    if len(b) < 2:
        return [list(x) for x in blocks]
    U, _, _ = np.linalg.svd(np.asarray(P)[np.ix_(b, b)])
    neg, pos = b[U[:, 1] < 0], b[U[:, 1] >= 0]
    if len(neg) == 0 or len(pos) == 0:
        return [list(x) for x in blocks]
    out = [list(x) for x in blocks]
    out[i:i + 1] = [list(map(int, neg)), list(map(int, pos))]
    return out


def move_state(blocks, state, target):
    out = [[s for s in b if s != state] for b in blocks]
    out[target].append(int(state))
    return [b for b in out if b]


def sort_blocks(blocks, pi):
    pi = np.asarray(pi)
    return sorted([list(b) for b in blocks], key=lambda b: -pi[b].sum())
