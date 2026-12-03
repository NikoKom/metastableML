import io

import numpy as np
import pandas as pd
from scipy.sparse.csgraph import connected_components

KINDS = {
    "matrica": "Kvadratna matrica (prijelazi, brojevi prijelaza ili sličnosti)",
    "bridovi": "Lista bridova (izvor, cilj, težina)",
    "niz": "Niz stanja u vremenu (trajektorija)",
    "dugi": "Vremenski nizovi, dugi oblik (vrijeme, objekt, vrijednost)",
    "siroki": "Vremenski nizovi, široki oblik (stupac po objektu)",
    "znacajke": "Tablica značajki (redak po objektu)",
}


BACKGROUND = 0.02  


def read_table(data):
    head = data[:5000].decode("utf-8", errors="replace").splitlines()[0] if data else ""
    sep = ";" if ";" in head else ("\t" if "\t" in head else ",")
    df = pd.read_csv(io.BytesIO(data), sep=sep, decimal="," if sep == ";" else ".")
    try:
        [float(str(c).replace(",", ".")) for c in df.columns]
        df = pd.read_csv(io.BytesIO(data), sep=sep, decimal="," if sep == ";" else ".", header=None)
        df.columns = [f"stupac_{i + 1}" for i in range(df.shape[1])]
    except (TypeError, ValueError):
        pass
    return df


def numeric_columns(df):
    return [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])]


def guess_kind(df):
    r, c = df.shape
    num = numeric_columns(df)
    other = [x for x in df.columns if x not in num]
    if c == 1:
        return "niz"
    if len(num) == c and r == c:
        return "matrica"
    if len(num) == c - 1 and r == c - 1 and df.columns[0] not in num:
        return "matrica"
    if len(other) >= 2 and num and _looks_like_dates(df[other[0]]):
        return "dugi"
    if c <= 3 and (len(other) >= 2 or (len(num) == c and r > 3 * c)):
        return "bridovi"
    if len(other) >= 2 and num and df[other[1]].nunique() < r / 2:
        return "dugi"
    if len(other) >= 1 and df[other[0]].nunique() == r and len(num) >= 2:
        return "siroki" if _looks_like_dates(df[other[0]]) else "znacajke"
    return "siroki" if len(num) >= 3 else "bridovi"


def _looks_like_dates(s):
    try:
        pd.to_datetime(s.head(20), errors="raise")
        return True
    except (ValueError, TypeError):
        return False



def from_matrix(df):
    if df.shape[1] == df.shape[0] + 1 and df.columns[0] not in numeric_columns(df):
        names = df.iloc[:, 0].astype(str).tolist()
        M = df.iloc[:, 1:].to_numpy(dtype=float)
    else:
        M = df.to_numpy(dtype=float)
        names = [str(c) for c in df.columns] if not str(df.columns[0]).startswith("stupac_") \
            else [str(i) for i in range(len(M))]
    if M.shape[0] != M.shape[1]:
        raise ValueError(f"Tablica nije kvadratna ({M.shape[0]} × {M.shape[1]}).")
    return np.nan_to_num(M), names


def from_edges(df, src, dst, weight=None, undirected=False):
    d = df[[src, dst] + ([weight] if weight else [])].dropna()
    names = sorted(set(d[src].astype(str)) | set(d[dst].astype(str)), key=_natural)
    pos = {s: i for i, s in enumerate(names)}
    i = d[src].astype(str).map(pos).to_numpy()
    j = d[dst].astype(str).map(pos).to_numpy()
    w = d[weight].to_numpy(dtype=float) if weight else np.ones(len(d))
    W = np.zeros((len(names), len(names)))
    np.add.at(W, (i, j), w)
    if undirected:
        W = W + W.T
    return W, names


def from_sequence(states, lag=1):
    s = pd.Series(states).dropna().astype(str).to_numpy()
    names = sorted(set(s), key=_natural)
    pos = {v: i for i, v in enumerate(names)}
    idx = np.array([pos[v] for v in s])
    C = np.zeros((len(names), len(names)))
    np.add.at(C, (idx[:-lag], idx[lag:]), 1.0)
    return C, names


def pivot_long(df, time, key, value):
    wide = df.pivot_table(index=time, columns=key, values=value, aggfunc="last")
    wide.columns = [str(c) for c in wide.columns]
    return wide.sort_index()


def from_series(wide, change="log", min_coverage=0.95, remove_common=True, similarity="pozitivna", knn=0):
    X = wide.apply(pd.to_numeric, errors="coerce")
    X = X.loc[:, X.notna().mean() >= min_coverage]
    if change == "log":
        X = np.log(X.where(X > 0)).diff()
    elif change == "razlika":
        X = X.diff()
    X = X.iloc[1:] if change != "nista" else X
    X = X.loc[:, X.std() > 0]
    if X.shape[1] < 3:
        raise ValueError("Nakon čišćenja ostala su manje od 3 objekta; smanji traženu pokrivenost.")
    if remove_common:
        X = X.sub(X.mean(axis=1), axis=0)
    C = X.corr(min_periods=max(10, len(X) // 4)).fillna(0.0).to_numpy()
    return _similarity_to_weights(C, similarity, knn), [str(c) for c in X.columns]


def from_features(df, name_col=None, knn=10):
    names = df[name_col].astype(str).tolist() if name_col else [str(i) for i in range(len(df))]
    X = df[[c for c in numeric_columns(df) if c != name_col]].to_numpy(dtype=float)
    X = np.nan_to_num((X - np.nanmean(X, 0)) / np.where(np.nanstd(X, 0) > 0, np.nanstd(X, 0), 1))
    D2 = np.maximum(((X[:, None, :] - X[None, :, :]) ** 2).sum(-1), 0)
    kk = min(max(knn, 1), len(X) - 1)
    s2 = np.median(np.sort(D2, axis=1)[:, kk])
    W = np.exp(-D2 / (2 * max(s2, 1e-12)))
    return _similarity_to_weights(W, "pozitivna", knn), names


def _similarity_to_weights(C, similarity, knn):
    W = np.abs(C) if similarity == "apsolutna" else np.maximum(C, 0)
    W = (W + W.T) / 2
    np.fill_diagonal(W, 0)
    if knn and knn < len(W) - 1:
        keep = np.zeros_like(W, dtype=bool)
        top = np.argsort(-W, axis=1)[:, :knn]
        keep[np.arange(len(W))[:, None], top] = True
        W = np.where(keep | keep.T, W, BACKGROUND * W)
    if connected_components(W > 0, directed=False)[0] > 1:
        floor = BACKGROUND * W[W > 0].mean() if (W > 0).any() else 1.0
        W = W + floor * (1 - np.eye(len(W)))
    return W


def _natural(s):
    try:
        return (0, float(s), "")
    except ValueError:
        return (1, 0.0, s)


# ---------------------------------------------------------------- W -> P
def to_transition(W, names, self_loops=0.0):
    W = np.asarray(W, dtype=float)
    if (W < 0).any():
        raise ValueError("Težine moraju biti nenegativne.")
    n0 = len(W)
    _, comp = connected_components(W > 0, directed=True, connection="strong")
    big = np.argmax(np.bincount(comp))
    keep = np.where(comp == big)[0]
    W = W[np.ix_(keep, keep)]
    names = [names[i] for i in keep]
    if len(W) < 2:
        raise ValueError("Graf nema povezanu komponentu s barem dva stanja.")
    P = W / W.sum(1, keepdims=True)
    if self_loops > 0:
        P = (1 - self_loops) * P + self_loops * np.eye(len(P))
    info = {"ulaznih_stanja": n0, "zadrzano": len(P), "izbaceno": n0 - len(P),
            "simetricna": bool(np.allclose(W, W.T, rtol=1e-8, atol=1e-12))}
    return P, names, info


def match_labels(names, table, key, label):
    m = dict(zip(table[key].astype(str), table[label].astype(str)))
    return [m.get(s) for s in names]
