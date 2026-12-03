import numpy as np
import scipy.io as sio
import scipy.sparse as sp


def load_mat_matrix(path):
    d = sio.loadmat(path)
    key = next(k for k in d if not k.startswith("__"))
    A = d[key]
    return A.toarray() if sp.issparse(A) else np.asarray(A, dtype=float)
