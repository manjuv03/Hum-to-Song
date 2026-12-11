"""Dynamic time warping with a Sakoe-Chiba band, and distance-weighted k-NN voting."""
import numpy as np
from numba import njit


@njit(cache=True)
def dtw(a, b, band):
    n, m = len(a), len(b)
    D = np.full((n + 1, m + 1), np.inf)
    D[0, 0] = 0.0
    for i in range(1, n + 1):
        for j in range(max(1, i - band), min(m, i + band) + 1):
            D[i, j] = abs(a[i - 1] - b[j - 1]) + min(D[i - 1, j - 1], D[i - 1, j], D[i, j - 1])
    return D[n, m] / (n + m)


@njit(cache=True)
def dtw_matrix(A, B, band):
    out = np.empty((A.shape[0], B.shape[0]))
    for i in range(A.shape[0]):
        for j in range(B.shape[0]):
            out[i, j] = dtw(A[i], B[j], band)
    return out


def knn_proba(dist, y_ref, n_classes, k=5):
    """Class scores from the k nearest references, weighted by 1/distance."""
    nn = np.argsort(dist, 1)[:, :k]
    w = 1 / (np.take_along_axis(dist, nn, 1) + 1e-6)
    v = np.zeros((len(dist), n_classes))
    for j in range(k):
        np.add.at(v, (np.arange(len(dist)), y_ref[nn[:, j]]), w[:, j])
    return v / v.sum(1, keepdims=True)
