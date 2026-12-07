"""k-means with k-means++ seeding and Lloyd iterations, vectorised with numpy (used by IVF and PQ)."""
from __future__ import annotations

import numpy as np

from .data import sq_dists


def assign(X: np.ndarray, C: np.ndarray, chunk: int = 8192) -> tuple[np.ndarray, np.ndarray]:
    cn = (C * C).sum(1)
    lab = np.empty(len(X), dtype=np.int64)
    dist = np.empty(len(X), dtype=np.float32)
    for s in range(0, len(X), chunk):
        d = sq_dists(X[s:s + chunk], C, cn)
        lab[s:s + chunk] = d.argmin(1)
        dist[s:s + chunk] = d[np.arange(len(d)), lab[s:s + chunk]]
    return lab, dist


def kmeanspp(X: np.ndarray, k: int, rng: np.random.Generator) -> np.ndarray:
    C = np.empty((k, X.shape[1]), dtype=X.dtype)
    C[0] = X[rng.integers(len(X))]
    d = ((X - C[0]) ** 2).sum(1)
    for i in range(1, k):
        p = d / d.sum() if d.sum() > 0 else np.full(len(X), 1 / len(X))
        C[i] = X[rng.choice(len(X), p=p)]
        d = np.minimum(d, ((X - C[i]) ** 2).sum(1))
    return C


def kmeans(X: np.ndarray, k: int, n_iter: int = 20, seed: int = 0, max_train: int = 50_000,
           init_sample: int = 20_000) -> np.ndarray:
    """Centroids (k, d). Trains on at most `max_train` points (standard practice for large collections)."""
    rng = np.random.default_rng(seed)
    if len(X) > max_train:
        X = X[rng.choice(len(X), max_train, replace=False)]
    X = np.ascontiguousarray(X, dtype=np.float32)
    seed_pool = X if len(X) <= init_sample else X[rng.choice(len(X), init_sample, replace=False)]
    C = kmeanspp(seed_pool, k, rng)
    for _ in range(n_iter):
        lab, dist = assign(X, C)
        counts = np.bincount(lab, minlength=k)
        sums = np.zeros_like(C, dtype=np.float64)
        np.add.at(sums, lab, X)
        nonempty = counts > 0
        C[nonempty] = (sums[nonempty] / counts[nonempty, None]).astype(np.float32)
        empty = np.flatnonzero(~nonempty)
        if len(empty):  # re-seed empty clusters with the points worst served by their centroid
            C[empty] = X[np.argsort(dist)[-len(empty):]]
    return C
