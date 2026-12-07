"""Benchmark datasets and exact ground truth.

* clustered: embedding-like data. Points come from ~1000 anisotropic Gaussian clusters whose centres lie on a
  curved low-dimensional manifold, mapped into 128-d. Intrinsic dimension is far below the ambient dimension,
  which is what makes approximate search work on real embeddings.
* gaussian: i.i.d. isotropic Gaussian in 128-d. Intrinsic dimension = ambient dimension. Every point is almost
  equally far from a query, the classic worst case for approximate nearest-neighbour search.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class Dataset:
    name: str
    base: np.ndarray      # (N, d) float32
    queries: np.ndarray   # (Q, d) float32
    gt: np.ndarray        # (Q, k_gt) exact nearest-neighbour ids


def sq_dists(Q: np.ndarray, X: np.ndarray, x_norms: np.ndarray | None = None) -> np.ndarray:
    """Squared L2 distances (Q, N) via the ||q||^2 - 2 q.x + ||x||^2 expansion (one BLAS call)."""
    xn = (X * X).sum(1) if x_norms is None else x_norms
    d = (Q * Q).sum(1)[:, None] - 2.0 * Q @ X.T + xn[None, :]
    return np.maximum(d, 0.0)


def exact_knn(Q: np.ndarray, X: np.ndarray, k: int, chunk: int = 1024) -> np.ndarray:
    xn = (X * X).sum(1)
    out = np.empty((len(Q), k), dtype=np.int64)
    for s in range(0, len(Q), chunk):
        d = sq_dists(Q[s:s + chunk], X, xn)
        part = np.argpartition(d, k, axis=1)[:, :k]
        order = np.take_along_axis(d, part, 1).argsort(1)
        out[s:s + chunk] = np.take_along_axis(part, order, 1)
    return out


def make_dataset(kind: str = "clustered", n: int = 100_000, d: int = 128, n_queries: int = 1000, k_gt: int = 100,
                 seed: int = 0, n_clusters: int = 1000, rank: int = 32, spread: float = 4.0) -> Dataset:
    rng = np.random.default_rng(seed)
    total = n + n_queries
    if kind == "gaussian":
        X = rng.standard_normal((total, d))
    elif kind == "clustered":
        latent = 12
        z = rng.standard_normal((n_clusters, latent))
        W1 = rng.standard_normal((latent, 64)) / np.sqrt(latent)
        W2 = rng.standard_normal((64, d)) / np.sqrt(64)
        centres = np.tanh(z @ W1) @ W2 * 2.0                         # curved manifold of cluster centres
        sizes = rng.dirichlet(np.full(n_clusters, 2.0))
        lab = rng.choice(n_clusters, size=total, p=sizes)
        # each cluster is a low-rank (32-d) anisotropic Gaussian + small isotropic noise
        basis = rng.standard_normal((n_clusters, rank, d)) / np.sqrt(d)
        scale = rng.uniform(0.3, 1.2, (n_clusters, rank))
        coef = rng.standard_normal((total, rank)) * scale[lab]
        X = 0.05 * rng.standard_normal((total, d))
        for c in range(n_clusters):          # per cluster, to keep memory small
            idx = np.flatnonzero(lab == c)
            X[idx] += centres[c] + coef[idx] @ basis[c] * spread
    else:
        raise ValueError(kind)
    X = X.astype(np.float32)
    perm = rng.permutation(total)
    base, queries = X[perm[:n]], X[perm[n:]]
    return Dataset(kind, base, queries, exact_knn(queries, base, k_gt))


def recall_at_k(found: np.ndarray, gt: np.ndarray, k: int = 10) -> float:
    """Fraction of the true k nearest neighbours that appear in the returned top-k."""
    hits = sum(len(set(f[:k].tolist()) & set(g[:k].tolist())) for f, g in zip(found, gt))
    return hits / (k * len(gt))
