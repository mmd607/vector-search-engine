"""Approximate nearest-neighbour indexes behind one interface.

Every index exposes build(X), search(q, k, **params) -> ids for ONE query (the online-latency setting), a
`ndis` counter of full-precision distance computations, and memory_bytes() for what the index stores beyond
nothing (Flat/IVF/HNSW keep the raw vectors; PQ keeps only codes unless refinement is enabled).
"""
from __future__ import annotations

import heapq
import math

import numpy as np

from .data import sq_dists
from .kmeans import assign, kmeans


def _topk(d: np.ndarray, ids: np.ndarray, k: int) -> np.ndarray:
    if len(d) <= k:
        return ids[np.argsort(d)]
    part = np.argpartition(d, k)[:k]
    return ids[part[np.argsort(d[part])]]


class Index:
    name = "index"

    def __init__(self):
        self.ndis = 0

    def memory_bytes(self) -> int:
        raise NotImplementedError


# ------------------------------------------------------------------ exact
class Flat(Index):
    name = "flat (exact)"

    def build(self, X):
        self.X = np.ascontiguousarray(X, dtype=np.float32)
        self.norms = (self.X * self.X).sum(1)
        return self

    def search(self, q, k=10):
        self.ndis += len(self.X)
        d = self.norms - 2.0 * (self.X @ q)
        return _topk(d, np.arange(len(self.X)), k)

    def search_batch(self, Q, k=10):
        d = sq_dists(Q, self.X, self.norms)
        part = np.argpartition(d, k, axis=1)[:, :k]
        return np.take_along_axis(part, np.take_along_axis(d, part, 1).argsort(1), 1)

    def memory_bytes(self):
        return self.X.nbytes


# ------------------------------------------------------------------ IVF
class IVFFlat(Index):
    """Inverted file: k-means coarse quantiser; search scans the `nprobe` closest lists exactly."""
    name = "IVF-Flat"

    def __init__(self, nlist: int = 1024, seed: int = 0):
        super().__init__()
        self.nlist, self.seed = nlist, seed

    def build(self, X):
        X = np.ascontiguousarray(X, dtype=np.float32)
        self.C = kmeans(X, self.nlist, seed=self.seed)
        lab, _ = assign(X, self.C)
        order = np.argsort(lab, kind="stable")
        self.ids = order
        self.Xs = X[order]
        self.norms = (self.Xs * self.Xs).sum(1)
        self.offsets = np.r_[0, np.cumsum(np.bincount(lab, minlength=self.nlist))]
        return self

    def _probe(self, q, nprobe):
        dc = ((self.C - q) ** 2).sum(1)
        return np.argpartition(dc, nprobe)[:nprobe] if nprobe < self.nlist else np.arange(self.nlist)

    def search(self, q, k=10, nprobe=8):
        lists = self._probe(q, nprobe)
        rows = np.concatenate([np.arange(self.offsets[l], self.offsets[l + 1]) for l in lists])
        self.ndis += len(rows) + self.nlist
        d = self.norms[rows] - 2.0 * (self.Xs[rows] @ q)
        return _topk(d, self.ids[rows], k)

    def memory_bytes(self):
        return self.Xs.nbytes + self.C.nbytes + self.ids.nbytes


# ------------------------------------------------------------------ product quantisation
class ProductQuantizer:
    """Split vectors into m sub-vectors; quantise each with its own 256-centroid codebook -> m bytes per vector."""

    def __init__(self, m: int = 16, nbits: int = 8, seed: int = 0):
        self.m, self.ksub, self.seed = m, 2 ** nbits, seed

    def train(self, X):
        d = X.shape[1]
        assert d % self.m == 0, "dimension must be divisible by m"
        self.dsub = d // self.m
        self.books = np.stack([kmeans(X[:, j * self.dsub:(j + 1) * self.dsub], self.ksub, n_iter=15, seed=self.seed + j)
                               for j in range(self.m)])                       # (m, ksub, dsub)
        return self

    def encode(self, X):
        codes = np.empty((len(X), self.m), dtype=np.uint8)
        for j in range(self.m):
            codes[:, j], _ = assign(np.ascontiguousarray(X[:, j * self.dsub:(j + 1) * self.dsub]), self.books[j])
        return codes

    def decode(self, codes):
        return np.concatenate([self.books[j][codes[:, j]] for j in range(self.m)], 1)

    def tables(self, q):
        """Asymmetric distance tables (m, ksub): squared distance of each query sub-vector to every centroid."""
        qs = q.reshape(self.m, 1, self.dsub)
        return ((self.books - qs) ** 2).sum(-1)

    @staticmethod
    def adc(tables, codes):
        return tables[np.arange(tables.shape[0])[None, :], codes].sum(1)


class IVFPQ(Index):
    """IVF coarse quantiser + PQ codes of the residuals (x - centroid). Optional exact re-ranking of the best
    `refine` candidates, which needs the raw vectors (memory reported accordingly)."""

    def __init__(self, nlist: int = 1024, m: int = 16, refine: bool = True, seed: int = 0):
        super().__init__()
        self.nlist, self.m, self.refine, self.seed = nlist, m, refine, seed
        self.name = f"IVF-PQ{m}" + (" + re-rank" if refine else "")

    def build(self, X):
        X = np.ascontiguousarray(X, dtype=np.float32)
        self.C = kmeans(X, self.nlist, seed=self.seed)
        lab, _ = assign(X, self.C)
        resid = X - self.C[lab]
        self.pq = ProductQuantizer(self.m, seed=self.seed).train(resid)
        order = np.argsort(lab, kind="stable")
        self.ids = order
        self.codes = self.pq.encode(resid[order])
        self.offsets = np.r_[0, np.cumsum(np.bincount(lab, minlength=self.nlist))]
        if self.refine:
            self.Xs = X[order]
        return self

    def search(self, q, k=10, nprobe=8, rerank=100):
        dc = ((self.C - q) ** 2).sum(1)
        lists = np.argpartition(dc, nprobe)[:nprobe] if nprobe < self.nlist else np.arange(self.nlist)
        self.ndis += self.nlist
        ds, rows = [], []
        for l in lists:
            a, b = self.offsets[l], self.offsets[l + 1]
            if a == b:
                continue
            ds.append(ProductQuantizer.adc(self.pq.tables(q - self.C[l]), self.codes[a:b]))
            rows.append(np.arange(a, b))
        d, rows = np.concatenate(ds), np.concatenate(rows)
        if not self.refine:
            return _topk(d, self.ids[rows], k)
        cand = _topk(d, rows, max(k, rerank))
        self.ndis += len(cand)
        exact = ((self.Xs[cand] - q) ** 2).sum(1)
        return _topk(exact, self.ids[cand], k)

    def memory_bytes(self):
        b = self.codes.nbytes + self.C.nbytes + self.pq.books.nbytes + self.ids.nbytes
        return b + (self.Xs.nbytes if self.refine else 0)


# ------------------------------------------------------------------ HNSW
class HNSW(Index):
    """Hierarchical Navigable Small World graph (Malkov & Yashunin 2018), with the neighbour-selection
    heuristic that keeps diverse edges. Distance evaluations are batched per expanded node."""
    name = "HNSW"

    def __init__(self, M: int = 16, ef_construction: int = 100, seed: int = 0):
        super().__init__()
        self.M, self.M0, self.efc = M, 2 * M, ef_construction
        self.mL = 1.0 / math.log(M)
        self.rng = np.random.default_rng(seed)

    def _d(self, q, ids):
        return ((self.X[ids] - q) ** 2).sum(1)

    def _search_layer(self, q, entry: list[tuple[float, int]], ef: int, level: int, count=True):
        self._tag += 1
        tag, visit = self._tag, self._visit
        for _, e in entry:
            visit[e] = tag
        cand = list(entry)
        heapq.heapify(cand)
        best = [(-d, e) for d, e in entry]
        heapq.heapify(best)
        nbrs_of = self.graph[level]
        while cand:
            d, c = heapq.heappop(cand)
            if len(best) >= ef and d > -best[0][0]:
                break
            nb = nbrs_of[c]
            if not nb:
                continue
            nb = np.asarray(nb, dtype=np.int64)
            nb = nb[visit[nb] != tag]
            if not len(nb):
                continue
            visit[nb] = tag
            dn = self._d(q, nb)
            if count:
                self.ndis += len(nb)
            if len(best) >= ef:                      # only candidates that can enter the result set
                keep = dn < -best[0][0]
                nb, dn = nb[keep], dn[keep]
            for dd, n in zip(dn.tolist(), nb.tolist()):
                if len(best) < ef or dd < -best[0][0]:
                    heapq.heappush(cand, (dd, n))
                    heapq.heappush(best, (-dd, n))
                    if len(best) > ef:
                        heapq.heappop(best)
        return sorted((-d, e) for d, e in best)

    def _select(self, base_vec, cands: list[tuple[float, int]], m: int) -> list[int]:
        """Heuristic: keep a candidate only if it is closer to the base than to every neighbour already kept.
        Pairwise candidate distances are computed once (one small matrix product)."""
        if len(cands) <= m:
            return [c for _, c in cands]
        ids = np.fromiter((c for _, c in cands), dtype=np.int64)
        d_base = np.fromiter((d for d, _ in cands), dtype=np.float32)
        V = self.X[ids]
        sq = (V * V).sum(1)
        D = sq[:, None] - 2.0 * V @ V.T + sq[None, :]
        kept: list[int] = []
        dominated = np.zeros(len(ids), dtype=bool)   # j is dominated once some kept i has d(j, i) < d(j, base)
        for i in range(len(ids)):
            if dominated[i]:
                continue
            kept.append(i)
            if len(kept) >= m:
                break
            dominated |= D[:, i] < d_base
        if len(kept) < m:  # keepPrunedConnections: fill with the closest discarded candidates
            chosen = set(kept)
            kept += [i for i in range(len(ids)) if i not in chosen][: m - len(kept)]
        return ids[kept].tolist()

    def build(self, X, verbose: bool = False):
        self.X = np.ascontiguousarray(X, dtype=np.float32)
        n = len(X)
        self._visit, self._tag = np.zeros(n, dtype=np.int64), 0
        levels = np.floor(-np.log(self.rng.random(n)) * self.mL).astype(int)
        self.graph = [[[] for _ in range(n)] for _ in range(levels.max() + 1)]
        self.entry, self.max_level = 0, levels[0]
        for i in range(1, n):
            q, lvl = self.X[i], levels[i]
            ep = [(float(self._d(q, [self.entry])[0]), self.entry)]
            for L in range(self.max_level, lvl, -1):
                ep = self._search_layer(q, ep, 1, L, count=False)[:1]
            for L in range(min(lvl, self.max_level), -1, -1):
                W = self._search_layer(q, ep, self.efc, L, count=False)
                mmax = self.M0 if L == 0 else self.M
                nbrs = self._select(q, W, self.M)
                self.graph[L][i] = nbrs
                for nb in nbrs:
                    lst = self.graph[L][nb]
                    lst.append(i)
                    if len(lst) > mmax:
                        dd = self._d(self.X[nb], lst)
                        order = np.argsort(dd)
                        self.graph[L][nb] = self._select(self.X[nb], [(float(dd[o]), lst[o]) for o in order], mmax)
                ep = W
            if lvl > self.max_level:
                self.entry, self.max_level = i, lvl
            if verbose and i % 20000 == 0:
                print(f"    HNSW inserted {i}/{n}")
        return self

    def search(self, q, k=10, ef=64):
        ep = [(float(self._d(q, [self.entry])[0]), self.entry)]
        self.ndis += 1
        for L in range(self.max_level, 0, -1):
            ep = self._search_layer(q, ep, 1, L)[:1]
        W = self._search_layer(q, ep, max(ef, k), 0)
        return np.array([e for _, e in W[:k]])

    def memory_bytes(self):
        edges = sum(len(l) for layer in self.graph for l in layer)
        return self.X.nbytes + 4 * edges


# ------------------------------------------------------------------ LSH
class HyperplaneLSH(Index):
    """Random-hyperplane LSH (SimHash) with L tables of K bits, multi-probe over the least confident bits, and
    exact re-ranking of the candidates."""

    def __init__(self, n_tables: int = 16, n_bits: int = 14, seed: int = 0):
        super().__init__()
        self.L, self.K = n_tables, n_bits
        self.name = f"LSH ({n_tables}x{n_bits} bits)"
        self.rng = np.random.default_rng(seed)

    def build(self, X):
        self.X = np.ascontiguousarray(X, dtype=np.float32)
        self.mu = self.X.mean(0)
        self.P = self.rng.standard_normal((self.L, self.K, X.shape[1])).astype(np.float32)
        self.w = (1 << np.arange(self.K)).astype(np.int64)
        Xc = self.X - self.mu
        self.tables = []
        for t in range(self.L):
            keys = ((Xc @ self.P[t].T) > 0).astype(np.int64) @ self.w
            order = np.argsort(keys, kind="stable")
            sk = keys[order]
            uniq, start = np.unique(sk, return_index=True)
            end = np.r_[start[1:], len(sk)]
            self.tables.append({int(u): order[s:e] for u, s, e in zip(uniq, start, end)})
        return self

    def search(self, q, k=10, probes=1):
        qc = q - self.mu
        cands = []
        for t in range(self.L):
            proj = self.P[t] @ qc
            key = int(((proj > 0).astype(np.int64) * self.w).sum())
            keys = [key]
            if probes > 1:  # flip the bits whose projections are closest to zero
                for b in np.argsort(np.abs(proj))[: probes - 1]:
                    keys.append(key ^ (1 << int(b)))
            for kk in keys:
                ids = self.tables[t].get(kk)
                if ids is not None:
                    cands.append(ids)
        if not cands:
            return np.array([], dtype=np.int64)
        cand = np.unique(np.concatenate(cands))
        self.ndis += len(cand)
        return _topk(((self.X[cand] - q) ** 2).sum(1), cand, k)

    def memory_bytes(self):
        return self.X.nbytes + 8 * self.L * len(self.X) + self.P.nbytes
