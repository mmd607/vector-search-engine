"""Recall / latency / memory benchmark across indexes and their search-time knobs."""
from __future__ import annotations

import time

import numpy as np

from .data import Dataset, recall_at_k
from .indexes import HNSW, IVFPQ, Flat, HyperplaneLSH, IVFFlat


def index_specs(n: int, quick: bool = False):
    """(constructor, sweep parameter name, values). nlist ~ 3*sqrt(N), as commonly recommended."""
    nlist = max(16, int(3 * np.sqrt(n)) // 16 * 16)
    nprobes = [1, 2, 4, 8, 16, 32, 64] if not quick else [1, 4]
    return [
        (lambda: Flat(), None, [None]),
        (lambda: IVFFlat(nlist), "nprobe", nprobes),
        (lambda: IVFPQ(nlist, 16, refine=False), "nprobe", nprobes),
        (lambda: IVFPQ(nlist, 16, refine=True), "nprobe", nprobes),
        (lambda: HNSW(16, 64), "ef", [10, 16, 32, 64, 128, 256] if not quick else [10, 32]),
        (lambda: HyperplaneLSH(16, 14), "probes", [1, 2, 4, 8, 16] if not quick else [1, 4]),
    ]


def run_index(make, knob, values, ds: Dataset, k: int = 10, verbose: bool = True):
    idx = make()
    t0 = time.time()
    idx.build(ds.base)
    build_s = time.time() - t0
    pts = []
    for v in values:
        kw = {} if knob is None else {knob: v}
        idx.ndis = 0
        lat = np.empty(len(ds.queries))
        found = []
        for i, q in enumerate(ds.queries):
            t = time.perf_counter()
            found.append(idx.search(q, k, **kw))
            lat[i] = time.perf_counter() - t
        pts.append(dict(param=v, recall=recall_at_k(found, ds.gt, k), qps=len(lat) / lat.sum(),
                        p50_ms=float(np.median(lat) * 1e3), p99_ms=float(np.quantile(lat, 0.99) * 1e3),
                        ndis_per_query=idx.ndis / len(ds.queries)))
    res = dict(index=idx.name, knob=knob, build_s=build_s, memory_mb=idx.memory_bytes() / 1e6,
               bytes_per_vector=idx.memory_bytes() / len(ds.base), points=pts)
    if isinstance(idx, Flat):  # exact search also has a batched (BLAS) mode
        t = time.perf_counter()
        f = idx.search_batch(ds.queries, k)
        res["batch_qps"] = len(ds.queries) / (time.perf_counter() - t)
        res["batch_recall"] = recall_at_k(f, ds.gt, k)
    if verbose:
        best = max(pts, key=lambda p: p["recall"])
        print(f"  {res['index']:22s} build {build_s:6.1f}s  {res['bytes_per_vector']:6.0f} B/vector  "
              f"best recall {best['recall']:.3f} @ {best['qps']:.0f} qps")
    return res


def qps_at_recall(res: dict, target: float) -> float | None:
    """Highest measured throughput among settings that reach the target recall."""
    ok = [p["qps"] for p in res["points"] if p["recall"] >= target]
    return max(ok) if ok else None


def benchmark(ds: Dataset, quick: bool = False, verbose: bool = True):
    return [run_index(m, kn, vals, ds, verbose=verbose) for m, kn, vals in index_specs(len(ds.base), quick)]
