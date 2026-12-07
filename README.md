# vector-search-engine: approximate nearest-neighbour search from scratch

Vector databases sit behind every retrieval-augmented LLM. Under the hood they are a handful of index structures that trade **recall** for **speed** and **memory**. This repository implements the main families from scratch, in numpy only, and benchmarks them against exact search on 100,000 × 128-d vectors:

| Index | Idea | Implementation notes |
|---|---|---|
| **Flat** | exact brute force | single-query and batched (BLAS) modes; ground truth for everything else |
| **IVF-Flat** | k-means partitions the space into `nlist` cells; search only the `nprobe` closest cells | k-means++ init, Lloyd iterations on a sample, `nlist ≈ 3√N` (944 here) |
| **IVF-PQ** | IVF + **product quantisation** of the residuals: 16 sub-vectors × 8-bit codes = 16 bytes per vector | asymmetric distance computation (ADC) with per-query lookup tables; optional **exact re-ranking** of the best 100 candidates |
| **HNSW** | a hierarchical small-world graph walked greedily from the top layer down | Malkov & Yashunin's neighbour-selection *heuristic* (keeps diverse edges), `M = 16`, `efConstruction = 64`, generation-tagged visited array, batched distance calls |
| **LSH** | random-hyperplane hashing (SimHash), 16 tables × 14 bits | **multi-probe**: also visits the buckets reached by flipping the least confident bits; exact re-ranking of candidates |

Every index reports **recall@10**, **queries per second** (one query at a time, which is how a service sees them), latency p50/p99, **memory per vector**, and the number of **full-precision distance computations per query**, a hardware-independent measure of work.

![Benchmark](docs/benchmark.png)

## Two datasets

- **clustered** (the realistic case): 1,000 clusters whose centres lie on a curved 12-d manifold; each cluster is a low-rank (32-d) anisotropic Gaussian plus small isotropic noise. Real embedding sets look like this: high ambient dimension, much lower intrinsic dimension.
- **gaussian** (the worst case): i.i.d. N(0, I) in 128-d. Distances concentrate, so the "nearest" neighbours are barely nearer than random points.

1,000 held-out queries per dataset; ground truth from exact search.

## Results (clustered, 100k × 128-d)

| Index | Build | Memory / vector | Best recall@10 | QPS at recall ≥ 0.90 | ≥ 0.95 | ≥ 0.99 |
|---|---|---|---|---|---|---|
| Flat (exact, one query at a time) | – | 512 B | 1.000 | 655 | 655 | 655 |
| Flat (exact, batched BLAS) | – | 512 B | 1.000 | 994 | 994 | 994 |
| **IVF-Flat** | 25 s | 525 B | 0.998 | **3,076** | **1,465** | **774** |
| IVF-PQ16 | 62 s | **30 B** | 0.659 | – | – | – |
| IVF-PQ16 + re-rank | 88 s | 542 B | 0.989 | 388 | 257 | – |
| HNSW | 496 s | 611 B | 0.998 | 1,085 | 1,085 | 339 |
| LSH (16 × 14 bits, multi-probe) | 0.6 s | 641 B | 0.585 | – | – | – |

Work per query, at about the same recall:

| | recall | distance computations / query | fraction of exact search |
|---|---|---|---|
| IVF-Flat, nprobe = 8 | 0.942 | 2,121 | 2.1% |
| **HNSW, ef = 16** | **0.962** | **411** | **0.4%** |
| IVF-Flat, nprobe = 32 | 0.991 | 5,537 | 5.5% |
| **HNSW, ef = 64** | **0.993** | **1,069** | **1.1%** |

What this shows:

- **IVF-Flat is 4.7× faster than exact search at 94% recall and still 1.2× faster at 99%.** It is the simplest index, and with numpy, scanning a few contiguous cells is very fast.
- **HNSW does 5× less work than IVF at the same recall, but loses on wall-clock here.** Graph search is a sequence of small, dependent steps (pop a candidate, look up its neighbours, compute a dozen distances), so in Python the per-hop interpreter overhead dominates. In compiled libraries such as hnswlib or FAISS, the distance count is what matters, and that is why HNSW is the default in most vector databases. The distance-count plot is the fair comparison; the QPS plot measures this implementation. HNSW's build (8 minutes in pure Python) is also by far the slowest.
- **Product quantisation compresses 17× (512 → 30 bytes per vector including the IVF ids) but caps recall at 0.66.** Quantisation error reorders close neighbours. Re-ranking 100 PQ candidates with exact distances recovers 0.989 recall, but it needs the raw vectors again. The usual production answer is PQ codes in RAM and raw vectors on disk.
- **LSH is the weakest**: 0.585 recall after inspecting 2,364 candidates. Random hyperplanes ignore the data distribution, which the k-means and graph indexes exploit.

## Results (gaussian, the worst case)

| Index | Best recall@10 | at | distance computations / query |
|---|---|---|---|
| IVF-Flat | 0.431 | nprobe = 64 | 12,670 |
| IVF-PQ16 + re-rank | 0.313 | nprobe = 64 | 1,044 |
| **HNSW** | **0.731** | ef = 256 | 5,966 |
| LSH | 0.129 | 16 probes | 1,777 |

**No approximate index reaches 0.9 recall on i.i.d. Gaussian data with these settings; only brute force does.** In 128 dimensions every point is at roughly the same distance from the query, so there is no structure to exploit: k-means cells do not separate neighbours from non-neighbours and graph walks wander. This is the curse of dimensionality made concrete, and it is the reason ANN works on real embeddings: their **intrinsic** dimension is low. Benchmarks on random vectors say little about production performance.

## Honest caveats

- Pure numpy, single-threaded queries. Absolute QPS numbers are far below FAISS or hnswlib (C++ with SIMD); the **relative** trade-offs and the distance counts are what transfer.
- Parameters are standard defaults, not tuned per dataset (nlist = 944, PQ m = 16, HNSW M = 16 / efC = 64, LSH 16 × 14). Larger `M`, `efConstruction` or more LSH tables would move each curve.
- One dataset size (100k). IVF's advantage grows with N roughly as √N; HNSW's search cost grows roughly as log N.
- Recall is measured against exact L2 neighbours on the same float32 data, with 1,000 queries (a standard error of about ±0.005 on recall).

## Usage

```bash
pip install -e ".[dev]"
pytest -q                                   # 12 tests
vsearch benchmark --out outputs             # full run, ~35 min on a laptop CPU (HNSW builds dominate)
vsearch benchmark --n 20000 --queries 200 --datasets clustered --quick   # quick look
```

```python
from vsearch.data import make_dataset
from vsearch.indexes import IVFFlat, HNSW

ds = make_dataset("clustered", n=20_000)
idx = HNSW(M=16, ef_construction=64).build(ds.base)
ids = idx.search(ds.queries[0], k=10, ef=64)
```

## Layout

```
src/vsearch/
  data.py      datasets, exact k-NN ground truth, recall@k
  kmeans.py    k-means++ and chunked Lloyd iterations
  indexes.py   Flat, IVFFlat, ProductQuantizer, IVFPQ, HNSW, HyperplaneLSH
  bench.py     recall / QPS / latency / memory sweeps
  cli.py       benchmark runner and plots
tests/         12 tests: exact Flat search and ground truth, k-means, PQ reconstruction and ADC,
               IVF recall vs nprobe, PQ re-ranking, HNSW graph validity, LSH multi-probe, CLI smoke test
```

## References

- Jégou, Douze & Schmid (2011). *Product quantization for nearest neighbor search.* IEEE TPAMI.
- Malkov & Yashunin (2018). *Efficient and robust approximate nearest neighbor search using hierarchical navigable small world graphs.* IEEE TPAMI.
- Charikar (2002). *Similarity estimation techniques from rounding algorithms.* STOC.
- Lv, Josephson, Wang, Charikar & Li (2007). *Multi-probe LSH.* VLDB.
- Aumüller, Bernhardsson & Faithfull (2020). *ANN-Benchmarks.* Information Systems.

## License

MIT
