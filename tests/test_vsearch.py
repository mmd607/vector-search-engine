import numpy as np
import pytest

from vsearch.cli import main
from vsearch.data import exact_knn, make_dataset, recall_at_k, sq_dists
from vsearch.indexes import HNSW, IVFPQ, Flat, HyperplaneLSH, IVFFlat, ProductQuantizer
from vsearch.kmeans import kmeans


@pytest.fixture(scope="module")
def small():
    return make_dataset("clustered", n=3000, n_queries=60, k_gt=20)


def test_sq_dists_matches_naive():
    rng = np.random.default_rng(0)
    Q, X = rng.standard_normal((5, 16)), rng.standard_normal((40, 16))
    naive = ((Q[:, None, :] - X[None]) ** 2).sum(-1)
    assert np.allclose(sq_dists(Q, X), naive, atol=1e-9)


def test_ground_truth_and_recall(small):
    assert small.gt.shape == (60, 20)
    brute = np.argsort(((small.base[None] - small.queries[:3, None]) ** 2).sum(-1), 1)[:, :20]
    assert recall_at_k(small.gt[:3], brute, 20) == 1.0
    assert recall_at_k(np.zeros_like(small.gt), small.gt, 10) <= 0.1


def test_kmeans_finds_separated_clusters():
    rng = np.random.default_rng(1)
    centres = rng.standard_normal((5, 4)) * 20
    X = np.concatenate([c + rng.standard_normal((200, 4)) for c in centres]).astype(np.float32)
    C = kmeans(X, 5, seed=0)
    d = ((C[:, None] - centres[None]) ** 2).sum(-1)
    assert np.sort(d.min(0)).max() < 1.0  # every true centre has a learned centroid nearby


def test_flat_is_exact(small):
    f = Flat().build(small.base)
    found = [f.search(q, 10) for q in small.queries]
    assert recall_at_k(found, small.gt) == 1.0
    assert recall_at_k(f.search_batch(small.queries, 10), small.gt) == 1.0


def test_ivf_recall_grows_with_nprobe_and_is_exact_when_scanning_everything(small):
    ivf = IVFFlat(32).build(small.base)
    r = [recall_at_k([ivf.search(q, 10, nprobe=p) for q in small.queries], small.gt) for p in (1, 4, 32)]
    assert r[0] <= r[1] <= r[2] and r[2] == 1.0


def test_pq_reconstruction_and_adc():
    rng = np.random.default_rng(2)
    X = rng.standard_normal((2000, 32)).astype(np.float32)
    pq = ProductQuantizer(m=8, nbits=8).train(X)
    codes = pq.encode(X)
    assert codes.dtype == np.uint8 and codes.shape == (2000, 8)
    rel_err = ((pq.decode(codes) - X) ** 2).sum() / (X ** 2).sum()
    assert rel_err < 0.5
    q = rng.standard_normal(32).astype(np.float32)
    adc = ProductQuantizer.adc(pq.tables(q), codes[:50])
    assert np.allclose(adc, ((pq.decode(codes[:50]) - q) ** 2).sum(1), rtol=1e-4)  # ADC == distance to reconstruction


def test_ivfpq_compresses_and_reranking_helps(small):
    plain = IVFPQ(32, 16, refine=False).build(small.base)
    ref = IVFPQ(32, 16, refine=True).build(small.base)
    r_plain = recall_at_k([plain.search(q, 10, nprobe=32) for q in small.queries], small.gt)
    r_ref = recall_at_k([ref.search(q, 10, nprobe=32, rerank=100) for q in small.queries], small.gt)
    assert r_ref > r_plain and r_ref > 0.9
    assert plain.codes.nbytes == 16 * len(small.base)  # 16 bytes per vector vs 512 for float32


def test_hnsw_graph_is_valid_and_accurate(small):
    h = HNSW(8, 40).build(small.base)
    assert all(len(nb) <= 16 for nb in h.graph[0]) and all(len(nb) <= 8 for L in h.graph[1:] for nb in L)
    assert all(i not in nb for i, nb in enumerate(h.graph[0]))  # no self loops
    r = recall_at_k([h.search(q, 10, ef=64) for q in small.queries], small.gt)
    assert r > 0.95
    h.ndis = 0
    h.search(small.queries[0], 10, ef=64)
    assert h.ndis < 0.5 * len(small.base)  # far fewer distance computations than exact search


def test_lsh_multiprobe_increases_recall(small):
    lsh = HyperplaneLSH(8, 12).build(small.base)
    r1 = recall_at_k([lsh.search(q, 10, probes=1) for q in small.queries], small.gt)
    r8 = recall_at_k([lsh.search(q, 10, probes=8) for q in small.queries], small.gt)
    assert r8 >= r1


def test_gaussian_data_is_harder_than_clustered():
    """Same IVF settings: high intrinsic dimension destroys the locality ANN relies on."""
    rec = {}
    for kind in ("clustered", "gaussian"):
        ds = make_dataset(kind, n=4000, n_queries=60)
        ivf = IVFFlat(64).build(ds.base)
        rec[kind] = recall_at_k([ivf.search(q, 10, nprobe=4) for q in ds.queries], ds.gt)
    assert rec["clustered"] > rec["gaussian"] + 0.2


def test_exact_knn_chunking_consistent(small):
    assert np.array_equal(exact_knn(small.queries, small.base, 5, chunk=7), small.gt[:, :5])


def test_cli_smoke(tmp_path):
    assert main(["benchmark", "--n", "1500", "--queries", "20", "--datasets", "clustered", "--quick",
                 "--out", str(tmp_path), "--no-plot"]) == 0
    assert (tmp_path / "results.json").exists()
