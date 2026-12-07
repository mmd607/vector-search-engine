"""vsearch: approximate nearest-neighbour search from scratch, benchmarked against exact search.

  vsearch benchmark                      100k x 128-d, clustered (embedding-like) and Gaussian (worst case)
  vsearch benchmark --n 20000 --queries 200 --datasets clustered    quick look
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from .bench import benchmark, qps_at_recall
from .data import make_dataset

COLORS = {"flat": "#111827", "IVF-Flat": "#2563eb", "IVF-PQ16": "#f59e0b", "IVF-PQ16 + re-rank": "#d97706",
          "HNSW": "#16a34a", "LSH": "#dc2626"}


def _color(name):
    for k in sorted(COLORS, key=len, reverse=True):
        if name.startswith(k):
            return COLORS[k]
    return None


def plot(all_res: dict, out: Path) -> Path:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    names = list(all_res)
    fig, axes = plt.subplots(2, len(names), figsize=(7.5 * len(names), 10), squeeze=False)
    for j, dname in enumerate(names):
        for res in all_res[dname]:
            pts = res["points"]
            r = [p["recall"] for p in pts]
            c = _color(res["index"])
            ax = axes[0, j]
            if res["knob"] is None:
                ax.scatter(r, [p["qps"] for p in pts], marker="*", s=180, color=c, label=f"{res['index']} (single query)", zorder=3)
            else:
                ax.plot(r, [p["qps"] for p in pts], "o-", color=c, label=res["index"])
            ax = axes[1, j]
            if res["knob"] is not None:
                ax.plot(r, [p["ndis_per_query"] for p in pts], "o-", color=c, label=res["index"])
            else:
                ax.axhline(pts[0]["ndis_per_query"], color=c, ls="--", label="exact search")
        ax = axes[0, j]
        ax.set_yscale("log")
        ax.set(xlabel="recall@10", ylabel="queries / second (one query at a time)", title=f"{dname}: speed vs recall")
        ax.axvline(0.9, color="grey", lw=0.8, ls=":")
        ax.legend(fontsize=8)
        ax = axes[1, j]
        ax.set_yscale("log")
        ax.set(xlabel="recall@10", ylabel="full-precision distance computations / query",
               title=f"{dname}: work per query (hardware-independent)")
        ax.legend(fontsize=8)
    fig.tight_layout()
    p = out / "benchmark.png"
    fig.savefig(p, dpi=100)
    plt.close(fig)
    return p


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="vsearch", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("benchmark")
    b.add_argument("--n", type=int, default=100_000)
    b.add_argument("--queries", type=int, default=1000)
    b.add_argument("--datasets", default="clustered,gaussian")
    b.add_argument("--quick", action="store_true", help="fewer parameter settings")
    b.add_argument("--out", type=Path, default=Path("outputs"))
    b.add_argument("--no-plot", action="store_true")
    a = ap.parse_args(argv)
    a.out.mkdir(parents=True, exist_ok=True)
    all_res = {}
    for dname in a.datasets.split(","):
        t = time.time()
        ds = make_dataset(dname, n=a.n, n_queries=a.queries)
        print(f"== {dname}: {a.n:,} x {ds.base.shape[1]}-d, {a.queries} queries (data + ground truth {time.time() - t:.0f}s)")
        all_res[dname] = benchmark(ds, quick=a.quick)
        flat = all_res[dname][0]
        print(f"  exact search, batched BLAS: {flat['batch_qps']:.0f} qps")
        print("  throughput at recall >= 0.9 / 0.95 / 0.99 (single query):")
        for r in all_res[dname]:
            vals = [qps_at_recall(r, t) for t in (0.9, 0.95, 0.99)]
            print(f"    {r['index']:22s} " + "  ".join(f"{v:7.0f}" if v else "      -" for v in vals))
    (a.out / "results.json").write_text(json.dumps(all_res, indent=1, default=lambda o: float(o) if isinstance(o, np.floating) else str(o)))
    if not a.no_plot:
        print(f"Plot: {plot(all_res, a.out)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
