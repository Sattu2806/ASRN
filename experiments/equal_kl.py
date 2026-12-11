"""Size at which a WaterSIC curve matches GPTQ int4's dev KL (log-KL interpolated between rates).

Reads results/allocate*/results.json. For each curve (wsic-uniform, wsic-alloc, wsic-alloc-seq) the
points (size_mb, log dev KL) are sorted by size and linearly interpolated at log(KL of the baseline).
Outside the measured range it extrapolates from the two nearest points (marked "extrap").
"""
from __future__ import annotations
import argparse, json, math, pathlib


def size_at_kl(points, kl):
    pts = sorted(points)  # (size, kl)
    y = math.log(kl)
    for (s0, k0), (s1, k1) in zip(pts, pts[1:]):
        if min(k0, k1) <= kl <= max(k0, k1):
            t = (y - math.log(k0)) / (math.log(k1) - math.log(k0))
            return s0 + t * (s1 - s0), False
    (s0, k0), (s1, k1) = pts[-2:] if kl < pts[-1][1] else pts[:2]
    t = (y - math.log(k0)) / (math.log(k1) - math.log(k0))
    return s0 + t * (s1 - s0), True


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dirs", nargs="+", help="results/allocate dirs")
    a = ap.parse_args()
    for d in a.dirs:
        rows = json.loads((pathlib.Path(d) / "results.json").read_text())["rows"]
        kl = lambda r: r["metrics"]["distill_val"]["kl"]
        base = {r["arm"]: r for r in rows if r["arm"].startswith("gptq4") or r["arm"] == "gptq-g64-4"}
        print(f"\n## {d}")
        if "gptq-g64-4" in base:  # strong_baseline table: block linears only, curve = wsic-R arms
            b = base["gptq-g64-4"]
            pts = [(r["size_mb"], kl(r)) for r in rows if r["arm"].startswith("wsic-")]
            s, ex = size_at_kl(pts, kl(b))
            print(f"baseline gptq-g64-4: {b['size_mb']:.3f} MB, dev KL {kl(b):.4f}\n  wsic             size at equal KL "
                  f"{s:.3f} MB  -> {100 * (1 - s / b['size_mb']):.1f}% smaller" + ("  (extrap)" if ex else ""))
            continue
        for bname, b in base.items():
            print(f"baseline {bname}: {b['size_mb']:.3f} MB, dev KL {kl(b):.4f}, V2 top-1 {b['metrics']['imagenetv2']['top1']:.4f}")
            for curve in ("wsic-uniform", "wsic-alloc", "wsic-alloc-seq"):
                pts = [(r["size_mb"], kl(r)) for r in rows
                       if r["arm"].rsplit("-", 1)[0] == curve]
                if len(pts) < 2:
                    continue
                s, ex = size_at_kl(pts, kl(b))
                print(f"  {curve:16s} size at equal KL {s:.3f} MB  -> {100 * (1 - s / b['size_mb']):.1f}% smaller"
                      + ("  (extrap)" if ex else ""))


if __name__ == "__main__":
    main()
