"""Experiment 1 — can same-shaped layers share a common basis?

Compares, at equal parameter budgets:
  * independent: per-layer truncated SVD, W_i ≈ A_i D_i
  * shared:      one basis for all layers, W_i ≈ B C_i
  * independent-aw: per-layer SVD fitted on layer outputs (activation-aware)
  * shared-aw:   shared basis fitted on layer outputs (activation-aware whitening)
Reports relative weight error, relative layer-output error and parameter counts.
"""
from __future__ import annotations
import argparse, json, pathlib
import torch

from compression import budget as bd
from compression.metrics import rel_output_error, rel_weight_error
from compression.svd_initializer import input_whitener, low_rank, low_rank_aw, shared_basis
from experiments.synthetic import activations, weight_group


def evaluate(ws, xs, fracs):
    layers, (out_f, in_f) = len(ws), ws[0].shape
    dense = bd.dense_params(out_f, in_f, layers)
    whit = [input_whitener(x) for x in xs]
    rows = []
    for frac in fracs:
        budget = int(frac * dense)
        r = bd.rank_for_budget(out_f, in_f, layers, budget)
        k = bd.shared_rank_for_budget(out_f, in_f, layers, budget)
        ind = [a @ d for a, d in (low_rank(w, r) for w in ws)]
        methods = {
            "independent": (ind, bd.independent_params(out_f, in_f, layers, r), r),
            "shared": ([shared_basis(ws, k).weight(i).detach() for i in range(layers)],
                       bd.shared_params(out_f, in_f, layers, k), k),
        }
        ind_aw = [a @ d for a, d in (low_rank_aw(w, r, s) for w, s in zip(ws, whit))]
        methods["independent-aw"] = (ind_aw, bd.independent_params(out_f, in_f, layers, r), r)
        sb = shared_basis(ws, k, whiten=whit)
        methods["shared-aw"] = ([sb.weight(i).detach() for i in range(layers)],
                                bd.shared_params(out_f, in_f, layers, k), k)
        for name, (w_hat, params, rank) in methods.items():
            rows.append({
                "budget": frac, "method": name, "rank": rank, "params": params,
                "compression": dense / params,
                "weight_err": sum(rel_weight_error(w, h) for w, h in zip(ws, w_hat)) / layers,
                "output_err": sum(rel_output_error(x, w, h) for x, w, h in zip(xs, ws, w_hat)) / layers,
            })
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--layers", type=int, default=12)
    p.add_argument("--out", type=int, default=256)
    p.add_argument("--in", dest="in_f", type=int, default=256)
    p.add_argument("--shared-dim", type=int, default=64)
    p.add_argument("--shared-fracs", type=float, nargs="+", default=[0.0, 0.5, 0.9])
    p.add_argument("--budgets", type=float, nargs="+", default=[0.1, 0.25, 0.5])
    p.add_argument("--samples", type=int, default=2048)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--results", default="results/exp1")
    a = p.parse_args()
    torch.manual_seed(a.seed)

    all_rows = []
    for sf in a.shared_fracs:
        ws = weight_group(a.layers, a.out, a.in_f, a.shared_dim, sf, seed=a.seed)
        xs = [activations(a.samples, a.in_f, seed=a.seed + 100 + i) for i in range(a.layers)]
        for row in evaluate(ws, xs, a.budgets):
            all_rows.append({"shared_frac": sf, **row})

    out = pathlib.Path(a.results); out.mkdir(parents=True, exist_ok=True)
    (out / "results.json").write_text(json.dumps({"config": vars(a), "rows": all_rows}, indent=2))
    lines = ["| shared frac | budget | method | rank | params | ratio | weight err | output err |",
             "|---|---|---|---|---|---|---|---|"]
    for r in all_rows:
        lines.append(f"| {r['shared_frac']:.1f} | {r['budget']:.0%} | {r['method']} | {r['rank']} | "
                     f"{r['params']:,} | {r['compression']:.1f}x | {r['weight_err']:.4f} | {r['output_err']:.4f} |")
    table = "\n".join(lines)
    (out / "results.md").write_text(table + "\n")
    print(table)


if __name__ == "__main__":
    main()
