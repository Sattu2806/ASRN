# ASRN experiment log

Every experiment run, with a link to its full console output in `logs/`.
New runs are appended automatically by `./run_logged.sh <name> <command>`.
Result summaries and interpretation live in `README.md`; result tables in `results/`.

## Run index

- 2026-12-07 — `exp1_synthetic` — python -m experiments.exp1_shared_basis — table: [results/exp1/results.md](results/exp1/results.md) (output not archived; re-runs in seconds)
- 2026-12-07 — `exp1_vit` — python -m experiments.exp1_vit — table: [results/exp1_vit/results.md](results/exp1_vit/results.md) (output not archived) ⚠️ calibrated on Imagenette train (same classes as test): inflated
- 2026-12-07 — `exp2_codebooks` — python -m experiments.exp2_codebooks — log: [logs/2026-12-07_exp2_codebooks.log](logs/2026-12-07_exp2_codebooks.log) ⚠️ same calibration caveat (minor for quantization)
- 2026-12-07 — `exp3_adaptive` — python -m experiments.exp3_adaptive — log: [logs/2026-12-07_exp3_adaptive.log](logs/2026-12-07_exp3_adaptive.log) ⚠️ same calibration caveat
- 2026-12-07 — `compare` — python -m experiments.compare — table: [results/compare/results.md](results/compare/results.md) ⚠️ same calibration caveat
- 2026-12-07 — `benchmark` — python -m experiments.benchmark (1000-class, fair calibration) — log: [logs/2026-12-07_benchmark.log](logs/2026-12-07_benchmark.log)
- 2026-12-07 — `step2_retrain` — python -m experiments.step2_retrain (int4, int3 done; ASRN runs killed at 2 h limit, relaunched below) — log: [logs/2026-12-07_step2_retrain.log](logs/2026-12-07_step2_retrain.log)
- 2026-12-07 19:46 — `flow_predictor` — python3 -m experiments.flow_predictor — exit 0 — log: [logs/2026-12-07_1946_flow_predictor.log](logs/2026-12-07_1946_flow_predictor.log)
- 2026-12-07 19:46 — `lattice_vq` — ABORTED: coder ignored lattice parity structure, so D4/E8 rates were overstated — log: [logs/2026-12-07_1946_lattice_vq_ABORTED_biased_coder.log](logs/2026-12-07_1946_lattice_vq_ABORTED_biased_coder.log)
- 2026-12-07 19:44 — `sanity_asrn` — python3 -m experiments.sanity_asrn — exit 0 — log: [logs/2026-12-07_1944_sanity_asrn.log](logs/2026-12-07_1944_sanity_asrn.log)
- 2026-12-07 20:03 — `lattice_vq` — python3 -m experiments.lattice_vq — exit 0 — log: [logs/2026-12-07_2003_lattice_vq.log](logs/2026-12-07_2003_lattice_vq.log)
- 2026-12-10 15:44 — `strong_baseline` — python3 -m experiments.strong_baseline — exit 0 — log: [logs/2026-12-10_1544_strong_baseline.log](logs/2026-12-10_1544_strong_baseline.log)
- 2026-12-10 16:36 — `allocate` — python3 -m experiments.allocate — exit 0 — log: [logs/2026-12-10_1636_allocate.log](logs/2026-12-10_1636_allocate.log)
