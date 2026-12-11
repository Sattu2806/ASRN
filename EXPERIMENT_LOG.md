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
- 2026-12-10 22:53 — `prepare_data` — python -m experiments.prepare_data --root data — exit 0 — log: [logs/2026-12-10_2253_prepare_data.log](logs/2026-12-10_2253_prepare_data.log)
- 2026-12-10 23:15 — `allocate_vitb` — python -m experiments.allocate --model vit_base_patch16_224.augreg2_in21k_ft_in1k --threads 4 --workers 2 --device cuda --results results/allocate_vitb — exit 1 — KILLED at 23:27: float64 gram accumulation on the GPU (fp64 at 1/64 rate on consumer cards) stalled it and starved the GPU for the others; fixed (grams now float64 on CPU), to be rerun — log: [logs/2026-12-10_2315_allocate_vitb.log](logs/2026-12-10_2315_allocate_vitb.log)
- 2026-12-10 23:13 — `step2_retrain_asrn_gpu` — python -m experiments.step2_retrain --variants asrn-0.5-c8-b8 asrn-0.75-c4-b8 asrn-0.5-c6-b8 --epochs 2 --lr 1e-4 --skip-before --device cuda --workers 6 — STOPPED at 23:28 by the user (to continue tomorrow); partial — log: [logs/2026-12-10_2313_step2_retrain_asrn_gpu.log](logs/2026-12-10_2313_step2_retrain_asrn_gpu.log)
- 2026-12-10 23:13 — `strong_baseline_vitb` — python -m experiments.strong_baseline --model vit_base_patch16_224.augreg2_in21k_ft_in1k --threads 4 --workers 2 --device cuda --results results/strong_baseline_vitb — STOPPED at 23:28 by the user (to continue tomorrow); partial — log: [logs/2026-12-10_2313_strong_baseline_vitb.log](logs/2026-12-10_2313_strong_baseline_vitb.log)
- 2026-12-10 23:13 — `strong_baseline_vits` — python -m experiments.strong_baseline --model vit_small_patch16_224.augreg_in21k_ft_in1k --threads 4 --workers 2 --device cuda --results results/strong_baseline_vits — STOPPED at 23:28 by the user (to continue tomorrow); partial — log: [logs/2026-12-10_2313_strong_baseline_vits.log](logs/2026-12-10_2313_strong_baseline_vits.log)
- 2026-12-10 23:14 — `allocate_vits` — python -m experiments.allocate --model vit_small_patch16_224.augreg_in21k_ft_in1k --threads 4 --workers 2 --device cuda --results results/allocate_vits — STOPPED at 23:28 by the user (to continue tomorrow); partial — log: [logs/2026-12-10_2314_allocate_vits.log](logs/2026-12-10_2314_allocate_vits.log)
- 2026-12-11 20:42 — `step2_retrain_asrn_gpu` — python -m experiments.step2_retrain --variants asrn-0.5-c8-b8 asrn-0.75-c4-b8 asrn-0.5-c6-b8 --epochs 2 --lr 1e-4 --skip-before --device cuda --workers 4 — exit 0 — log: [logs/2026-12-11_2042_step2_retrain_asrn_gpu.log](logs/2026-12-11_2042_step2_retrain_asrn_gpu.log)
- 2026-12-11 20:42 — `allocate_vits` — python -m experiments.allocate --model vit_small_patch16_224.augreg_in21k_ft_in1k --threads 6 --workers 1 --device cuda --results results/allocate_vits — exit 0 — log: [logs/2026-12-11_2042_allocate_vits.log](logs/2026-12-11_2042_allocate_vits.log)
- 2026-12-11 20:42 — `strong_baseline_vits` — python -m experiments.strong_baseline --model vit_small_patch16_224.augreg_in21k_ft_in1k --threads 6 --workers 1 --device cuda --results results/strong_baseline_vits — exit 0 — log: [logs/2026-12-11_2042_strong_baseline_vits.log](logs/2026-12-11_2042_strong_baseline_vits.log)
- 2026-12-11 21:11 — `strong_baseline_vitb` — python -m experiments.strong_baseline --model vit_base_patch16_224.augreg2_in21k_ft_in1k --threads 6 --workers 1 --device cuda --results results/strong_baseline_vitb — exit 0 — log: [logs/2026-12-11_2111_strong_baseline_vitb.log](logs/2026-12-11_2111_strong_baseline_vitb.log)
- 2026-12-11 21:11 — `allocate_vitb` — python -m experiments.allocate --model vit_base_patch16_224.augreg2_in21k_ft_in1k --threads 6 --workers 1 --device cuda --results results/allocate_vitb — exit 0 — log: [logs/2026-12-11_2111_allocate_vitb.log](logs/2026-12-11_2111_allocate_vitb.log)
- 2026-12-11 23:26 — `equal_kl` — python -m experiments.equal_kl results/allocate results/allocate_vits results/allocate_vitb results/strong_baseline results/strong_baseline_vits results/strong_baseline_vitb — exit 0 — log: [logs/2026-12-11_2326_equal_kl.log](logs/2026-12-11_2326_equal_kl.log)
