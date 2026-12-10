# c09-skeptic — Round 2: critique, revision, vote

## 1. Critique

**Strongest ideas**
- **c02: measured, Gram-based bit accounting.** c02 measured savings on our own model: 0.60 bpw over per-matrix ECSQ, made up of per-column step 0.21, GPTQ error feedback 0.39 and waterfilling 0.18. It also cites a published anchor: WaterSIC is about 10–15% better than QTIP at equal PPL. This is the only proposal that quantifies the headroom on the testbed itself. Caveats:
  - The figures are high-rate, layer-MSE proxies, so they overstate the gain near 2–3 bpw.
  - The largest single term, GPTQ feedback, belongs to the *baseline* and is not a gain.
- **c04: bugs in the current baseline.** c04 found three: the step is absmax/qmax with no learned clipping, one grid level is wasted, and int3/int2 were never QAT-trained. This means RTN-3 at 0.178 is partly an artefact of the code, and every ratio "vs int3/int4" in our table is inflated. Fixing these is mandatory before anyone claims anything.
- **c08 and c05: falsifying probes.**
  - c08: rotation does not lower the entropy-coded rate at equal MSE (3.550 vs 3.569 bpw), the weights are already near-Gaussian, and D4 did worse than Z.
  - c05: adjacent layers have about 0.99 relative error even after per-channel scaling.

  Together these remove three lines of work: lattices, rotation as a size lever, and weight sharing.

**Weakest ideas / wrong or double-counted numbers**
- **c01: "30–40% vs GPTQ-class is realistic / already established".**
  - The QTIP-2bit vs GPTQ-3bit anchor compares QTIP *with* fine-tuning against GPTQ *without* it, so the budgets are unequal. That is exactly the comparison the brief forbids.
  - c01 then stacks TCQ (0.25–0.4 bit over ECSQ) on top of removing group scales (0.25 bit). Our ECSQ already uses a per-matrix step, so it has no group scales to remove. And ECSQ → TCQ is bounded at about 0.1–0.2 bit (c02, c08).
- **c03 S1 (rotation: 10–25%)** is contradicted by c08's measurement. Any rise from 0.18 for RTN-3 would mostly be the clipping bug being fixed.
- **c05 S2 / MiniViT tying (about −40%).**
  - The size arithmetic assumes no accuracy loss.
  - MiniViT used full ImageNet and hundreds of epochs.
  - c05's own probe shows the tied weights would have to be re-learned from scratch.
- **Gains counted twice across proposals.**
  - c04 S2's "15–30%" counts entropy coding (10–13%) and group-scale removal (8%). Both are already in a strong ECSQ baseline.
  - Several members (c06, c10, c02-C) count the roughly 0.5 MB from quantizing non-block parameters as a lever. It applies to both sides, so it is not a gain. It is still *necessary*, because it removes the dilution that makes whole-model ratios unreachable.
- **c10 S3 (MIRACLE)** is elegant, but its gain over a QAT-trained model is unproven, and it is too expensive to run on our CPU.

## 2. Revision

- I keep the success definition: whole-model bytes measured from a real rANS round trip, targets at fp −1 and fp −3 points, a dev split separate from V2, equal saturated budgets, and at least 3 seeds.
- I add c04's fixes (learned clipping, symmetric grid) as **prerequisites for the baseline**.
- I promote WaterSIC-style allocation (c02) above my own rate-penalized QAT as the larger, better-understood increment. RD-QAT stays, but c08 shows the weights are near-Gaussian, so its gain can only come from allocation and from training-induced compressibility.
- I keep the efficient-architecture check, which takes about 10 minutes.

## 3. Combined plan, with arithmetic

**Strong baseline B\*:** learned-clip LSQ QAT + GPTQ (act-order) + ECSQ with measured bytes + per-layer sensitivity allocation + non-block parameters at 6-bit, with the same QAT budget. Assume it reaches a2 at R_B ≈ 2.7 bpw. Its whole-model size is then 2.7 × 0.664 MB + 0.30 MB = 2.09 MB. Increments on top of B\*, applied in sequence so nothing is counted twice:

| component | saving | running bpw |
|---|---|---|
| per-column step + intra-layer waterfilling beyond per-layer allocation (WaterSIC) | −0.15 to −0.25 bit | ~2.5 |
| RD-QAT vs QAT-then-code (hypothesis) | ×0.90 | ~2.25 |
| TCQ/E8 space-filling | ≤ −0.1 bit | ~2.15 |
| attention GL(64) gauge fix (c10), conditioning risk | ×0.96 | ~2.07 |

- Block bits fall about 23%. Whole model: 2.07 × 0.664 + 0.30 = 1.67 MB vs 2.09 MB, i.e. **about 20% smaller** (range 12–28%).
- Novelty: WaterSIC is from 2026 and the other ingredients are older. The only new contribution is integrating them for tiny ViTs with a rate-penalized QAT. That makes this an honest engineering paper, not a new paradigm.
- The only route to ≥30% is to change the function (a larger model at about 1.5 bpw, c04 S3, or a better architecture). That requires GPU-scale data, and the baseline has to get the same treatment.

## 4. Vote

1. **Build B\*** (c04 E0 + GPTQ + ECSQ with real rANS bytes + per-layer allocation + 6-bit non-block, on a dev split). Every claim is measured against it.
2. **WaterSIC-ViT** (c02 E1 + E2): per-column SIC + KL-sensitivity waterfilling vs B\* at equal measured bytes, before any QAT.
3. **RD-QAT vs QAT-then-code** at 374 equal steps, 3 λ values, 3 seeds. Go if ≥15% smaller at equal dev accuracy.

   Free side check: stock MobileViT-XXS / MobileNetV3 at int8/int4 on V2.

**P(combined plan ≥30% smaller at equal accuracy vs B\*) ≈ 10%.**
