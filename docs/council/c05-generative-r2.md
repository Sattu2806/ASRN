# c05-generative — Round 2

## 1. Critique

**Strongest ideas**
- **c02 sensitivity-aware ECSQ (WaterSIC).** It is the only gain *measured on our model*: 0.60 bit/weight (bpw) over per-matrix ECSQ, split as 0.21 per-column step + 0.39 GPTQ error feedback + 0.18 waterfilling. This came from high-rate formulas and layer-output MSE, so treat it as an upper bound near 2.5 bpw. It agrees with c09's point that sensitivity, not code geometry, is the only lever above ~10%.
- **c04 recipe bugs.** Our scales are recomputed as absmax/qmax, the grid wastes a level, and int3/int2 have never been QAT-trained. So every current baseline row is a straw man. The strong baseline must be learned-scale (LSQ) QAT at equal budget.
- **c09 protocol.**
  - Hold out a dev split for tuning and use V2 only for the final curves.
  - Measure bytes from a real encode/decode round trip.
  - Report two accuracy targets (0.618, 0.598).
  - Give every method the same training budget.
  - Include a MobileViT sanity check.

  Without these, no claim will hold up.

**Weakest ideas / wrong or double-counted numbers**
- **"Rotation gives 0.3–0.7 bpw / 10–25%" (c03 S1, and partly my own S1).** c08 measured the entropy-coded rate at equal MSE: 3.550 bpw unrotated vs 3.569 rotated, so rotation gains nothing. My kurtosis probe agrees: three of the four roles are already ~3.1–3.7. Under entropy coding, rotation only helps by enabling per-row scales and by making GPTQ more robust.
- **Double counting across proposals.**
  - **Group-scale removal (0.25 bpw)** was counted by c01, c04, c06 and c08. It is a gain only against grouped fixed-rate baselines. Our ECSQ already uses one step per matrix.
  - **Entropy coding (c04 S2, "10–13%")** is already inside the ECSQ baseline.
  - **GPTQ/LDLQ error feedback** appears in c01, c02, c07 S1, c08 S1 and c10 S1. It is the same ~0.39 bpw, it counts once, and it is established.
  - **Non-block quantization (~0.5 MB; c02, c03, c06, c10)** applies to both arms. It makes 30% *reachable* but is not a win.
  - **TCQ, lattice and MIRACLE's space-filling gain** all draw on the same ≤0.25 bpw. They do not add up. c01's "0.25–0.4 bpw TCQ over ECSQ" overstates this. c08's aborted D4 run (D4 worse than Z at 2.5 bit) argues for ≤0.1 bpw in practice.
- **Weight tying/sharing, including my own S2.** My probe gave ~0.99 relative error between adjacent layers. c03 shows sharing needs R² ≥ 0.71 for 30%. Tying works only with pretraining-scale training. MiniViT's result used 300-epoch ImageNet.
- **c10 S3 (MIRACLE, stochastic weight coding).** It is costly, has been validated only on LeNet/VGG, and overlaps the space-filling gain above.

## 2. Revision
- I drop tying (S2) as a near-term bet: under 5% chance on our budget. Revisit it only when training the future generator from scratch.
- I demote my S1 from "rotation + TCQ" to a deployment format. A fixed-rate computed-code trellis, decoded once into int8, keeps file size close to the entropy-coded size with fixed RAM. It is worth ≤0.1 bpw in size.
- I endorse the sensitivity + training stack.

## 3. Combined plan and arithmetic
**Strong baseline:**
- GPTQ (act-order, per-row learned scales) + ECSQ;
- LSQ-QAT at the same budget;
- head and patch embed at 6 bit, ≈0.25 MB.

I assume it lands at ~2.6 bpw for the target accuracy: 2.6 × 0.664 + 0.25 ≈ **1.98 MB**.

**Increments over that baseline:**

| component | bpw | status |
|---|---|---|
| per-column step + within-layer waterfilling (WaterSIC) | 0.2–0.3 | ICML'26, established |
| cross-layer KL-sensitivity allocation | 0.1–0.2 | known idea; overlaps c01 S2, c03 S2, c10 S1 |
| entropy-penalized QAT | 0.1–0.3 | overlaps allocation, because it learns allocation |
| attention GL(64) gauge fix | ≤0.14 | exact 5.6% of block bits, if conditioning is OK |
| trellis/lattice | ≤0.1 | |

- **Sum:** ≈0.85 bpw. Blocks go from 2.6 to 1.75 bpw, giving 1.41 MB, i.e. **−29%**.
- **Discounted for overlap (~60% realised):** ≈0.5 bpw. Blocks go to 2.1 bpw, giving 1.64 MB, i.e. **−17%**.
- **If WaterSIC is counted as part of the established baseline:** about −10%.

**Genuinely novel:** only the combination applied to a ViT, the KL-allocated entropy-penalized QAT, and the gauge fix. Everything else is established.

Beating this needs a *function* change: a bigger model at lower bits (c04 S3, ParetoQ) or a different small architecture. That is GPU-scale work.

## 4. Vote
1. **WaterSIC vs GPTQ vs ECSQ** at 2.5 and 3.0 bpw, no training, real coded bytes, on the dev split. This fixes the strong baseline and measures the largest lever.
2. **Fixed QAT recipe** (MSE-clip init, symmetric grid, LSQ) at int3/2.5 with equal steps, ± entropy penalty over 3 λ values. This decides whether training adds more than allocation.
3. **Noise-injection KL sensitivity** per layer, then cross-layer allocation layered on #1, for ~1 h CPU.

There is also a free 10-minute check: MobileViT-XXS / MobileNetV3 at int8 on V2.

**Probability** that the combined plan reaches ≥30% smaller at equal accuracy vs the strong baseline: **≈10%**.
