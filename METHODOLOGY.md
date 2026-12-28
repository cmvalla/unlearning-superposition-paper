# Experimental Methodology & Scientific Governance

This repository adopts the strict empirical and epistemic governance standards developed in **CogniForge** (`S1-MHE` benchmark & `ADR-133`):

## 1. Multi-Seed Reproducibility (`42, 1337, 2026`)
- Every main result is evaluated across **3 fixed random seeds (`42, 1337, 2026`)** and reported as `mean ± std` (`ddof=1` sample standard deviation).
- Hardware and precision quirks (including Apple Silicon MPS floating-point non-determinism) are disclosed explicitly alongside exact package versions.

## 2. 1-Change-at-a-Time Controlled Ablations
- Base models, optimizers (`AdamW`, cosine schedule with 10% warmup, gradient clipping `1.0`), and data distributions are held **strictly identical** across all compared unlearning methods.
- Every architectural or algorithmic modification is isolated so causal attribution is unambiguous.

## 3. Matched-Operating-Point & Oracle Comparisons
- Never compare two unlearning methods at mismatched suppression or erasure levels.
- Every experiment includes:
  - **Oracle Retrain-from-Scratch** (trained exclusively on the retain set $\mathcal{R}$) as the theoretical gold standard.
  - **Linear vs. Nonlinear** comparison to isolate the exact contribution of ReLU/GeLU nonlinearity over linear Welch-bound interference.
  - **Normalized Latent Survival Ratio** ($R^2_{\text{unlearned}} / R^2_{\text{base}}$) so dense superposition regimes are fairly normalized against base decodability.

## 4. Exact Uncertainty Quantification
- Continuous metrics report `mean ± std (ddof=1)` across seeds.
- Proportions and failure/recovery rates report exact **95% Clopper-Pearson confidence intervals**.

## 5. Progression to 100% Public Real Benchmarks (Zero Circularity)
- **Phase 1 (Theory & Falsification)**: Controlled nonlinear superposition networks on synthetic sparse concepts to establish and verify the exact phase boundaries and analytical lower bound.
- **Phase 2 (Architecture Transfer)**: Micro-Transformers (5M–20M params) on synthetic multi-fact superposition tasks.
- **Phase 3 (Real Open-Weight Validation)**: Public open-weight LLMs (e.g., `Qwen2.5-3B` / `Llama-3.2-3B`) on public unlearning benchmarks (TOFU / WMDP-subset), 100% reproducible on consumer Apple Silicon (32 GB unified memory).

## 6. Epistemic Honesty & Negative-Result Disclosure (`ADR-133`)
- All experimental artifacts, failed hypotheses, and negative ablations are documented transparently rather than pruned.
- Every number reported in tables or manuscript text must trace 1:1 to committed raw JSON artifacts in `results/`.

## 7. Adversarial Peer-Review Gate (Fabio Gagliardi Standard)
Before any experiment or claim enters the manuscript, it must pass five adversarial checks inspired by Fabio Gagliardi's review methodology (`Flab/majev-bb` PR #2):
1. **Strictly Proper / Cheat-Proof Metrics**: Every recovery or erasure metric must be normalized against the trivial constant predictor (e.g., variance-explained $R^2$ over mixed active/inactive samples so a constant bias $\hat{y} = \mu$ scores exactly `0.00`, never `0.81`).
2. **Exact Compute & Step Parity**: Oracle baselines (retrain-from-scratch) must match the total optimization budget of unlearned models so $\Delta\text{MSE}$ never reflects under-training of the oracle.
3. **No Extrapolation Without Direct Measurement**: Findings in synthetic toy models are framed strictly as *controlled geometric proofs-of-concept*; claims about Transformers or LLMs require direct isolated ablations on those exact architectures.
4. **No Post-Hoc Loss Distortion**: Distinguish cleanly between training-time objective changes and post-hoc/subspace interventions.
5. **Explicit Finite-Sample & Assumption Caveats**: Every theoretical bound states its exact assumptions (frozen vs. trainable upstream $U$, linear vs. nonlinear probes, sparsity distribution) and where the bound loosens or breaks.

