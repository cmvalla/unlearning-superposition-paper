# Nonlinear Superposition–Unlearning Phase Transition & Uncertainty Principle

Pure-research investigation into the fundamental geometric and information-theoretic limits of **Machine Unlearning** in neural networks operating under **nonlinear superposition** (Elhage et al., 2022).

## Core Hypothesis
While linear associative memory analyses show that superposition ($M > d$) induces editing interference via the Welch bound, real neural networks store $M \gg d$ features nearly losslessly via **nonlinearity (ReLU/GeLU) + negative bias + sparsity $S$**.

We investigate whether nonlinear superposition induces a **3-regime phase diagram** in $(M/d, S)$:
1. **Regime I — Orthogonally Unlearnable ($M \le d$)**: Exact erasure, $\Delta\mathcal{L}_{\text{retain}} = 0$, high relearning resistance.
2. **Regime II — The Illusion of Unlearning / Dead-Cone Masking ($M > d$, high $S$)**: Behavioral (output-level) unlearning achieves $\approx 0$ forget accuracy *and* $\approx 0$ collateral retain damage by pushing forgotten concepts into the ReLU dead cone, while leaving the latent geometry intact (enabling rapid relearning and high linear-probe decodability). In contrast, **representation-level (relearning-resistant) unlearning** breaks the ReLU interference shield and incurs a strictly positive collateral damage lower bound.
3. **Regime III — Catastrophic Entanglement ($M \gg d$)**: Even behavioral suppression triggers collateral degradation on retained features.

## Repository Structure
- `src/`: Core models, unlearning operators, relearning & probing evaluators.
- `experiments/`: Reproducible experimental scripts (Phase 1: Nonlinear Toy Models; Phase 2: Micro-Transformers; Phase 3: Open-weight LLM validation).
- `results/`: Saved JSON metrics and generated phase-diagram figures.
- `paper/`: LaTeX manuscript (drafted only after empirical verification & theorem proof).

## Reproducibility (Apple Silicon M2 Max / PyTorch MPS)
```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python torch numpy scipy matplotlib tqdm
.venv/bin/python experiments/phase1_falsification.py
```
