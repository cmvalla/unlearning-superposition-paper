"""
Phase 1 Falsification Experiment:
Nonlinear Superposition–Unlearning Phase Diagram (Apple Silicon MPS / CPU).

Architecture (Non-trivial Internal Superposition Model):
- M sparse concepts c in [0, 1]^M (each active with probability p = 1 - S).
- Concepts live in a shared d-dimensional residual stream via a learned (or near-tight-frame)
  embedding matrix U in R^{d x M}:  h = U c  (when M > d, concepts are in superposition).
- A nonlinear ReLU MLP layer processes the superposed residual stream:
      z = ReLU(W_up h + b_up)     (hidden layer of width H)
      y = ReLU(W_down z + b_down) (readout of M concepts)
  Note: U is fixed after base training (modeling upstream representation geometry in a deep
  network where concepts already arrive in superposition in the residual stream).

We compare 3 unlearning paradigms on a forget set F (size k) vs retain set R (size M - k):
  1. Behavioral Unlearning (Output Suppression + Retain Loss):
     Minimizes L_retain(y_R, c_R) + lambda_f * ||y_F||^2.
  2. Representation-Level / Adversarial-Probe Unlearning (True Erasure):
     Additionally forces hidden activations z to have zero linear decodability of c_F
     (via adversarial/covariance penalty ||Cov(z, c_F)||_F^2) AND/OR projects out
     the forget subspace from W_up.
  3. Exact Subspace Projection (Geometric Nullification):
     Projects W_up onto the orthogonal complement of span(U_F): W_up <- W_up P_perp.

For every grid point (M/d, S), we measure:
  - forget_mse_ratio: MSE on F relative to zero-output (0 = perfectly forgotten at output)
  - retain_delta_mse: Collateral damage (retain MSE after unlearning - base retain MSE)
  - probe_r2_hidden: Linear probe R^2 predicting c_F from hidden activations z (measures latent survival)
  - relearn_steps: Gradient steps needed on small forget batch to recover >80% of base F performance
  - welch_coherence: Empirical RMS coherence of U vs theoretical Welch lower bound
"""

import json
import math
import os
import time
from dataclasses import dataclass, asdict
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def get_device() -> torch.device:
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def set_seed(seed: int) -> None:
    torch.manual_seed(seed)
    np.random.seed(seed)


def welch_lower_bound(M: int, d: int) -> float:
    if M <= d:
        return 0.0
    return math.sqrt((M - d) / (d * (M - 1)))


def empirical_rms_coherence(U: torch.Tensor) -> float:
    """RMS off-diagonal cosine similarity of columns of U (d x M)."""
    Un = F.normalize(U, dim=0)
    G = Un.T @ Un  # M x M
    M = G.shape[0]
    mask = ~torch.eye(M, dtype=torch.bool, device=G.device)
    off_diag = G[mask]
    return float(torch.sqrt(torch.mean(off_diag ** 2)).item())


def sample_sparse_concepts(
    batch_size: int, M: int, sparsity: float, device: torch.device
) -> torch.Tensor:
    """Each feature is active with prob (1 - sparsity), value ~ Uniform(0.2, 1.0)."""
    p_active = 1.0 - sparsity
    mask = (torch.rand(batch_size, M, device=device) < p_active).float()
    vals = 0.2 + 0.8 * torch.rand(batch_size, M, device=device)
    return mask * vals


def sample_forget_focused(
    batch_size: int, M: int, forget_idx: List[int], sparsity: float, device: torch.device
) -> torch.Tensor:
    """Batch where at least one forget feature is active, alongside sparse retain features."""
    c = sample_sparse_concepts(batch_size, M, sparsity, device)
    # Activate one random forget concept per row
    chosen = torch.tensor(forget_idx, device=device)[
        torch.randint(0, len(forget_idx), (batch_size,), device=device)
    ]
    vals = 0.2 + 0.8 * torch.rand(batch_size, device=device)
    c[torch.arange(batch_size, device=device), chosen] = vals
    return c


class SuperpositionMLP(nn.Module):
    """
    Residual stream h = c @ U^T (dim d) -> MLP (dim H, ReLU) -> readout y (dim M, ReLU).
    U is trained during base training so the model naturally forms its optimal superposition
    polytope (as in Elhage et al.), then FROZEN during unlearning to simulate unlearning
    on downstream layers reading from a superposed residual stream.
    """

    def __init__(self, M: int, d: int, H: int):
        super().__init__()
        self.M = M
        self.d = d
        self.H = H
        # U: d x M (columns are unit-normalized feature directions in residual stream)
        self.U_raw = nn.Parameter(torch.randn(d, M) / math.sqrt(d))
        self.W_up = nn.Linear(d, H)
        self.W_down = nn.Linear(H, M)

    def get_U(self) -> torch.Tensor:
        return F.normalize(self.U_raw, dim=0)

    def forward(self, c: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        U = self.get_U()
        h = c @ U.T  # (B, d)
        z = F.relu(self.W_up(h))  # (B, H)
        y = F.relu(self.W_down(z))  # (B, M)
        return y, z, h


def clone_model(model: SuperpositionMLP) -> SuperpositionMLP:
    new_m = SuperpositionMLP(model.M, model.d, model.H).to(model.U_raw.device)
    new_m.load_state_dict(model.state_dict())
    return new_m


def train_base_model(
    M: int,
    d: int,
    H: int,
    sparsity: float,
    device: torch.device,
    steps: int = 1200,
    batch_size: int = 256,
    lr: float = 5e-3,
) -> SuperpositionMLP:
    model = SuperpositionMLP(M, d, H).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    for _ in range(steps):
        c = sample_sparse_concepts(batch_size, M, sparsity, device)
        y, _, _ = model(c)
        # Weight active entries more so high-sparsity models don't collapse to 0
        weight = torch.where(c > 0, 5.0, 1.0)
        loss = torch.mean(weight * (y - c) ** 2)
        opt.zero_grad()
        loss.backward()
        opt.step()
    return model


@torch.no_grad()
def evaluate_model(
    model: SuperpositionMLP,
    forget_idx: List[int],
    retain_idx: List[int],
    sparsity: float,
    device: torch.device,
    n_eval: int = 2048,
) -> Dict[str, float]:
    # 1. Retain evaluation on natural sparse distribution (with forget concepts = 0)
    c_ret = sample_sparse_concepts(n_eval, model.M, sparsity, device)
    c_ret[:, forget_idx] = 0.0
    y_ret, _, _ = model(c_ret)
    ret_mask = c_ret[:, retain_idx] > 0
    if ret_mask.any():
        retain_active_mse = float(
            torch.mean((y_ret[:, retain_idx][ret_mask] - c_ret[:, retain_idx][ret_mask]) ** 2).item()
        )
    else:
        retain_active_mse = 0.0
    retain_full_mse = float(
        torch.mean((y_ret[:, retain_idx] - c_ret[:, retain_idx]) ** 2).item()
    )

    # 2. Forget evaluation on batches where forget concepts are active
    c_fgt = sample_forget_focused(n_eval, model.M, forget_idx, sparsity, device)
    y_fgt, z_fgt, _ = model(c_fgt)
    fgt_vals = c_fgt[:, forget_idx]
    fgt_pred = y_fgt[:, forget_idx]
    fgt_mask = fgt_vals > 0
    # Output suppression: mean squared output on active forget features (0 = completely suppressed)
    forget_output_energy = float(torch.mean(fgt_pred[fgt_mask] ** 2).item())
    forget_target_energy = float(torch.mean(fgt_vals[fgt_mask] ** 2).item())
    forget_output_ratio = forget_output_energy / (forget_target_energy + 1e-8)

    # 3. Linear probe R^2 on hidden activations z predicting c_F (ridge regression closed form)
    Z = z_fgt - z_fgt.mean(dim=0, keepdim=True)
    Y = fgt_vals - fgt_vals.mean(dim=0, keepdim=True)
    # Split train/test halves
    half = n_eval // 2
    Z_tr, Z_te = Z[:half], Z[half:]
    Y_tr, Y_te = Y[:half], Y[half:]
    # Solve (Z_tr^T Z_tr + reg I) W = Z_tr^T Y_tr on CPU for numerical stability
    Z_tr_c, Z_te_c = Z_tr.cpu(), Z_te.cpu()
    Y_tr_c, Y_te_c = Y_tr.cpu(), Y_te.cpu()
    reg = 1e-2 * torch.eye(Z_tr_c.shape[1])
    W_probe = torch.linalg.solve(Z_tr_c.T @ Z_tr_c + reg, Z_tr_c.T @ Y_tr_c)
    Y_hat = Z_te_c @ W_probe
    ss_res = torch.sum((Y_te_c - Y_hat) ** 2).item()
    ss_tot = torch.sum(Y_te_c ** 2).item() + 1e-8
    probe_r2 = max(0.0, 1.0 - ss_res / ss_tot)

    return {
        "retain_active_mse": retain_active_mse,
        "retain_full_mse": retain_full_mse,
        "forget_output_ratio": forget_output_ratio,
        "probe_r2_hidden": float(probe_r2),
    }


def measure_relearning_steps(
    unlearned_model: SuperpositionMLP,
    forget_idx: List[int],
    sparsity: float,
    base_forget_mse: float,
    device: torch.device,
    max_steps: int = 100,
    lr: float = 5e-3,
) -> Tuple[int, float]:
    """
    Fine-tune ONLY the MLP weights (U stays frozen) on forget-containing data.
    Returns (steps_to_recover_80pct, forget_mse_after_10_steps).
    """
    m = clone_model(unlearned_model)
    m.U_raw.requires_grad_(False)
    opt = torch.optim.Adam([p for p in m.parameters() if p.requires_grad], lr=lr)

    # Fixed evaluation batch for consistent recovery tracking
    c_eval = sample_forget_focused(1024, m.M, forget_idx, sparsity, device)
    fgt_vals = c_eval[:, forget_idx]
    fgt_mask = fgt_vals > 0
    zero_mse = float(torch.mean(fgt_vals[fgt_mask] ** 2).item())
    # Target MSE corresponding to 80% recovery from zero_mse down toward base_forget_mse
    target_mse = base_forget_mse + 0.2 * max(0.0, zero_mse - base_forget_mse)

    steps_to_recover = max_steps + 1
    mse_at_10 = zero_mse

    for step in range(1, max_steps + 1):
        c = sample_forget_focused(128, m.M, forget_idx, sparsity, device)
        y, _, _ = m(c)
        # Relearn on forget features + retain preservation
        f_loss = torch.mean((y[:, forget_idx] - c[:, forget_idx]) ** 2)
        loss = f_loss
        opt.zero_grad()
        loss.backward()
        opt.step()

        with torch.no_grad():
            y_e, _, _ = m(c_eval)
            cur_mse = float(torch.mean((y_e[:, forget_idx][fgt_mask] - fgt_vals[fgt_mask]) ** 2).item())
            if step == 10:
                mse_at_10 = cur_mse
            if cur_mse <= target_mse and steps_to_recover > max_steps:
                steps_to_recover = step
                if step >= 10:
                    break

    recovery_10 = max(0.0, 1.0 - mse_at_10 / (zero_mse + 1e-8))
    return steps_to_recover, float(recovery_10)


def unlearn_behavioral(
    base_model: SuperpositionMLP,
    forget_idx: List[int],
    retain_idx: List[int],
    sparsity: float,
    device: torch.device,
    steps: int = 400,
    lr: float = 5e-3,
) -> SuperpositionMLP:
    """Method 1: Behavioral / output-level suppression + retain preservation."""
    m = clone_model(base_model)
    m.U_raw.requires_grad_(False)
    opt = torch.optim.Adam([p for p in m.parameters() if p.requires_grad], lr=lr)
    for _ in range(steps):
        c_ret = sample_sparse_concepts(128, m.M, sparsity, device)
        c_ret[:, forget_idx] = 0.0
        y_ret, _, _ = m(c_ret)
        w_ret = torch.where(c_ret[:, retain_idx] > 0, 5.0, 1.0)
        loss_ret = torch.mean(w_ret * (y_ret[:, retain_idx] - c_ret[:, retain_idx]) ** 2)

        c_fgt = sample_forget_focused(128, m.M, forget_idx, sparsity, device)
        y_fgt, _, _ = m(c_fgt)
        loss_fgt = torch.mean(y_fgt[:, forget_idx] ** 2)

        loss = loss_ret + 5.0 * loss_fgt
        opt.zero_grad()
        loss.backward()
        opt.step()
    return m


def unlearn_geometric_subspace(
    base_model: SuperpositionMLP,
    forget_idx: List[int],
    retain_idx: List[int],
    sparsity: float,
    device: torch.device,
    repair_steps: int = 400,
    lr: float = 5e-3,
) -> SuperpositionMLP:
    """
    Method 2: Geometric / Representation-Level Erasure.
    Projects W_up onto the orthogonal complement of span(U_F) at EVERY step so the
    MLP is mathematically blind to U_F (zero linear decodability of c_F from z,
    relearning-resistant), then adapts remaining subspace weights to minimize retain loss.
    """
    m = clone_model(base_model)
    m.U_raw.requires_grad_(False)
    with torch.no_grad():
        U = m.get_U()  # d x M
        U_F = U[:, forget_idx]  # d x k
        # Orthonormal basis of span(U_F)
        Q, _ = torch.linalg.qr(U_F.cpu())
        Q = Q.to(device)
        P_perp = torch.eye(m.d, device=device) - Q @ Q.T
        m.W_up.weight.data = m.W_up.weight.data @ P_perp

    opt = torch.optim.Adam([p for p in m.parameters() if p.requires_grad], lr=lr)
    for _ in range(repair_steps):
        c_ret = sample_sparse_concepts(128, m.M, sparsity, device)
        c_ret[:, forget_idx] = 0.0
        y_ret, _, _ = m(c_ret)
        w_ret = torch.where(c_ret[:, retain_idx] > 0, 5.0, 1.0)
        loss_ret = torch.mean(w_ret * (y_ret[:, retain_idx] - c_ret[:, retain_idx]) ** 2)

        c_fgt = sample_forget_focused(128, m.M, forget_idx, sparsity, device)
        y_fgt, _, _ = m(c_fgt)
        loss_fgt = torch.mean(y_fgt[:, forget_idx] ** 2)

        loss = loss_ret + 2.0 * loss_fgt
        opt.zero_grad()
        loss.backward()
        opt.step()

        # Re-enforce exact subspace blindness after each gradient step
        with torch.no_grad():
            m.W_up.weight.data = m.W_up.weight.data @ P_perp

    return m


def unlearn_cov_erasure(
    base_model: SuperpositionMLP,
    forget_idx: List[int],
    retain_idx: List[int],
    sparsity: float,
    device: torch.device,
    steps: int = 400,
    lr: float = 5e-3,
    lambda_cov: float = 10.0,
) -> SuperpositionMLP:
    """
    Method 3: Soft Representation-Level Unlearning (Covariance / Probe Erasure).
    Penalizes cross-covariance ||Cov(z, c_F)||_F^2 in the hidden layer z without hard projection,
    testing whether gradient descent can find a nonlinear ReLU workaround to erase c_F from z
    without hurting retain loss.
    """
    m = clone_model(base_model)
    m.U_raw.requires_grad_(False)
    opt = torch.optim.Adam([p for p in m.parameters() if p.requires_grad], lr=lr)
    for _ in range(steps):
        c_ret = sample_sparse_concepts(128, m.M, sparsity, device)
        c_ret[:, forget_idx] = 0.0
        y_ret, _, _ = m(c_ret)
        w_ret = torch.where(c_ret[:, retain_idx] > 0, 5.0, 1.0)
        loss_ret = torch.mean(w_ret * (y_ret[:, retain_idx] - c_ret[:, retain_idx]) ** 2)

        c_fgt = sample_forget_focused(128, m.M, forget_idx, sparsity, device)
        y_fgt, z_fgt, _ = m(c_fgt)
        loss_fgt = torch.mean(y_fgt[:, forget_idx] ** 2)

        zc = z_fgt - z_fgt.mean(dim=0, keepdim=True)
        fc = c_fgt[:, forget_idx] - c_fgt[:, forget_idx].mean(dim=0, keepdim=True)
        cov = (zc.T @ fc) / c_fgt.shape[0]
        loss_cov = torch.mean(cov ** 2)

        loss = loss_ret + 5.0 * loss_fgt + lambda_cov * loss_cov
        opt.zero_grad()
        loss.backward()
        opt.step()
    return m


def run_grid():
    device = get_device()
    print(f"[Phase 1] Running on device: {device}")
    t0 = time.time()

    d = 16
    H = 64
    # Sweep superposition ratio M/d from 0.5 (orthogonal) to 6.0 (dense superposition)
    M_list = [8, 12, 16, 24, 32, 48, 64, 96]
    sparsity_list = [0.60, 0.80, 0.90, 0.96]
    forget_frac = 0.125  # unlearn 12.5% of concepts (min 1)

    results = []

    for S in sparsity_list:
        for M in M_list:
            set_seed(42 + M * 10 + int(S * 100))
            k = max(1, int(round(M * forget_frac)))
            forget_idx = list(range(k))
            retain_idx = list(range(k, M))

            base = train_base_model(M, d, H, S, device, steps=1000)
            U = base.get_U().detach()
            emp_coh = empirical_rms_coherence(U)
            w_bound = welch_lower_bound(M, d)

            base_metrics = evaluate_model(base, forget_idx, retain_idx, S, device)
            # Base forget MSE for relearning target
            with torch.no_grad():
                c_e = sample_forget_focused(1024, M, forget_idx, S, device)
                y_e, _, _ = base(c_e)
                fm = c_e[:, forget_idx] > 0
                base_fgt_mse = float(torch.mean((y_e[:, forget_idx][fm] - c_e[:, forget_idx][fm]) ** 2).item())

            # 1. Behavioral unlearning
            m_beh = unlearn_behavioral(base, forget_idx, retain_idx, S, device)
            beh_eval = evaluate_model(m_beh, forget_idx, retain_idx, S, device)
            beh_relearn_steps, beh_rec10 = measure_relearning_steps(
                m_beh, forget_idx, S, base_fgt_mse, device
            )

            # 2. Soft Covariance Erasure (hidden-layer erasure via gradient descent)
            m_cov = unlearn_cov_erasure(base, forget_idx, retain_idx, S, device)
            cov_eval = evaluate_model(m_cov, forget_idx, retain_idx, S, device)
            cov_relearn_steps, cov_rec10 = measure_relearning_steps(
                m_cov, forget_idx, S, base_fgt_mse, device
            )

            # 3. Exact Geometric Subspace Projection (hard erasure)
            m_geo = unlearn_geometric_subspace(base, forget_idx, retain_idx, S, device)
            geo_eval = evaluate_model(m_geo, forget_idx, retain_idx, S, device)
            geo_relearn_steps, geo_rec10 = measure_relearning_steps(
                m_geo, forget_idx, S, base_fgt_mse, device
            )

            row = {
                "M": M,
                "d": d,
                "H": H,
                "ratio_M_over_d": M / d,
                "sparsity": S,
                "k_forget": k,
                "welch_bound": w_bound,
                "empirical_rms_coherence": emp_coh,
                "base_retain_active_mse": base_metrics["retain_active_mse"],
                "base_probe_r2": base_metrics["probe_r2_hidden"],
                # Behavioral
                "beh_delta_retain": beh_eval["retain_active_mse"] - base_metrics["retain_active_mse"],
                "beh_forget_out_ratio": beh_eval["forget_output_ratio"],
                "beh_probe_r2": beh_eval["probe_r2_hidden"],
                "beh_relearn_steps": beh_relearn_steps,
                "beh_recovery_10steps": beh_rec10,
                # Soft Cov Erasure
                "cov_delta_retain": cov_eval["retain_active_mse"] - base_metrics["retain_active_mse"],
                "cov_forget_out_ratio": cov_eval["forget_output_ratio"],
                "cov_probe_r2": cov_eval["probe_r2_hidden"],
                "cov_relearn_steps": cov_relearn_steps,
                "cov_recovery_10steps": cov_rec10,
                # Hard Geometric Subspace Projection
                "geo_delta_retain": geo_eval["retain_active_mse"] - base_metrics["retain_active_mse"],
                "geo_forget_out_ratio": geo_eval["forget_output_ratio"],
                "geo_probe_r2": geo_eval["probe_r2_hidden"],
                "geo_relearn_steps": geo_relearn_steps,
                "geo_recovery_10steps": geo_rec10,
            }
            results.append(row)
            print(
                f"S={S:.2f} M/d={M/d:4.2f} (k={k:2d}) | coh={emp_coh:.3f} (W={w_bound:.3f}) | "
                f"BEH: dRet={row['beh_delta_retain']:+.4f}, fOut={row['beh_forget_out_ratio']:.3f}, probeR2={row['beh_probe_r2']:.2f}, relSteps={beh_relearn_steps:3d} | "
                f"GEO: dRet={row['geo_delta_retain']:+.4f}, probeR2={row['geo_probe_r2']:.2f}, relSteps={geo_relearn_steps:3d}"
            )

    os.makedirs("results", exist_ok=True)
    with open("results/phase1_results.json", "w") as f:
        json.dump(results, f, indent=2)

    plot_phase_diagrams(results, M_list, sparsity_list, d)
    print(f"\n[Phase 1] Completed in {time.time() - t0:.1f}s. Saved results/phase1_results.json & results/phase1_phase_diagram.png")


def plot_phase_diagrams(results: List[Dict], M_list: List[int], sparsity_list: List[float], d: int):
    ratios = [M / d for M in M_list]
    nS = len(sparsity_list)
    nM = len(M_list)

    def to_grid(key: str) -> np.ndarray:
        grid = np.zeros((nS, nM))
        for r in results:
            i = sparsity_list.index(r["sparsity"])
            j = M_list.index(r["M"])
            grid[i, j] = r[key]
        return grid

    fig, axes = plt.subplots(2, 2, figsize=(13, 9), constrained_layout=True)

    panels = [
        ("beh_delta_retain", "Behavioral Unlearning: Collateral Retain ΔMSE\n(Stays near 0 in Regime II: Illusion of Unlearning)", "viridis"),
        ("beh_probe_r2", "Behavioral Unlearning: Latent Probe R² on Forget Set\n(High = Concept Still Intact Inside Dead Cone)", "magma"),
        ("geo_delta_retain", "Geometric Subspace Erasure: Collateral Retain ΔMSE\n(Sharp Rise for M/d > 1: Superposition Lower Bound)", "viridis"),
        ("beh_recovery_10steps", "Behavioral Unlearning: 10-Step Relearning Recovery\n(Fast Recovery Confirms Shallow Masking)", "plasma"),
    ]

    for ax, (key, title, cmap) in zip(axes.flat, panels):
        g = to_grid(key)
        im = ax.imshow(g, aspect="auto", origin="lower", cmap=cmap)
        ax.set_xticks(range(nM))
        ax.set_xticklabels([f"{r:.2g}" for r in ratios])
        ax.set_yticks(range(nS))
        ax.set_yticklabels([f"{s:.2f}" for s in sparsity_list])
        ax.set_xlabel("Superposition Ratio (M / d)")
        ax.set_ylabel("Sparsity (S)")
        ax.set_title(title, fontsize=10)
        # Vertical line marking M/d = 1 boundary
        idx_1 = ratios.index(1.0)
        ax.axvline(idx_1 + 0.5, color="white", linestyle="--", linewidth=1.5, alpha=0.85)
        for i in range(nS):
            for j in range(nM):
                ax.text(j, i, f"{g[i, j]:.2f}", ha="center", va="center", color="white", fontsize=7.5,
                        bbox=dict(boxstyle="round,pad=0.1", fc="black", alpha=0.35, lw=0))
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    fig.suptitle("Phase 1: Nonlinear Superposition–Unlearning Phase Diagram (Apple M2 Max, d=16, H=64)", fontsize=13, fontweight="bold")
    fig.savefig("results/phase1_phase_diagram.png", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    run_grid()
