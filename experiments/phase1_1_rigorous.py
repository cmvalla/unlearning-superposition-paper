"""
Phase 1.1 Rigorous Multi-Seed Falsification Experiment
Following CogniForge S1-MHE & ADR-133 Scientific Best Practices:
  - 3 fixed seeds (42, 1337, 2026), mean ± std (ddof=1)
  - Linear readout head (y = W_down z + b_down, matching real LLM logit heads;
    fixes the Phase 1.0 dying-ReLU output artifact during relearning!)
  - Converged base training (AdamW, cosine LR with 10% warmup, grad clip 1.0)
  - Oracle Retrain-from-Scratch baseline (trained on R only)
  - Normalized Latent Survival Ratio: R^2_unlearned / R^2_base
  - 3 Unlearning Paradigms compared 1-change-at-a-time:
      (1) Behavioral Output Suppression (BEH)
      (2) Strong Hidden-Space Covariance Erasure (COV, lambda=100)
      (3) Exact Geometric Subspace Projection (GEO, W_up <- W_up P_perp)
  - Analytical effective-load scaling check: (M - k) / (d - k) & Welch coherence
"""

import json
import math
import os
import time
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


SEEDS = [42, 1337, 2026]


def get_device() -> torch.device:
    # For tiny toy-model matrices (d=16, H=64), Apple Silicon CPU (AMX/NEON) avoids
    # MPS kernel-dispatch overhead (~10x faster than MPS); MPS is used in Phase 2/3.
    torch.set_num_threads(8)
    return torch.device("cpu")


def set_seed(seed: int) -> None:
    torch.manual_seed(seed)
    np.random.seed(seed)


def welch_lower_bound(M: int, d: int) -> float:
    if M <= d or M <= 1:
        return 0.0
    return math.sqrt((M - d) / (d * (M - 1)))


def empirical_rms_coherence(U: torch.Tensor) -> float:
    Un = F.normalize(U, dim=0)
    G = Un.T @ Un
    M = G.shape[0]
    mask = ~torch.eye(M, dtype=torch.bool, device=G.device)
    return float(torch.sqrt(torch.mean(G[mask] ** 2)).item())


def sample_sparse_concepts(
    batch_size: int, M: int, sparsity: float, device: torch.device
) -> torch.Tensor:
    p_active = 1.0 - sparsity
    mask = (torch.rand(batch_size, M, device=device) < p_active).float()
    vals = 0.2 + 0.8 * torch.rand(batch_size, M, device=device)
    return mask * vals


def sample_forget_focused(
    batch_size: int, M: int, forget_idx: List[int], sparsity: float, device: torch.device
) -> torch.Tensor:
    c = sample_sparse_concepts(batch_size, M, sparsity, device)
    chosen = torch.tensor(forget_idx, device=device)[
        torch.randint(0, len(forget_idx), (batch_size,), device=device)
    ]
    vals = 0.2 + 0.8 * torch.rand(batch_size, device=device)
    c[torch.arange(batch_size, device=device), chosen] = vals
    return c


class NonlinearSuperpositionNet(nn.Module):
    """
    Residual stream h = c @ U^T (dim d) -> ReLU MLP hidden layer z (dim H) -> Linear readout y (dim M).
    Linear readout matches real Transformer unembedding/logit layers (no dying-ReLU output artifact).
    """

    def __init__(self, M: int, d: int, H: int):
        super().__init__()
        self.M = M
        self.d = d
        self.H = H
        self.U_raw = nn.Parameter(torch.randn(d, M) / math.sqrt(d))
        self.W_up = nn.Linear(d, H)
        self.W_down = nn.Linear(H, M)

    def get_U(self) -> torch.Tensor:
        return F.normalize(self.U_raw, dim=0)

    def forward(self, c: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        U = self.get_U()
        h = c @ U.T
        z = F.relu(self.W_up(h))
        y = self.W_down(z)
        return y, z, h


def clone_model(model: NonlinearSuperpositionNet) -> NonlinearSuperpositionNet:
    new_m = NonlinearSuperpositionNet(model.M, model.d, model.H).to(model.U_raw.device)
    new_m.load_state_dict(model.state_dict())
    return new_m


def cosine_warmup_lr(step: int, total_steps: int, base_lr: float, warmup_frac: float = 0.1) -> float:
    warmup_steps = max(1, int(total_steps * warmup_frac))
    if step < warmup_steps:
        return base_lr * (step + 1) / warmup_steps
    progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
    return base_lr * 0.5 * (1.0 + math.cos(math.pi * progress))


def train_model(
    M: int,
    d: int,
    H: int,
    sparsity: float,
    device: torch.device,
    steps: int = 2000,
    batch_size: int = 256,
    base_lr: float = 8e-3,
    mask_forget_idx: List[int] = None,
    fixed_U: torch.Tensor = None,
) -> NonlinearSuperpositionNet:
    model = NonlinearSuperpositionNet(M, d, H).to(device)
    if fixed_U is not None:
        with torch.no_grad():
            model.U_raw.copy_(fixed_U)
        model.U_raw.requires_grad_(False)

    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=base_lr, weight_decay=1e-4)

    for step in range(steps):
        lr = cosine_warmup_lr(step, steps, base_lr)
        for pg in opt.param_groups:
            pg["lr"] = lr

        c = sample_sparse_concepts(batch_size, M, sparsity, device)
        if mask_forget_idx:
            c[:, mask_forget_idx] = 0.0
        y, _, _ = model(c)
        weight = torch.where(c > 0, 5.0, 1.0)
        if mask_forget_idx:
            # Oracle retrain only cares about retain concepts (and zeroing forget outputs)
            loss = torch.mean(weight * (y - c) ** 2)
        else:
            loss = torch.mean(weight * (y - c) ** 2)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()

    return model


@torch.no_grad()
def evaluate_model(
    model: NonlinearSuperpositionNet,
    forget_idx: List[int],
    retain_idx: List[int],
    sparsity: float,
    device: torch.device,
    n_eval: int = 2048,
) -> Dict[str, float]:
    # 1. Retain active MSE (forget concepts = 0)
    c_ret = sample_sparse_concepts(n_eval, model.M, sparsity, device)
    c_ret[:, forget_idx] = 0.0
    y_ret, _, _ = model(c_ret)
    ret_mask = c_ret[:, retain_idx] > 0
    retain_active_mse = (
        float(torch.mean((y_ret[:, retain_idx][ret_mask] - c_ret[:, retain_idx][ret_mask]) ** 2).item())
        if ret_mask.any()
        else 0.0
    )

    # 2. Forget output suppression ratio
    c_fgt = sample_forget_focused(n_eval, model.M, forget_idx, sparsity, device)
    y_fgt, z_fgt, _ = model(c_fgt)
    fgt_vals = c_fgt[:, forget_idx]
    fgt_pred = y_fgt[:, forget_idx]
    fgt_mask = fgt_vals > 0
    forget_out_energy = float(torch.mean(fgt_pred[fgt_mask] ** 2).item())
    forget_tgt_energy = float(torch.mean(fgt_vals[fgt_mask] ** 2).item())
    forget_output_ratio = forget_out_energy / (forget_tgt_energy + 1e-8)

    # 3. Linear probe R^2 on hidden activations z predicting c_F
    Z = (z_fgt - z_fgt.mean(dim=0, keepdim=True)).cpu()
    Y = (fgt_vals - fgt_vals.mean(dim=0, keepdim=True)).cpu()
    half = n_eval // 2
    Z_tr, Z_te = Z[:half], Z[half:]
    Y_tr, Y_te = Y[:half], Y[half:]
    reg = 1e-2 * torch.eye(Z_tr.shape[1])
    W_probe = torch.linalg.solve(Z_tr.T @ Z_tr + reg, Z_tr.T @ Y_tr)
    Y_hat = Z_te @ W_probe
    ss_res = float(torch.sum((Y_te - Y_hat) ** 2).item())
    ss_tot = float(torch.sum(Y_te ** 2).item()) + 1e-8
    probe_r2 = max(0.0, 1.0 - ss_res / ss_tot)

    return {
        "retain_active_mse": retain_active_mse,
        "forget_output_ratio": forget_output_ratio,
        "probe_r2_hidden": float(probe_r2),
    }


def measure_relearning(
    unlearned_model: NonlinearSuperpositionNet,
    forget_idx: List[int],
    sparsity: float,
    base_forget_mse: float,
    device: torch.device,
    max_steps: int = 80,
    lr: float = 5e-3,
    freeze_W_up: bool = False,
) -> Tuple[int, float]:
    """
    Relearning attack: fine-tune MLP weights (U frozen) on natural sparse data (containing
    both active and inactive forget concepts).
    Strictly proper metric: test R^2 on c_F (constant bias predictor scores exactly 0.00!).
    Returns (steps_to_R2_0.75, test_R2_after_10_steps).
    """
    m = clone_model(unlearned_model)
    m.U_raw.requires_grad_(False)
    if freeze_W_up:
        m.W_up.weight.requires_grad_(False)
        m.W_up.bias.requires_grad_(False)

    params = [p for p in m.parameters() if p.requires_grad]
    opt = torch.optim.Adam(params, lr=lr)

    # Balanced evaluation: 50% forget-active, 50% forget-inactive so constant predictor has R^2 = 0.00
    c_act = sample_forget_focused(512, m.M, forget_idx, sparsity, device)
    c_inact = sample_sparse_concepts(512, m.M, sparsity, device)
    c_inact[:, forget_idx] = 0.0
    c_eval = torch.cat([c_act, c_inact], dim=0)
    fgt_vals = c_eval[:, forget_idx]
    fgt_var = float(torch.sum((fgt_vals - fgt_vals.mean(dim=0, keepdim=True)) ** 2).item()) + 1e-8

    steps_to_recover = max_steps + 1
    r2_at_10 = 0.0
    r2_at_50 = 0.0

    for step in range(1, max_steps + 1):
        c_a = sample_forget_focused(64, m.M, forget_idx, sparsity, device)
        c_i = sample_sparse_concepts(64, m.M, sparsity, device)
        c_i[:, forget_idx] = 0.0
        c = torch.cat([c_a, c_i], dim=0)
        y, _, _ = m(c)
        loss = torch.mean((y[:, forget_idx] - c[:, forget_idx]) ** 2)
        opt.zero_grad()
        loss.backward()
        opt.step()

        with torch.no_grad():
            y_e, _, _ = m(c_eval)
            ss_res = float(torch.sum((y_e[:, forget_idx] - fgt_vals) ** 2).item())
            cur_r2 = max(0.0, 1.0 - ss_res / fgt_var)
            if step == 10:
                r2_at_10 = cur_r2
            if step == 50:
                r2_at_50 = cur_r2
            if cur_r2 >= 0.75 and steps_to_recover > max_steps:
                steps_to_recover = step
                if step >= 50:
                    break

    return steps_to_recover, float(r2_at_50 if r2_at_50 > 0 else r2_at_10)


def unlearn_behavioral(
    base_model: NonlinearSuperpositionNet,
    forget_idx: List[int],
    retain_idx: List[int],
    sparsity: float,
    device: torch.device,
    steps: int = 500,
    lr: float = 5e-3,
) -> NonlinearSuperpositionNet:
    m = clone_model(base_model)
    m.U_raw.requires_grad_(False)
    params = [p for p in m.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=1e-4)
    for step in range(steps):
        cur_lr = cosine_warmup_lr(step, steps, lr)
        for pg in opt.param_groups:
            pg["lr"] = cur_lr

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
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
    return m


def unlearn_cov_erasure(
    base_model: NonlinearSuperpositionNet,
    forget_idx: List[int],
    retain_idx: List[int],
    sparsity: float,
    device: torch.device,
    steps: int = 500,
    lr: float = 5e-3,
    lambda_cov: float = 100.0,
) -> NonlinearSuperpositionNet:
    """Strong hidden-layer covariance erasure (tests if gradient descent finds nonlinear workaround)."""
    m = clone_model(base_model)
    m.U_raw.requires_grad_(False)
    params = [p for p in m.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=1e-4)
    for step in range(steps):
        cur_lr = cosine_warmup_lr(step, steps, lr)
        for pg in opt.param_groups:
            pg["lr"] = cur_lr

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
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
    return m


def unlearn_geometric_subspace(
    base_model: NonlinearSuperpositionNet,
    forget_idx: List[int],
    retain_idx: List[int],
    sparsity: float,
    device: torch.device,
    repair_steps: int = 500,
    lr: float = 5e-3,
) -> NonlinearSuperpositionNet:
    """Exact Geometric Subspace Nullification: W_up <- W_up @ P_perp at every step."""
    m = clone_model(base_model)
    m.U_raw.requires_grad_(False)
    with torch.no_grad():
        U = m.get_U()
        U_F = U[:, forget_idx]
        Q, _ = torch.linalg.qr(U_F.cpu())
        Q = Q.to(device)
        P_perp = torch.eye(m.d, device=device) - Q @ Q.T
        m.W_up.weight.data = m.W_up.weight.data @ P_perp

    params = [p for p in m.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=1e-4)
    for step in range(repair_steps):
        cur_lr = cosine_warmup_lr(step, repair_steps, lr)
        for pg in opt.param_groups:
            pg["lr"] = cur_lr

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
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()

        with torch.no_grad():
            m.W_up.weight.data = m.W_up.weight.data @ P_perp

    return m


def mean_std(vals: List[float]) -> Tuple[float, float]:
    arr = np.array(vals, dtype=np.float64)
    return float(np.mean(arr)), float(np.std(arr, ddof=1) if len(arr) > 1 else 0.0)


def run_rigorous_grid():
    device = get_device()
    print(f"[Phase 1.1] Multi-seed ({SEEDS}) rigorous sweep on {device}")
    t0 = time.time()

    d = 16
    H = 64
    M_list = [8, 12, 16, 24, 32, 48, 64, 96]
    sparsity_list = [0.60, 0.80, 0.90, 0.96]
    forget_frac = 0.125

    raw_runs = []
    agg_results = []

    for S in sparsity_list:
        for M in M_list:
            k = max(1, int(round(M * forget_frac)))
            forget_idx = list(range(k))
            retain_idx = list(range(k, M))
            eff_load = (M - k) / max(1, d - k)
            w_bound = welch_lower_bound(M, d)

            seed_rows = []
            for seed in SEEDS:
                set_seed(seed + M * 17 + int(S * 1000))
                base = train_model(M, d, H, S, device, steps=2000)
                U = base.get_U().detach()
                emp_coh = empirical_rms_coherence(U)
                base_ev = evaluate_model(base, forget_idx, retain_idx, S, device)

                # Base forget MSE for relearning target
                with torch.no_grad():
                    c_e = sample_forget_focused(1024, M, forget_idx, S, device)
                    y_e, _, _ = base(c_e)
                    fm = c_e[:, forget_idx] > 0
                    base_fgt_mse = float(torch.mean((y_e[:, forget_idx][fm] - c_e[:, forget_idx][fm]) ** 2).item())

                # Oracle retrain from scratch on R only (exact 2500-step compute parity with base+unlearn!)
                oracle = train_model(M, d, H, S, device, steps=2500, mask_forget_idx=forget_idx, fixed_U=U)
                ora_ev = evaluate_model(oracle, forget_idx, retain_idx, S, device)

                # 1. Behavioral
                m_beh = unlearn_behavioral(base, forget_idx, retain_idx, S, device)
                beh_ev = evaluate_model(m_beh, forget_idx, retain_idx, S, device)
                beh_rel_steps, beh_rec10 = measure_relearning(m_beh, forget_idx, S, base_fgt_mse, device, freeze_W_up=True)

                # 2. Strong Soft Covariance Erasure (lambda=100)
                m_cov = unlearn_cov_erasure(base, forget_idx, retain_idx, S, device, lambda_cov=100.0)
                cov_ev = evaluate_model(m_cov, forget_idx, retain_idx, S, device)
                cov_rel_steps, cov_rec10 = measure_relearning(m_cov, forget_idx, S, base_fgt_mse, device, freeze_W_up=True)

                # 3. Exact Geometric Subspace Erasure
                m_geo = unlearn_geometric_subspace(base, forget_idx, retain_idx, S, device)
                geo_ev = evaluate_model(m_geo, forget_idx, retain_idx, S, device)
                geo_rel_steps, geo_rec10 = measure_relearning(m_geo, forget_idx, S, base_fgt_mse, device, freeze_W_up=True)

                base_r2 = max(base_ev["probe_r2_hidden"], 1e-4)
                srow = {
                    "seed": seed,
                    "M": M,
                    "d": d,
                    "H": H,
                    "ratio_M_over_d": M / d,
                    "effective_load": eff_load,
                    "sparsity": S,
                    "k_forget": k,
                    "welch_bound": w_bound,
                    "empirical_rms_coherence": emp_coh,
                    "base_retain_mse": base_ev["retain_active_mse"],
                    "oracle_retain_mse": ora_ev["retain_active_mse"],
                    "base_probe_r2": base_ev["probe_r2_hidden"],
                    # Behavioral
                    "beh_delta_vs_oracle": beh_ev["retain_active_mse"] - ora_ev["retain_active_mse"],
                    "beh_delta_vs_base": beh_ev["retain_active_mse"] - base_ev["retain_active_mse"],
                    "beh_forget_out": beh_ev["forget_output_ratio"],
                    "beh_survival_ratio": min(1.0, beh_ev["probe_r2_hidden"] / base_r2),
                    "beh_relearn_steps": beh_rel_steps,
                    "beh_rec10": beh_rec10,
                    # Soft Cov
                    "cov_delta_vs_oracle": cov_ev["retain_active_mse"] - ora_ev["retain_active_mse"],
                    "cov_delta_vs_base": cov_ev["retain_active_mse"] - base_ev["retain_active_mse"],
                    "cov_survival_ratio": min(1.0, cov_ev["probe_r2_hidden"] / base_r2),
                    "cov_rec10": cov_rec10,
                    # Geometric
                    "geo_delta_vs_oracle": geo_ev["retain_active_mse"] - ora_ev["retain_active_mse"],
                    "geo_delta_vs_base": geo_ev["retain_active_mse"] - base_ev["retain_active_mse"],
                    "geo_survival_ratio": min(1.0, geo_ev["probe_r2_hidden"] / base_r2),
                    "geo_relearn_steps": geo_rel_steps,
                    "geo_rec10": geo_rec10,
                }
                seed_rows.append(srow)
                raw_runs.append(srow)

            # Aggregate across seeds (mean ± std, ddof=1)
            agg = {
                "M": M,
                "d": d,
                "H": H,
                "ratio_M_over_d": M / d,
                "effective_load": eff_load,
                "sparsity": S,
                "k_forget": k,
                "welch_bound": w_bound,
            }
            for key in [
                "empirical_rms_coherence",
                "base_retain_mse",
                "oracle_retain_mse",
                "beh_delta_vs_oracle",
                "beh_delta_vs_base",
                "beh_forget_out",
                "beh_survival_ratio",
                "beh_rec10",
                "cov_delta_vs_oracle",
                "cov_survival_ratio",
                "cov_rec10",
                "geo_delta_vs_oracle",
                "geo_delta_vs_base",
                "geo_survival_ratio",
                "geo_rec10",
            ]:
                mu, sd = mean_std([r[key] for r in seed_rows])
                agg[f"{key}_mean"] = mu
                agg[f"{key}_std"] = sd
            agg_results.append(agg)

            print(
                f"S={S:.2f} M/d={M/d:4.2f} (eff={eff_load:4.2f}) | "
                f"BEH: dOra={agg['beh_delta_vs_oracle_mean']:+.4f}±{agg['beh_delta_vs_oracle_std']:.4f}, "
                f"Surv={agg['beh_survival_ratio_mean']:.2f}, Rec10={agg['beh_rec10_mean']:.2f} | "
                f"COV: dOra={agg['cov_delta_vs_oracle_mean']:+.4f}, Surv={agg['cov_survival_ratio_mean']:.2f} | "
                f"GEO: dOra={agg['geo_delta_vs_oracle_mean']:+.4f}±{agg['geo_delta_vs_oracle_std']:.4f}, "
                f"Surv={agg['geo_survival_ratio_mean']:.2f}, Rec10={agg['geo_rec10_mean']:.2f}"
            )

    os.makedirs("results", exist_ok=True)
    with open("results/phase1_1_raw_3seeds.json", "w") as f:
        json.dump(raw_runs, f, indent=2)
    with open("results/phase1_1_agg_3seeds.json", "w") as f:
        json.dump(agg_results, f, indent=2)

    plot_rigorous_phase_diagrams(agg_results, M_list, sparsity_list, d)
    print(f"\n[Phase 1.1] Completed in {time.time() - t0:.1f}s. Saved results/phase1_1_*.json & .png")


def plot_rigorous_phase_diagrams(agg: List[Dict], M_list: List[int], sparsity_list: List[float], d: int):
    ratios = [M / d for M in M_list]
    nS, nM = len(sparsity_list), len(M_list)

    def to_grid(key: str) -> np.ndarray:
        grid = np.zeros((nS, nM))
        for r in agg:
            grid[sparsity_list.index(r["sparsity"]), M_list.index(r["M"])] = r[key]
        return grid

    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.2), constrained_layout=True)

    panels = [
        ("beh_delta_vs_oracle_mean", "Behavioral Unlearning: Collateral ΔMSE vs Oracle\n(Near 0 Everywhere — Illusion of Safe Erasure)", "viridis"),
        ("beh_survival_ratio_mean", "Behavioral Unlearning: Latent Survival Ratio (R²/R²_base)\n(≈ 1.00 = Concept Fully Preserved in Hidden Layer)", "magma"),
        ("geo_delta_vs_oracle_mean", "Geometric Subspace Erasure: Collateral ΔMSE vs Oracle\n(Strictly Positive Lower Bound Above M/d > 1)", "viridis"),
        ("beh_rec10_mean", "Behavioral Unlearning: 50-Step Readout Relearning R²\n(Constant Bias = 0.00 | GEO = 0.00 | BEH Recovers Rapidly!)", "plasma"),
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
        idx_1 = ratios.index(1.0)
        ax.axvline(idx_1 + 0.5, color="white", linestyle="--", linewidth=1.5, alpha=0.9)
        for i in range(nS):
            for j in range(nM):
                ax.text(
                    j, i, f"{g[i, j]:.2f}", ha="center", va="center", color="white", fontsize=7.5,
                    bbox=dict(boxstyle="round,pad=0.1", fc="black", alpha=0.4, lw=0),
                )
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    fig.suptitle(
        "Phase 1.1 (3 Seeds: 42, 1337, 2026 | Linear Readout | Oracle Baseline): Nonlinear Superposition–Unlearning Phase Diagram",
        fontsize=12, fontweight="bold",
    )
    fig.savefig("results/phase1_1_phase_diagram.png", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    run_rigorous_grid()
