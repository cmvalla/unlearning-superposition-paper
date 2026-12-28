"""
Diagnostic & Falsification Script for Theorem 2B Residuals.

Investigates WHY high-sparsity points (S=0.90, 0.96 at M/d >= 3) sit systematically ABOVE
the Theorem 2B curve, while low-sparsity points (S=0.60) sit slightly BELOW.

Two direct empirical tests:
  Test 1 (Residual Decomposition): Print exact residuals (emp - pred) by (S, M/d) and
          test whether adding a sparsity-independent geometric collision term c0*(rho - 1)
          (which survives even at K=1, zero co-activation!) eliminates the systematic bias.
  Test 2 (Direct Falsification at K=1, Exact Single Active Feature, Zero Co-Activation):
          Theorem 2B predicts MSE -> 0 as p = (1-S) -> 0.
          If GEO MSE at K=1 (M=96, d=16, k=12 -> d_eff=4) is strictly > 0, then Theorem 2B
          is PROVABLY INCOMPLETE (missing the angular-collision / finite-width term)!
          We also sweep hidden width H in {32, 64, 256, 512} to separate finite-H bottleneck
          from pure d_eff=4 geometric collision.
"""

import json
import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.optimize import minimize

from verify_theorem_bounds import (
    M2,
    bayes_active_mse_ceiling,
    welch_sinr_mse,
    welch_sinr_delta_mse,
)


def residual_audit():
    with open("results/phase1_1_agg_3seeds.json") as f:
        data = json.load(f)

    gamma_old = 1.912
    print("=== TEST 1: SYSTEMATIC RESIDUAL AUDIT OF THEOREM 2B (gamma=1.912) ===")
    print(f"{'S':>4} {'M/d':>4} {'d_eff':>5} | {'emp_dMSE':>8} {'pred_2B':>8} {'resid':>8} | {'emp_GEO':>8} {'pred_GEO':>8}")
    print("-" * 74)
    for r in data:
        M, d, k, S = r["M"], r["d"], r["k_forget"], r["sparsity"]
        emp_d = r["geo_delta_vs_oracle_mean"]
        pred_d = welch_sinr_delta_mse(M, d, k, S, gamma=gamma_old)
        emp_g = r["oracle_retain_mse_mean"] + emp_d
        pred_g = welch_sinr_mse(M - k, d - k, S, gamma=gamma_old)
        if M > d:
            print(f"{S:4.2f} {M/d:4.2f} {d-k:5d} | {emp_d:8.4f} {pred_d:8.4f} {emp_d-pred_d:+8.4f} | {emp_g:8.4f} {pred_g:8.4f}")

    # Test 2-term physics model:
    # sigma_eff^2 = gamma_coact * (1 - S) * (rho - 1)  +  gamma_coll * max(0, rho - 1)^2 / H
    # vs pure 1-term model!
    emp_ora = np.array([r["oracle_retain_mse_mean"] for r in data])
    emp_geo = np.array([r["oracle_retain_mse_mean"] + r["geo_delta_vs_oracle_mean"] for r in data])
    emp_del = np.array([r["geo_delta_vs_oracle_mean"] for r in data])

    def pred_two_term(M_R, D, S, g_coact, g_coll):
        if M_R <= D:
            return 0.0
        rho_ex = (M_R / D) - 1.0
        p = 1.0 - S
        # Term 1: co-activation cross-talk (vanishes as S -> 1)
        # Term 2: zero-coactivation angular/finite-width collision (persists as S -> 1!)
        noise = g_coact * p * rho_ex + g_coll * rho_ex
        return bayes_active_mse_ceiling(S) * noise / (1.0 + noise)

    def obj(params):
        gc, gk = params
        p_o = np.array([pred_two_term(r["M"] - r["k_forget"], r["d"], r["sparsity"], gc, gk) for r in data])
        p_g = np.array([pred_two_term(r["M"] - r["k_forget"], r["d"] - r["k_forget"], r["sparsity"], gc, gk) for r in data])
        return float(np.mean((emp_ora - p_o) ** 2) + np.mean((emp_geo - p_g) ** 2))

    res = minimize(obj, [1.5, 0.05], bounds=[(0.0, 20.0), (0.0, 5.0)])
    gc, gk = res.x
    p_o = np.array([pred_two_term(r["M"] - r["k_forget"], r["d"], r["sparsity"], gc, gk) for r in data])
    p_g = np.array([pred_two_term(r["M"] - r["k_forget"], r["d"] - r["k_forget"], r["sparsity"], gc, gk) for r in data])
    p_d = p_g - p_o

    def r2(y, yp):
        return 1.0 - float(np.sum((y - yp) ** 2) / np.sum((y - np.mean(y)) ** 2))

    print(f"\n=== 2-TERM MODEL CHECK (g_coact={gc:.4f}, g_coll={gk:.4f}) ===")
    print(f"  Oracle MSE R^2:       {r2(emp_ora, p_o):.4f} (MAE={np.mean(np.abs(emp_ora - p_o)):.4f})")
    print(f"  GEO Total MSE R^2:    {r2(emp_geo, p_g):.4f} (MAE={np.mean(np.abs(emp_geo - p_g)):.4f})")
    print(f"  GEO Delta-MSE R^2:    {r2(emp_del, p_d):.4f} (MAE={np.mean(np.abs(emp_del - p_d)):.4f})")
    print(f"  S=0.96, M/d=6.0: emp_dMSE={emp_del[-1]:.4f} vs 2-term pred={p_d[-1]:.4f} (old 1-term=0.1080)")


def test_k1_zero_coactivation():
    """
    Direct Falsification Experiment:
    Exact K=1 (1-sparse, ZERO co-activation: S_eff -> 1) at M=96, d=16, k=12 (d_eff=4).
    Theorem 2B (1-term) predicts GEO MSE = 0.0000 when there is ZERO co-activation!
    We test H in {32, 64, 256, 512} to see if GEO MSE > 0 persists and how it scales with H.
    """
    print("\n=== TEST 2: DIRECT FALSIFICATION AT K=1 (EXACT ZERO CO-ACTIVATION, M=96, d=16, k=12, d_eff=4) ===")
    torch.set_num_threads(8)
    torch.manual_seed(42)
    M, d, k = 96, 16, 12
    forget_idx = list(range(k))
    retain_idx = list(range(k, M))

    # Create near-tight-frame U on unit sphere
    U = F.normalize(torch.randn(d, M), dim=0)
    Q, _ = torch.linalg.qr(U[:, forget_idx])
    P_perp = torch.eye(d) - Q @ Q.T

    # Measure empirical max/RMS coherence BEFORE and AFTER P_perp projection
    U_R = U[:, retain_idx]
    U_R_proj = P_perp @ U_R
    norms_after = torch.norm(U_R_proj, dim=0)
    U_R_proj_n = F.normalize(U_R_proj, dim=0)
    G_after = U_R_proj_n.T @ U_R_proj_n
    mask = ~torch.eye(M - k, dtype=torch.bool)
    max_cos = float(G_after[mask].abs().max().item())
    rms_cos = float(torch.sqrt(torch.mean(G_after[mask] ** 2)).item())
    print(f"  Projected retain frame P_perp U_R (84 vectors in R^4):")
    print(f"    Mean retained norm^2: {float(torch.mean(norms_after**2)):.3f} (Thm 1 tight-frame pred: {1 - (k/d)*(M-d)/(M-k):.3f})")
    print(f"    RMS coherence: {rms_cos:.3f} (Welch bound: {math.sqrt((84-4)/(4*83)):.3f}) | MAX |cos|: {max_cos:.4f}!!")

    for H in [32, 64, 256, 512]:
        torch.manual_seed(42)
        W_up = nn.Linear(d, H)
        W_down = nn.Linear(H, M - k)
        with torch.no_grad():
            W_up.weight.data = W_up.weight.data @ P_perp

        opt = torch.optim.AdamW(list(W_up.parameters()) + list(W_down.parameters()), lr=1e-2)
        for step in range(1500):
            # Exact K=1: ONLY ONE retain feature active per sample (ZERO co-activation!)
            idx = torch.randint(0, M - k, (256,))
            vals = 0.2 + 0.8 * torch.rand(256)
            c_R = torch.zeros(256, M - k)
            c_R[torch.arange(256), idx] = vals
            h = c_R @ U_R.T  # only retain features active
            z = F.relu(W_up(h))
            y = W_down(z)
            w = torch.where(c_R > 0, 5.0, 1.0)
            loss = torch.mean(w * (y - c_R) ** 2)
            opt.zero_grad()
            loss.backward()
            opt.step()
            with torch.no_grad():
                W_up.weight.data = W_up.weight.data @ P_perp

        with torch.no_grad():
            idx = torch.randint(0, M - k, (2048,))
            vals = 0.2 + 0.8 * torch.rand(2048)
            c_R = torch.zeros(2048, M - k)
            c_R[torch.arange(2048), idx] = vals
            h = c_R @ U_R.T
            y = W_down(F.relu(W_up(h)))
            act_mse = float(torch.mean((y[c_R > 0] - c_R[c_R > 0]) ** 2).item())
            top1_acc = float((y.argmax(dim=1) == idx).float().mean().item())
        print(f"    H={H:3d} (K=1 zero co-activation) -> Active MSE = {act_mse:.4f} (Thm 2B 1-term pred: 0.0000!) | Top-1 ID acc = {top1_acc*100:.1f}%")


if __name__ == "__main__":
    residual_audit()
    test_k1_zero_coactivation()
