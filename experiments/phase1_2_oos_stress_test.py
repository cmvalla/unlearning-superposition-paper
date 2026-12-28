"""
Phase 1.2: Strictly Out-of-Sample (OOS) Stress Test & Nonlinear ReLU-Threshold Law Verification.

Following Fabio Gagliardi's zero-circularity standard (METHODOLOGY.md Section 7):
  - Parameters (gamma, alpha) are fitted STRICTLY on Phase 1.1 data (d=16, H=64, k/M=0.125).
  - ZERO re-fitting is allowed on the 27 brand-new OOS configurations (81 runs across 3 seeds):
      * OOS Suite A (Wide Hidden Layer, H=256, d=16): isolates finite-H angular collision vs ReLU threshold.
      * OOS Suite B (Scale & Forget-Fraction Shift, d=32, H=256, k/d in {0.25, 0.50}):
        completely unseen ambient dimension d, unseen M up to 128, and unseen k/d ratios!

Compares ZERO-REFIT OOS accuracy of:
  1. Old Model 1 (Linear Wiener, alpha = 1, 1 param fitted on Phase 1.1)
  2. New Model 2 (Nonlinear ReLU-Threshold Hill Law, alpha > 1, 2 params fitted on Phase 1.1)
"""

import json
import math
import os
import time
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
import torch
from scipy.optimize import minimize, minimize_scalar
from scipy.stats import pearsonr

from phase1_1_rigorous import (
    SEEDS,
    evaluate_model,
    mean_std,
    set_seed,
    train_model,
    unlearn_geometric_subspace,
)
from verify_theorem_bounds import (
    bayes_active_mse_ceiling,
    support_overflow_lower_bound,
)


def hill_sinr_mse(M_R: int, D: int, S: float, gamma: float, alpha: float) -> float:
    """
    Nonlinear ReLU-Threshold Hill Law:
        x = (1 - S) * max(0, M_R / D - 1)
        MSE_hat = MSE_max(S) * (gamma * x)^alpha / (1 + (gamma * x)^alpha)
    Reduces to Linear Wiener (Theorem 2B v1) when alpha = 1.0.
    For alpha > 1.0, captures ReLU under-threshold interference filtering!
    """
    if M_R <= D:
        return 0.0
    x = (1.0 - S) * max(0.0, (M_R / D) - 1.0)
    z = (gamma * x) ** alpha
    return float(bayes_active_mse_ceiling(S) * z / (1.0 + z))


def hill_sinr_delta(M: int, d: int, k: int, S: float, gamma: float, alpha: float) -> float:
    return hill_sinr_mse(M - k, d - k, S, gamma, alpha) - hill_sinr_mse(M - k, d, S, gamma, alpha)


def fit_models_on_phase1_1() -> Tuple[float, float, float]:
    """Fit ONLY on Phase 1.1 (d=16, H=64) data — NEVER touching OOS data."""
    with open("results/phase1_1_agg_3seeds.json") as f:
        p1 = json.load(f)

    emp_ora = np.array([r["oracle_retain_mse_mean"] for r in p1])
    emp_geo = np.array([r["oracle_retain_mse_mean"] + r["geo_delta_vs_oracle_mean"] for r in p1])

    # Model 1: Linear Wiener (alpha = 1.0 fixed)
    def loss_m1(g):
        po = np.array([hill_sinr_mse(r["M"] - r["k_forget"], r["d"], r["sparsity"], g, 1.0) for r in p1])
        pg = np.array([hill_sinr_mse(r["M"] - r["k_forget"], r["d"] - r["k_forget"], r["sparsity"], g, 1.0) for r in p1])
        return float(np.mean((emp_ora - po) ** 2) + np.mean((emp_geo - pg) ** 2))

    g_lin = float(minimize_scalar(loss_m1, bounds=(0.1, 20.0), method="bounded").x)

    # Model 2: Nonlinear ReLU-Threshold Hill Law (gamma, alpha)
    def loss_m2(params):
        g, a = params
        po = np.array([hill_sinr_mse(r["M"] - r["k_forget"], r["d"], r["sparsity"], g, a) for r in p1])
        pg = np.array([hill_sinr_mse(r["M"] - r["k_forget"], r["d"] - r["k_forget"], r["sparsity"], g, a) for r in p1])
        return float(np.mean((emp_ora - po) ** 2) + np.mean((emp_geo - pg) ** 2))

    res = minimize(loss_m2, [2.0, 1.5], bounds=[(0.1, 20.0), (0.5, 4.0)])
    g_hill, a_hill = float(res.x[0]), float(res.x[1])

    # Report in-sample fit on Phase 1.1
    def r2(y, yp):
        return 1.0 - float(np.sum((y - yp) ** 2) / np.sum((y - np.mean(y)) ** 2))

    emp_del = emp_geo - emp_ora
    p1_del_m1 = np.array([hill_sinr_delta(r["M"], r["d"], r["k_forget"], r["sparsity"], g_lin, 1.0) for r in p1])
    p1_del_m2 = np.array([hill_sinr_delta(r["M"], r["d"], r["k_forget"], r["sparsity"], g_hill, a_hill) for r in p1])
    print(f"[In-Sample Fit on Phase 1.1 (d=16, H=64, 32 pts)]")
    print(f"  Model 1 (Linear Wiener, alpha=1.0, gamma={g_lin:.3f}):     Delta-MSE R^2 = {r2(emp_del, p1_del_m1):.4f} | MAE = {np.mean(np.abs(emp_del - p1_del_m1)):.4f}")
    print(f"  Model 2 (ReLU-Hill, gamma={g_hill:.3f}, alpha={a_hill:.3f}): Delta-MSE R^2 = {r2(emp_del, p1_del_m2):.4f} | MAE = {np.mean(np.abs(emp_del - p1_del_m2)):.4f}")
    return g_lin, g_hill, a_hill


def run_oos_suite():
    torch.set_num_threads(8)
    device = torch.device("cpu")
    t0 = time.time()

    g_lin, g_hill, a_hill = fit_models_on_phase1_1()

    # Define 27 strictly out-of-sample configurations
    configs = []
    # Suite A: Wide hidden layer H=256 (d=16, k/M=0.125) — removes H < M_R bottleneck
    for S in [0.80, 0.90, 0.96]:
        for M in [24, 32, 48, 64, 96]:
            k = max(1, int(round(M * 0.125)))
            configs.append({"suite": "A_WideH256_d16", "d": 16, "H": 256, "M": M, "k": k, "S": S})

    # Suite B: Double ambient dim d=32, H=256, unseen k/d in {0.25, 0.50}
    for S in [0.90, 0.96]:
        for M in [32, 64, 96, 128]:
            for k in [8, 16]:
                if M == 32 and k == 16:
                    continue  # skip redundant M/d=1 duplicate
                configs.append({"suite": f"B_Scale_d32_k{k}", "d": 32, "H": 256, "M": M, "k": k, "S": S})

    print(f"\n[Phase 1.2] Running {len(configs)} OOS configs x {len(SEEDS)} seeds = {len(configs)*len(SEEDS)} runs on CPU (AMX)...")

    raw_runs = []
    agg_results = []

    for idx_c, cfg in enumerate(configs, 1):
        d, H, M, k, S = cfg["d"], cfg["H"], cfg["M"], cfg["k"], cfg["S"]
        forget_idx = list(range(k))
        retain_idx = list(range(k, M))

        seed_ora, seed_geo, seed_delta = [], [], []
        for seed in SEEDS:
            set_seed(seed + M * 31 + d * 13 + k * 7 + int(S * 1000))
            base = train_model(M, d, H, S, device, steps=1600, batch_size=256, base_lr=8e-3)
            U = base.get_U().detach()
            oracle = train_model(M, d, H, S, device, steps=2000, batch_size=256, base_lr=8e-3, mask_forget_idx=forget_idx, fixed_U=U)
            m_geo = unlearn_geometric_subspace(base, forget_idx, retain_idx, S, device, repair_steps=400, lr=5e-3)

            ora_ev = evaluate_model(oracle, forget_idx, retain_idx, S, device)
            geo_ev = evaluate_model(m_geo, forget_idx, retain_idx, S, device)
            o_mse = ora_ev["retain_active_mse"]
            g_mse = geo_ev["retain_active_mse"]
            d_mse = g_mse - o_mse

            seed_ora.append(o_mse)
            seed_geo.append(g_mse)
            seed_delta.append(d_mse)
            raw_runs.append({**cfg, "seed": seed, "oracle_mse": o_mse, "geo_mse": g_mse, "delta_mse": d_mse})

        o_m, o_s = mean_std(seed_ora)
        g_m, g_s = mean_std(seed_geo)
        d_m, d_s = mean_std(seed_delta)

        p_m1_geo = hill_sinr_mse(M - k, d - k, S, g_lin, 1.0)
        p_m1_del = hill_sinr_delta(M, d, k, S, g_lin, 1.0)
        p_m2_geo = hill_sinr_mse(M - k, d - k, S, g_hill, a_hill)
        p_m2_del = hill_sinr_delta(M, d, k, S, g_hill, a_hill)
        lb_2a = support_overflow_lower_bound(M - k, d - k, S)

        row = {
            **cfg,
            "ratio_M_over_d": M / d,
            "rho_eff": (M - k) / (d - k),
            "oracle_mse_mean": o_m, "oracle_mse_std": o_s,
            "geo_mse_mean": g_m, "geo_mse_std": g_s,
            "delta_mse_mean": d_m, "delta_mse_std": d_s,
            "pred_m1_geo": p_m1_geo, "pred_m1_delta": p_m1_del,
            "pred_m2_geo": p_m2_geo, "pred_m2_delta": p_m2_del,
            "lb_2a": lb_2a,
        }
        agg_results.append(row)
        print(
            f"[{idx_c:2d}/{len(configs)}] {cfg['suite']:15s} d={d:2d} H={H:3d} M={M:3d} k={k:2d} S={S:.2f} | "
            f"Emp dMSE={d_m:+.4f}±{d_s:.4f} | M1(lin)={p_m1_del:+.4f} | M2(Hill)={p_m2_del:+.4f} | "
            f"Emp GEO={g_m:.4f} (LB2A={lb_2a:.4f})"
        )

    # Compute strict ZERO-REFIT OOS metrics
    emp_g = np.array([r["geo_mse_mean"] for r in agg_results])
    emp_d = np.array([r["delta_mse_mean"] for r in agg_results])
    m1_g = np.array([r["pred_m1_geo"] for r in agg_results])
    m1_d = np.array([r["pred_m1_delta"] for r in agg_results])
    m2_g = np.array([r["pred_m2_geo"] for r in agg_results])
    m2_d = np.array([r["pred_m2_delta"] for r in agg_results])
    lb_v = sum(1 for r in agg_results if r["geo_mse_mean"] + 1e-6 < r["lb_2a"])

    def metrics(y, yp):
        r2 = 1.0 - float(np.sum((y - yp) ** 2) / np.sum((y - np.mean(y)) ** 2))
        corr, pval = pearsonr(y, yp)
        mae = float(np.mean(np.abs(y - yp)))
        return {"r2": r2, "pearson_r": float(corr), "p_value": float(pval), "mae": mae}

    m1_geo_oos = metrics(emp_g, m1_g)
    m1_del_oos = metrics(emp_d, m1_d)
    m2_geo_oos = metrics(emp_g, m2_g)
    m2_del_oos = metrics(emp_d, m2_d)

    print("\n================ STRICT ZERO-REFIT OUT-OF-SAMPLE SUMMARY (27 UNSEEN CONFIGS, 81 RUNS) ================")
    print(f"Theorem 2A (0-param LB) Violations: {lb_v}/{len(agg_results)}")
    print(f"Model 1 (Old Linear Wiener, alpha=1.0, gamma={g_lin:.3f}):")
    print(f"  OOS GEO Total MSE : R^2 = {m1_geo_oos['r2']:+.4f} | r = {m1_geo_oos['pearson_r']:.4f} | MAE = {m1_geo_oos['mae']:.4f}")
    print(f"  OOS Delta-MSE     : R^2 = {m1_del_oos['r2']:+.4f} | r = {m1_del_oos['pearson_r']:.4f} | MAE = {m1_del_oos['mae']:.4f}")
    print(f"Model 2 (Nonlinear ReLU-Hill, gamma={g_hill:.3f}, alpha={a_hill:.3f}):")
    print(f"  OOS GEO Total MSE : R^2 = {m2_geo_oos['r2']:+.4f} | r = {m2_geo_oos['pearson_r']:.4f} | MAE = {m2_geo_oos['mae']:.4f}")
    print(f"  OOS Delta-MSE     : R^2 = {m2_del_oos['r2']:+.4f} | r = {m2_del_oos['pearson_r']:.4f} | MAE = {m2_del_oos['mae']:.4f}")

    os.makedirs("results", exist_ok=True)
    with open("results/phase1_2_oos_raw.json", "w") as f:
        json.dump(raw_runs, f, indent=2)
    with open("results/phase1_2_oos_agg.json", "w") as f:
        json.dump({
            "fitted_on_phase1_1_only": {"g_lin": g_lin, "g_hill": g_hill, "a_hill": a_hill},
            "oos_lb_2a_violations": lb_v,
            "oos_metrics": {
                "m1_linear_geo": m1_geo_oos, "m1_linear_delta": m1_del_oos,
                "m2_hill_geo": m2_geo_oos, "m2_hill_delta": m2_del_oos,
            },
            "configs": agg_results,
        }, f, indent=2)

    plot_oos_comparison(agg_results, g_lin, g_hill, a_hill, m1_del_oos, m2_del_oos)
    print(f"\n[Phase 1.2] Completed in {time.time() - t0:.1f}s. Saved results/phase1_2_oos_*.json & .png")


def plot_oos_comparison(agg: List[Dict], g_lin: float, g_hill: float, a_hill: float, m1_m: Dict, m2_m: Dict):
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.9), constrained_layout=True)

    # Panel A: Suite A (d=16, H=256 vs Phase 1.1 H=64 at S=0.96) — isolates finite-H effect!
    with open("results/phase1_1_agg_3seeds.json") as f:
        p1 = json.load(f)
    ax = axes[0]
    p1_96 = sorted([r for r in p1 if r["sparsity"] == 0.96 and r["M"] >= 24], key=lambda x: x["M"])
    sA_96 = sorted([r for r in agg if r["suite"] == "A_WideH256_d16" and r["S"] == 0.96], key=lambda x: x["M"])
    xs = [r["ratio_M_over_d"] for r in sA_96]
    ax.errorbar(xs, [r["geo_delta_vs_oracle_mean"] for r in p1_96], yerr=[r["geo_delta_vs_oracle_std"] for r in p1_96],
                fmt="s--", color="#d62728", alpha=0.6, capsize=3, label="Phase 1.1 (H=64, S=0.96)")
    ax.errorbar(xs, [r["delta_mse_mean"] for r in sA_96], yerr=[r["delta_mse_std"] for r in sA_96],
                fmt="o-", color="#9467bd", linewidth=2.0, capsize=3, label="OOS Wide (H=256, S=0.96)")
    x_d = np.linspace(1.5, 6.0, 100)
    ax.plot(x_d, [hill_sinr_delta(r * 16, 16, max(1.0, r * 2), 0.96, g_lin, 1.0) for r in x_d],
            ":", color="gray", linewidth=1.8, label=f"M1 Linear (α=1)")
    ax.plot(x_d, [hill_sinr_delta(r * 16, 16, max(1.0, r * 2), 0.96, g_hill, a_hill) for r in x_d],
            "-.", color="black", linewidth=2.0, label=f"M2 ReLU-Hill (α={a_hill:.2f})")
    ax.set_xlabel("Superposition Ratio (M / d)")
    ax.set_ylabel("Collateral Retain ΔMSE (GEO − Oracle)")
    ax.set_title("Width Isolation (H=64 vs H=256 at d=16, S=0.96)\nSeparating Finite-H Collision & ReLU Threshold", fontsize=10)
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=8)

    # Panel B: OOS Parity — Model 1 (Old Linear Wiener)
    ax = axes[1]
    emp_d = np.array([r["delta_mse_mean"] for r in agg])
    m1_d = np.array([r["pred_m1_delta"] for r in agg])
    m2_d = np.array([r["pred_m2_delta"] for r in agg])
    is_A = np.array([r["suite"].startswith("A_") for r in agg])
    lim = max(float(np.max(emp_d)), float(np.max(m2_d)), float(np.max(m1_d))) * 1.08

    ax.scatter(m1_d[is_A], emp_d[is_A], color="#9467bd", s=45, label="Suite A (d=16, H=256)")
    ax.scatter(m1_d[~is_A], emp_d[~is_A], color="#17becf", marker="^", s=55, label="Suite B (d=32, k=8/16)")
    ax.plot([0, lim], [0, lim], "k--", linewidth=1.2)
    ax.set_xlim(-0.005, lim); ax.set_ylim(-0.005, lim)
    ax.set_xlabel("Zero-Refit Predicted ΔMSE (Model 1: Linear α=1)")
    ax.set_ylabel("Empirical OOS 3-Seed ΔMSE")
    ax.set_title(f"OOS Parity: Old Linear Wiener (α=1.0)\nR² = {m1_m['r2']:.3f} | r = {m1_m['pearson_r']:.3f} | MAE = {m1_m['mae']:.4f}", fontsize=10)
    ax.grid(True, alpha=0.25); ax.legend(fontsize=8)

    # Panel C: OOS Parity — Model 2 (Nonlinear ReLU-Hill)
    ax = axes[2]
    ax.scatter(m2_d[is_A], emp_d[is_A], color="#9467bd", s=45, label="Suite A (d=16, H=256)")
    ax.scatter(m2_d[~is_A], emp_d[~is_A], color="#17becf", marker="^", s=55, label="Suite B (d=32, k=8/16)")
    ax.plot([0, lim], [0, lim], "k--", linewidth=1.2)
    ax.set_xlim(-0.005, lim); ax.set_ylim(-0.005, lim)
    ax.set_xlabel(f"Zero-Refit Predicted ΔMSE (Model 2: ReLU-Hill α={a_hill:.2f})")
    ax.set_ylabel("Empirical OOS 3-Seed ΔMSE")
    ax.set_title(f"OOS Parity: Nonlinear ReLU-Hill (α={a_hill:.2f})\nR² = {m2_m['r2']:.3f} | r = {m2_m['pearson_r']:.3f} | MAE = {m2_m['mae']:.4f}", fontsize=10)
    ax.grid(True, alpha=0.25); ax.legend(fontsize=8)

    fig.suptitle("Phase 1.2 Strictly Out-of-Sample Validation (27 Unseen Configs, 81 Runs, Zero Refitting)", fontsize=12.5, fontweight="bold")
    fig.savefig("results/phase1_2_oos_validation.png", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    run_oos_suite()
