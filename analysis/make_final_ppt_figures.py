"""Generate final, pure-result (NO v5.0 baseline clutter) Nature Electronics / IEEE TED style PPT figures.

Outputs (300 DPI, pure white background, 0.8 pt thin frames, zero gridlines, zero cartoon boxes):
  1. `final_01_unified_iv_overview.png`:
       1x4 bipolar I-V overview (Bare 1M held-out, 0.9 V held-out, 1.1 V zero-shot, 1.3 V full)
       showing Measured vs Current Model (median + MC p15-p85).
  2. `final_02_time_domain_kinetics.png`:
       1x2 physical time-domain capabilities unlocked by B1500A timestamps (dt):
       (a) Sweep-rate dependence G_end(|dV/dt|) across 0.15-6 V/s;
       (b) Real-time potentiation G(t) under constant bias (dV = 0, dt > 0).
  3. `final_03_performance_summary.png` (+ standalone `final_03a_rmse.png` & `final_03b_mc_coverage.png`):
       Current model quantitative scorecard (RMSE across held-out/zero-shot benchmarks + MC p15-p85 coverage vs 70%).
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import sys

os.environ.setdefault("MPLCONFIGDIR", "/tmp/vulcan-v60-mpl")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
    "axes.unicode_minus": False,
    "axes.linewidth": 0.85,
    "xtick.major.width": 0.8,
    "ytick.major.width": 0.8,
    "xtick.minor.width": 0.55,
    "ytick.minor.width": 0.55,
    "xtick.direction": "in",
    "ytick.direction": "in",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

from analysis import validate_joint_gap_set as joint
from analysis.et_two_channel_model import StandaloneNMOS
from analysis.unified_compact_v44 import NMOS_GATE_OFFSET_V
from analysis.unified_compact_v50 import DT_B1500A_STEP_S, HierarchicalVariabilityConfig
from analysis.unified_compact_v60 import HierarchicalVariabilityV60, UnifiedCompactV60
from vulcan2d import validate_shared_device as shared
from vulcan2d.transistor import load_reverse_lookup

ITER15_DIR = (
    REPO_ROOT
    / "docs/model-exploration/iterations/2026-12-09-01-去补丁化统一第一性原理紧凑模型v6.0"
)
ITER15_JSON = ITER15_DIR / "iteration_2026_12_09_01_results.json"

C_MEAS = "#1f2937"
C_MEAS_SH = "#9ca3af"
C_MOD = "#2b5b84"
C_MOD_SH = "#4a7eb0"
C_ACC2 = "#5b84b1"
C_ACC3 = "#8faec9"


def read_i_at(v: np.ndarray, i: np.ndarray, target_v: float) -> float:
    ok = np.isfinite(v) & np.isfinite(i)
    v, i = v[ok], i[ok]
    ap = int(np.argmax(np.abs(v)))
    vx, ix = np.abs(v[: ap + 1]), np.abs(i[: ap + 1])
    uv, ui = np.unique(vx, return_index=True)
    return max(float(np.interp(target_v, uv, ix[ui])), 1.0e-14)


def style_iv_box(ax):
    for sp in ("top", "right", "bottom", "left"):
        ax.spines[sp].set_visible(True)
        ax.spines[sp].set_color("#222222")
        ax.spines[sp].set_linewidth(0.8)
    ax.tick_params(which="both", direction="in", top=True, right=True, labelsize=8.5, colors="#222222")
    ax.grid(False)


def style_bar_axes(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#222222")
    ax.spines["bottom"].set_color("#222222")
    ax.spines["left"].set_linewidth(0.85)
    ax.spines["bottom"].set_linewidth(0.85)
    ax.tick_params(direction="out", top=False, right=False, labelsize=8.5, colors="#222222")
    ax.grid(False)


def save_both(fig, out_dir: Path, name: str):
    p = out_dir / name
    fig.savefig(p, dpi=300)
    plt.close(fig)
    print(f"  saved {p}")


def main():
    out_dir = ITER15_DIR / "final_ppt_figures"
    out_dir.mkdir(parents=True, exist_ok=True)

    res60 = json.loads(ITER15_JSON.read_text(encoding="utf-8"))
    prior_beta = json.loads((REPO_ROOT / "docs/model-exploration/evidence/single_gap_series_set.json").read_text())["fit"]["beta_per_V"]

    m60 = UnifiedCompactV60.from_dict(res60["parameters"])
    w60 = HierarchicalVariabilityV60(m60, HierarchicalVariabilityConfig(**res60["variability_config_task_separated"]))

    groups, circuits = shared.load_groups()
    nmos = StandaloneNMOS.fit_fig2b(REPO_ROOT / "vulcan2d/data/fig2b_transistor_lookup.json")
    rev_lookup = load_reverse_lookup()
    vd = np.linspace(0.0, 2.0, 201)
    rev_fn = lambda g: (vd, np.array([rev_lookup.current(float(v), float(g)) for v in vd]))

    # Bare 1M held-out [14:]
    bs_ho, br_ho = groups[("1M", None, "SET")][14:], groups[("1M", None, "RESET")][14:]
    items_1m, _ = joint.bare_items(bs_ho, prior_beta)
    vs_1m, obs_s_1m, _, init_g05_1m = joint.observations(items_1m, circuits[("1M", None, "SET")])
    rv_1m = br_ho[0].voltage
    obs_r_1m = np.abs(np.stack([r.current for r in br_ho]))
    g0_1m = m60.invert_read_to_g0(0.50, init_g05_1m * 0.50, None, lam=float(m60.prior_lambda(2.5)))
    ps_1m, _, _, ge_1m, _, _ = m60.simulate_set(vs_1m, g0_1m, None, None, 2.5, step=0.0125, v_anchor_outward=0.50)
    pr_1m, _, _ = m60.simulate_reset(rv_1m, ge_1m, None, step=0.003, g_hrs_floor=0.90 * g0_1m, lam0_entry=m60.last_set_end_lambda)
    mc_1m = w60.simulate_ensemble_loop(vs_1m, rv_1m, g0_1m, None, None, v_reset_prev=2.5, n_mc=64, include_d2d=False, seed=20261209)

    def prep_1t(gv, s_rows, r_rows, seed_off, inc_d2d=False):
        vs, vr = s_rows[0].voltage, r_rows[0].voltage
        vpk = float(np.max(np.abs(vr)))
        fc = nmos.monotone_table(gv, scale=1.0, offset_v=NMOS_GATE_OFFSET_V, vmax=6.0)
        i05 = np.array([read_i_at(s.voltage, s.current, 0.50) for s in s_rows])
        obs_s = np.abs(np.stack([s.current for s in s_rows]))
        obs_r = np.abs(np.stack([r.current for r in r_rows]))
        g0 = m60.invert_read_to_g0(0.50, i05, fc, lam=float(m60.prior_lambda(vpk)))
        mc = w60.simulate_ensemble_loop(vs, vr, g0, nmos, gv, rev_1t_fn=rev_fn, v_reset_prev=vpk, n_mc=64, include_d2d=inc_d2d, seed=20261209 + seed_off)
        return {"vs": vs, "vr": vr, "obs_s": obs_s, "obs_r": obs_r, "mc": mc}

    d09_ho = prep_1t(0.9, groups[("1T1M", 0.9, "SET")][70:100], groups[("1T1M", 0.9, "RESET")][70:100], 11, inc_d2d=False)
    d11_zs = prep_1t(1.1, groups[("1T1M", 1.1, "SET")][:50], groups[("1T1M", 1.1, "RESET")][:50], 1, inc_d2d=False)
    d13_all = prep_1t(1.3, groups[("1T1M", 1.3, "SET")][:101], groups[("1T1M", 1.3, "RESET")][:101], 2, inc_d2d=True)

    # =========================================================================
    # FINAL FIG 1: 1x4 Clean Bipolar I-V (Measured vs Model + MC p15-p85)
    # =========================================================================
    fig1, axes1 = plt.subplots(1, 4, figsize=(13.6, 3.35))
    fig1.subplots_adjust(left=0.06, right=0.99, bottom=0.17, top=0.80, wspace=0.24)

    ax = axes1[0]
    style_iv_box(ax)
    aps_b, apr_b = int(vs_1m.argmax()), int(np.argmax(np.abs(rv_1m)))
    ms15, ms50, ms85 = np.quantile(obs_s_1m, [0.15, 0.50, 0.85], axis=0)
    mr15, mr50, mr85 = np.quantile(obs_r_1m, [0.15, 0.50, 0.85], axis=0)
    ps_m = np.median(np.abs(ps_1m), axis=0)
    pr_m = np.median(np.abs(pr_1m), axis=0)
    for is_ret, sl in [(False, slice(1, aps_b + 1)), (True, slice(aps_b, len(vs_1m)))]:
        idx = np.arange(len(vs_1m))[sl]
        idx = idx[vs_1m[idx] > 0.04]
        ls = "--" if is_ret else "-"
        ax.fill_between(vs_1m[idx], ms15[idx], ms85[idx], color=C_MEAS_SH, alpha=0.22, lw=0)
        ax.plot(vs_1m[idx], ms50[idx], color=C_MEAS, lw=1.25, ls=ls)
        ax.plot(vs_1m[idx], ps_m[idx], color=C_MOD, lw=1.35, ls=ls)
    vn_b = -np.abs(rv_1m)
    for is_ret, sl in [(False, slice(1, apr_b + 1)), (True, slice(apr_b, len(rv_1m) - 1))]:
        idx = np.arange(len(rv_1m))[sl]
        idx = idx[np.abs(vn_b[idx]) > 0.04]
        ls = "--" if is_ret else "-"
        ax.fill_between(vn_b[idx], mr15[idx], mr85[idx], color=C_MEAS_SH, alpha=0.22, lw=0)
        ax.fill_between(vn_b[idx], mc_1m["rst_p15"][idx], mc_1m["rst_p85"][idx], color=C_MOD_SH, alpha=0.18, lw=0)
        ax.plot(vn_b[idx], mr50[idx], color=C_MEAS, lw=1.25, ls=ls)
        ax.plot(vn_b[idx], pr_m[idx], color=C_MOD, lw=1.35, ls=ls)
    ax.set_yscale("log")
    ax.set_ylim(1e-11, 2e-2)
    ax.set_xlim(-2.6, 5.15)
    ax.set_ylabel("Current magnitude, |I| (A)", fontsize=9.0)
    ax.set_xlabel("Applied voltage, $V_{\\mathrm{app}}$ (V)", fontsize=9.0)
    ax.set_title("(a) Bare 1M · held-out (1.25 / 2.50 V/s)", fontsize=8.8, pad=6)
    ax.text(0.96, 0.06, "SET 0.805 dec\nRESET 0.984 dec", transform=ax.transAxes, ha="right", va="bottom", fontsize=7.6, color="#333333")

    for ax, dat, ttl, txt in [
        (axes1[1], d09_ho, "(b) Held-out · $V_G$ = 0.9 V (0.50 V/s)", "SET 0.213 dec\nCov. 71.7%"),
        (axes1[2], d11_zs, "(c) Zero-shot · $V_G$ = 1.1 V (1.00 V/s)", "Full loop 0.313 dec\nRESET out. 0.379 dec"),
        (axes1[3], d13_all, "(d) Full cohort · $V_G$ = 1.3 V (0.50 V/s)", "SET 0.276 dec\nOut. cov. 68.0%"),
    ]:
        style_iv_box(ax)
        vs, vr = dat["vs"], dat["vr"]
        aps, apr = int(vs.argmax()), int(np.argmax(np.abs(vr)))
        ms15, ms50, ms85 = np.quantile(dat["obs_s"], [0.15, 0.50, 0.85], axis=0)
        mr15, mr50, mr85 = np.quantile(dat["obs_r"], [0.15, 0.50, 0.85], axis=0)
        mc = dat["mc"]
        for is_ret, sl in [(False, slice(1, aps + 1)), (True, slice(aps, len(vs) - 1))]:
            idx = np.arange(len(vs))[sl]
            idx = idx[vs[idx] > 0.03]
            ls = "--" if is_ret else "-"
            ax.fill_between(vs[idx], ms15[idx], ms85[idx], color=C_MEAS_SH, alpha=0.22, lw=0)
            ax.fill_between(vs[idx], mc["set_p15"][idx], mc["set_p85"][idx], color=C_MOD_SH, alpha=0.18, lw=0)
            ax.plot(vs[idx], ms50[idx], color=C_MEAS, lw=1.25, ls=ls)
            ax.plot(vs[idx], mc["set_p50"][idx], color=C_MOD, lw=1.35, ls=ls)
        vn = -np.abs(vr)
        for is_ret, sl in [(False, slice(1, apr + 1)), (True, slice(apr, len(vr) - 1))]:
            idx = np.arange(len(vr))[sl]
            idx = idx[np.abs(vn[idx]) > 0.03]
            ls = "--" if is_ret else "-"
            ax.fill_between(vn[idx], mr15[idx], mr85[idx], color=C_MEAS_SH, alpha=0.22, lw=0)
            ax.fill_between(vn[idx], mc["rst_p15"][idx], mc["rst_p85"][idx], color=C_MOD_SH, alpha=0.18, lw=0)
            ax.plot(vn[idx], mr50[idx], color=C_MEAS, lw=1.25, ls=ls)
            ax.plot(vn[idx], mc["rst_p50"][idx], color=C_MOD, lw=1.35, ls=ls)
        ax.set_yscale("log")
        ax.set_ylim(2e-12, 2.5e-4)
        ax.set_xlim(-1.82, 5.15)
        ax.set_xlabel("Applied voltage, $V_{\\mathrm{app}}$ (V)", fontsize=9.0)
        ax.set_title(ttl, fontsize=8.8, pad=6)
        ax.text(0.96, 0.06, txt, transform=ax.transAxes, ha="right", va="bottom", fontsize=7.6, color="#333333")

    leg_h1 = [
        Line2D([], [], color=C_MEAS, lw=1.35, label="Measured (median)"),
        Patch(facecolor=C_MEAS_SH, alpha=0.30, label="Measured p15–p85"),
        Line2D([], [], color=C_MOD, lw=1.45, label="Model (median)"),
        Patch(facecolor=C_MOD_SH, alpha=0.25, label="Model MC p15–p85"),
        Line2D([], [], color="#555555", lw=1.1, ls="-", label="Outward"),
        Line2D([], [], color="#555555", lw=1.1, ls="--", label="Return"),
    ]
    fig1.legend(handles=leg_h1, loc="upper center", bbox_to_anchor=(0.52, 0.985), ncol=6, frameon=False, fontsize=8.4, columnspacing=1.2)
    save_both(fig1, out_dir, "final_01_unified_iv_overview.png")

    # =========================================================================
    # FINAL FIG 2: 1x2 Physical Time-Domain Capabilities Unlocked by Timestamps
    # =========================================================================
    fig2, axes2 = plt.subplots(1, 2, figsize=(9.6, 3.55))
    fig2.subplots_adjust(left=0.085, right=0.98, bottom=0.17, top=0.86, wspace=0.28)

    # (a) Sweep-rate kinetics across 0.15 - 6.0 V/s at V_G = 1.1 V
    ax = axes2[0]
    style_iv_box(ax)
    rates = np.geomspace(0.15, 6.0, 22)
    vs_sw = np.r_[np.linspace(0.0, 5.0, 251), np.linspace(4.98, 0.0, 250)]
    g0_sw = np.array([1.5e-8])
    ge_vals = []
    for rt in rates:
        _, _, _, ge_r, _, _ = m60.simulate_set(vs_sw, g0_sw, nmos, 1.1, 1.7, step=0.015, sweep_rate_v_per_s=float(rt))
        ge_vals.append(float(ge_r[0]) * 1e6)
    ax.axvspan(0.48, 1.04, color="#cbd5e1", alpha=0.28, lw=0, label="DC measurement window (0.5–1.0 V/s)")
    ax.axhline(m60.g_cons * 1e6, color="#64748b", ls="--", lw=1.0, label="Consolidation threshold $G_{\\mathrm{cons}}$")
    ax.plot(rates, ge_vals, color=C_MOD, lw=1.7, marker="o", ms=3.5, mfc="white", mew=1.2, label="Time-domain model ($V_G$ = 1.1 V)")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(0.13, 6.8)
    ax.set_ylim(3e-2, 7.0)
    ax.set_xlabel("Voltage sweep rate, $|\\mathrm{d}V/\\mathrm{d}t|$ (V/s)", fontsize=9.0)
    ax.set_ylabel("Post-SET conductance, $G_{\\mathrm{end}}$ (µS)", fontsize=9.0)
    ax.set_title("(a) Sweep-rate-dependent filament growth", fontsize=9.2, pad=7)
    ax.legend(loc="lower left", frameon=False, fontsize=7.6)

    # (b) Constant-bias real-time potentiation (dV = 0, dt > 0)
    ax = axes2[1]
    style_iv_box(ax)
    fc_11 = nmos.monotone_table(1.1, scale=1.0, offset_v=NMOS_GATE_OFFSET_V, vmax=6.0)
    rc_11 = rev_fn(1.1)
    t_hold = np.linspace(0.0, 2.0, 101)
    for vb, col, ls in [(2.25, C_ACC3, ":"), (2.45, C_ACC2, "--"), (2.65, C_MOD, "-")]:
        v_h = np.full_like(t_hold, vb)
        _, _, _, g_h, _ = m60.integrate_waveform(v_h, np.array([1.5e-8]), fc_11, rc_11, v_reset_prev=1.5, step=0.015, t_waveform=t_hold)
        ax.plot(t_hold, g_h[0] * 1e6, color=col, ls=ls, lw=1.65, label=f"$V_{{\\mathrm{{hold}}}}$ = {vb:.2f} V")
    ax.set_yscale("log")
    ax.set_xlim(0.0, 2.0)
    ax.set_ylim(1e-2, 4.0)
    ax.set_xlabel("Hold time, $t$ (s)", fontsize=9.0)
    ax.set_ylabel("Internal conductance, $G(t)$ (µS)", fontsize=9.0)
    ax.set_title("(b) Real-time potentiation under constant bias", fontsize=9.2, pad=7)
    ax.legend(loc="lower right", frameon=False, fontsize=8.0)
    save_both(fig2, out_dir, "final_02_time_domain_kinetics.png")

    # =========================================================================
    # FINAL FIG 3: Pure Current-Model Scorecard (Combined 1x2 + Split a / b)
    # =========================================================================
    b_ho = res60["bare_1m_heldout_last_8"]["models"]["v60"]
    c09_ho = res60["1t1m_cohorts"]["0p9V_heldout_last_30"]
    c09_all = res60["1t1m_cohorts"]["0p9V_full_100"]
    c11_zs = res60["1t1m_cohorts"]["1p1V_fig2c_zeroshot_50_1p0Vs"]
    c13_ho = res60["1t1m_cohorts"]["1p3V_heldout_last_31"]
    c13_all = res60["1t1m_cohorts"]["1p3V_full_101"]

    rmse_labels = [
        "1.1 V (ZS)\nSET",
        "0.9 V (HO)\nSET",
        "1.3 V (HO)\nSET",
        "1.1 V (ZS)\nFull loop",
        "1.1 V (ZS)\nRESET out.",
        "Bare 1M\nSET",
        "Bare 1M\nRESET",
    ]
    rmse_vals = [
        c11_zs["deterministic_models"]["v60"]["SET_RMSE_decade"],
        c09_ho["deterministic_models"]["v60"]["SET_RMSE_decade"],
        c13_ho["deterministic_models"]["v60"]["SET_RMSE_decade"],
        c11_zs["deterministic_models"]["v60"]["Full_Loop_RMSE_decade"],
        c11_zs["deterministic_models"]["v60"]["RESET_outward_RMSE_decade"],
        b_ho["SET_outward_RMSE_decade"],
        b_ho["RESET_auto_windows_RMSE_decade"]["full_reset_all"],
    ]

    cov_labels = [
        "0.9 V\nheld-out\n(C2C)",
        "0.9 V\nfull\n(D2D+C2C)",
        "1.3 V\nheld-out\n(D2D+C2C)",
        "1.3 V\nfull\n(C2C)",
        "1.3 V\nfull\n(D2D+C2C)",
    ]
    cov_vals = [
        c09_ho["monte_carlo_models"]["v60"]["C2C"]["RESET_all_p15_p85_coverage_pct"],
        c09_all["monte_carlo_models"]["v60"]["D2D_plus_C2C"]["RESET_all_p15_p85_coverage_pct"],
        c13_ho["monte_carlo_models"]["v60"]["D2D_plus_C2C"]["RESET_outward_p15_p85_coverage_pct"],
        c13_all["monte_carlo_models"]["v60"]["C2C"]["RESET_outward_p15_p85_coverage_pct"],
        c13_all["monte_carlo_models"]["v60"]["D2D_plus_C2C"]["RESET_outward_p15_p85_coverage_pct"],
    ]

    def draw_rmse(ax, title_str):
        style_bar_axes(ax)
        x = np.arange(len(rmse_labels))
        bars = ax.bar(x, rmse_vals, width=0.52, color=C_MOD, edgecolor="#1e3a5f", lw=0.65)
        for b, val in zip(bars, rmse_vals):
            ax.text(b.get_x() + b.get_width() / 2, val + 0.025, f"{val:.3f}", ha="center", va="bottom", fontsize=7.8, color="#1e3a5f")
        ax.set_xticks(x, rmse_labels, fontsize=7.6)
        ax.set_ylabel("Log-current RMSE (decade)", fontsize=9.0)
        ax.set_ylim(0.0, 1.18)
        ax.set_title(title_str, fontsize=9.2, pad=8)

    def draw_cov(ax, title_str):
        style_bar_axes(ax)
        x = np.arange(len(cov_labels))
        ax.axhline(70.0, color="#374151", ls="--", lw=1.05, zorder=1, label="Theoretical target (70%)")
        bars = ax.bar(x, cov_vals, width=0.46, color=C_MOD, edgecolor="#1e3a5f", lw=0.65, zorder=2)
        for b, val in zip(bars, cov_vals):
            y_t = val - 6.8 if (66.0 <= val <= 71.0) else val + 1.8
            col_t = "white" if (66.0 <= val <= 71.0) else "#1e3a5f"
            ax.text(b.get_x() + b.get_width() / 2, y_t, f"{val:.1f}%", ha="center", va="bottom", fontsize=8.0, color=col_t)
        ax.set_xticks(x, cov_labels, fontsize=7.8)
        ax.set_ylabel("Empirical p15–p85 coverage (%)", fontsize=9.0)
        ax.set_ylim(0.0, 90.0)
        ax.legend(loc="upper right", frameon=False, fontsize=8.0)
        ax.set_title(title_str, fontsize=9.2, pad=8)

    # Combined 1x2
    fig3, axes3 = plt.subplots(1, 2, figsize=(10.6, 3.6))
    fig3.subplots_adjust(left=0.075, right=0.985, bottom=0.22, top=0.87, wspace=0.24)
    draw_rmse(axes3[0], "(a) Held-out & zero-shot accuracy")
    draw_cov(axes3[1], "(b) Monte Carlo p15–p85 coverage")
    save_both(fig3, out_dir, "final_03_performance_summary.png")

    # Standalone compact panels for single-column PPT boxes
    fig3a, ax3a = plt.subplots(figsize=(5.5, 3.55))
    fig3a.subplots_adjust(left=0.14, right=0.98, bottom=0.20, top=0.88)
    draw_rmse(ax3a, "Held-out & zero-shot accuracy")
    save_both(fig3a, out_dir, "final_03a_rmse_only.png")

    fig3b, ax3b = plt.subplots(figsize=(5.2, 3.55))
    fig3b.subplots_adjust(left=0.15, right=0.97, bottom=0.22, top=0.88)
    draw_cov(ax3b, "Monte Carlo p15–p85 coverage")
    save_both(fig3b, out_dir, "final_03b_mc_coverage_only.png")


if __name__ == "__main__":
    main()
