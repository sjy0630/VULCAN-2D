"""Generate the complete, page-numbered 1:1 drop-in PPT replacement figure pack for v6.0.

Replaces every single stale v4.4 simulation figure across Pages 6, 7, 8, 10, and 12 of the
presentation deck with frozen UnifiedCompactV60 + HierarchicalVariabilityV60 results in a
unified Nature Electronics / IEEE TED publication aesthetic (300 DPI, pure white background,
thin 0.8 pt frames, zero gridlines, muted charcoal / steel-navy / rust palette).

Outputs (saved to `.../2026-12-09-01-.../ppt_dropin_pack_v60/`):
  - p06_multi_gate_set_1x3.png           (Page 6, right-bottom)
  - p07_1_thermal_feedback_ablation.png  (Page 7, left-bottom)
  - p07_2_conductance_vs_time_1p1V.png   (Page 7, middle — real time t (s)!)
  - p07_3_1p1V_closed_loop_iv.png        (Page 7, right-top)
  - p07_4_reset_entry_conductance.png    (Page 7, right-bottom)
  - p08_1_1p4V_zeroshot_iv.png           (Page 8, left-bottom)
  - p08_2a_array_322_median_cell_iv.png  (Page 8, middle-bottom — median cell 322)
  - p08_2b_array_222_zeroshot_iv.png     (Page 8, middle-bottom — device 222)
  - p08_3_unseen_gates_1p4_1p5_bars.png  (Page 8, right-top)
  - p08_4_15cell_cross_device_stats.png  (Page 8, right-bottom)
  - p10_mc_coverage_with_15cells.png     (Page 10, left — integrated MC variability panel)
  - p12_supp_12panel_v60_mc.png          (Page 12, full 3x4 twelve-panel overview)
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil
import sys
import time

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
    "font.sans-serif": ["Helvetica", "Arial", "PingFang HK", "STHeiti", "DejaVu Sans"],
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

from analysis import refit_iv41 as iv
from analysis import validate_joint_gap_set as joint
from analysis.et_two_channel_model import StandaloneNMOS
from analysis.unified_compact_v44 import NMOS_GATE_OFFSET_V
from analysis.unified_compact_v50 import DT_B1500A_STEP_S, HierarchicalVariabilityConfig
from analysis.unified_compact_v60 import HierarchicalVariabilityV60, UnifiedCompactV60
from vulcan2d import validate_shared_device as shared
from vulcan2d.transistor import load_reverse_lookup

ITER15_DIR = REPO_ROOT / "docs/model-exploration/iterations/2026-12-09-01-去补丁化统一第一性原理紧凑模型v6.0"
ITER15_JSON = ITER15_DIR / "iteration_2026_12_09_01_results.json"
REPLAY_JSON = ITER15_DIR / "v60_full_7gate_and_15cell_replay.json"
OUT_DIR = ITER15_DIR / "ppt_dropin_pack_v60"

C_MEAS = "#1f2937"      # Charcoal black
C_MEAS_SH = "#9ca3af"   # Soft grey band
C_MOD = "#2b5b84"       # Deep steel navy
C_MOD_SH = "#4a7eb0"    # Subtle blue band
C_RUST = "#b85d3b"      # Muted terracotta/rust (for RESET bars/markers)
C_GREY_BAR = "#94a3b8"  # Muted slate grey (for ablation without thermal)


def read_i_at(v: np.ndarray, i: np.ndarray, target_v: float, branch: str = "outward") -> float:
    ok = np.isfinite(v) & np.isfinite(i)
    v, i = v[ok], i[ok]
    ap = int(np.argmax(np.abs(v)))
    if branch == "outward":
        vx, ix = np.abs(v[: ap + 1]), np.abs(i[: ap + 1])
    else:
        vx, ix = np.abs(v[ap:][::-1]), np.abs(i[ap:][::-1])
    uv, ui = np.unique(vx, return_index=True)
    return max(float(np.interp(target_v, uv, ix[ui])), 1.0e-14)


def rmse(pred: np.ndarray, meas: np.ndarray, mask: np.ndarray) -> float:
    r = np.maximum(np.abs(pred[mask]), 1.0e-18) / np.maximum(np.abs(meas[mask]), 1.0e-18)
    return float(np.sqrt(np.mean(np.log10(r) ** 2)))


def style_iv_box(ax, fontsize=8.0):
    for sp in ax.spines.values():
        sp.set_color("#222222")
        sp.set_linewidth(0.8)
    ax.tick_params(which="both", top=True, right=True, direction="in", labelsize=fontsize, colors="#222222")
    ax.grid(False)


def style_bar_axes(ax, fontsize=8.2):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#222222")
    ax.spines["bottom"].set_color("#222222")
    ax.spines["left"].set_linewidth(0.85)
    ax.spines["bottom"].set_linewidth(0.85)
    ax.tick_params(direction="out", top=False, right=False, labelsize=fontsize, colors="#222222")
    ax.grid(False)


def plot_bipolar_iv(ax, vs, vr, obs_s, obs_r, mc_dict, lw_m=1.2, lw_p=1.3, show_bands=True, xlim=(-1.75, 5.15), ylim=(2e-12, 2.5e-4)):
    aps, apr = int(vs.argmax()), int(np.argmax(np.abs(vr)))
    ms15, ms50, ms85 = np.quantile(obs_s, [0.15, 0.50, 0.85], axis=0)
    mr15, mr50, mr85 = np.quantile(obs_r, [0.15, 0.50, 0.85], axis=0)
    for is_ret, sl in [(False, slice(1, aps + 1)), (True, slice(aps, len(vs) - 1))]:
        idx = np.arange(len(vs))[sl]
        idx = idx[vs[idx] > 0.03]
        ls = "--" if is_ret else "-"
        if show_bands:
            ax.fill_between(vs[idx], ms15[idx], ms85[idx], color=C_MEAS_SH, alpha=0.22, lw=0)
            ax.fill_between(vs[idx], mc_dict["set_p15"][idx], mc_dict["set_p85"][idx], color=C_MOD_SH, alpha=0.18, lw=0)
        ax.plot(vs[idx], ms50[idx], color=C_MEAS, lw=lw_m, ls=ls)
        ax.plot(vs[idx], mc_dict["set_p50"][idx], color=C_MOD, lw=lw_p, ls=ls)
    vn = -np.abs(vr)
    for is_ret, sl in [(False, slice(1, apr + 1)), (True, slice(apr, len(vr) - 1))]:
        idx = np.arange(len(vr))[sl]
        idx = idx[np.abs(vn[idx]) > 0.03]
        ls = "--" if is_ret else "-"
        if show_bands:
            ax.fill_between(vn[idx], mr15[idx], mr85[idx], color=C_MEAS_SH, alpha=0.22, lw=0)
            ax.fill_between(vn[idx], mc_dict["rst_p15"][idx], mc_dict["rst_p85"][idx], color=C_MOD_SH, alpha=0.18, lw=0)
        ax.plot(vn[idx], mr50[idx], color=C_MEAS, lw=lw_m, ls=ls)
        ax.plot(vn[idx], mc_dict["rst_p50"][idx], color=C_MOD, lw=lw_p, ls=ls)
    ax.set_yscale("log")
    ax.set_ylim(*ylim)
    ax.set_xlim(*xlim)


def resolve_workbook(cli_workbook: str | None) -> Path:
    raw = cli_workbook or os.environ.get("VULCAN_FULL_WORKBOOK")
    if raw:
        p = Path(raw).expanduser()
        if p.exists():
            return p
    for cand in (REPO_ROOT / "不同栅压_原始曲线数据.xlsx", REPO_ROOT.parent / "不同栅压_原始曲线数据.xlsx"):
        if cand.exists():
            return cand
    raise FileNotFoundError("Pass --workbook /path/to/不同栅压_原始曲线数据.xlsx or set VULCAN_FULL_WORKBOOK.")


def main():
    ap = argparse.ArgumentParser(description="Generate complete v6.0 1:1 PPT drop-in figure pack.")
    ap.add_argument("--workbook", type=str, default=None)
    ap.add_argument("--cache-dir", type=Path, default=Path("/tmp/vulcan_iv41_cache"))
    args = ap.parse_args()

    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    wb = resolve_workbook(args.workbook)
    print(f"[1/6] Loading v6.0 checkpoint, repo cohorts & cached multi-gate/15-cell workbook...", flush=True)
    idx_wb = iv.origin_cache(wb, args.cache_dir)

    res60 = json.loads(ITER15_JSON.read_text(encoding="utf-8"))
    rep60 = json.loads(REPLAY_JSON.read_text(encoding="utf-8"))
    mdl = UnifiedCompactV60.from_dict(res60["parameters"])
    p_noth = dict(res60["parameters"])
    p_noth["R_th0_K_per_W"] = 1.0e-12
    mdl_noth = UnifiedCompactV60.from_dict(p_noth)
    var_wrap = HierarchicalVariabilityV60(mdl, HierarchicalVariabilityConfig(**res60["variability_config_task_separated"]))

    nmos = StandaloneNMOS.fit_fig2b(REPO_ROOT / "vulcan2d/data/fig2b_transistor_lookup.json")
    rev_lookup = load_reverse_lookup()
    vd = np.linspace(0.0, 2.0, 201)
    fwd_1t = lambda g, off=NMOS_GATE_OFFSET_V: nmos.monotone_table(g, scale=1.0, offset_v=off, vmax=6.0)
    rev_1t = lambda g: (vd, np.array([rev_lookup.current(float(v), float(g)) for v in vd]))

    groups, circuits = shared.load_groups()
    prior_beta = json.loads((REPO_ROOT / "docs/model-exploration/evidence/single_gap_series_set.json").read_text())["fit"]["beta_per_V"]

    # Helper to load held-out IV41 gate cohort
    def load_iv41_ho(g: float):
        sh = round((g - 0.9) * 10) + 5
        coh, _ = iv.load_cohort(idx_wb, args.cache_dir, sh, g)
        sr, rr = coh["SET"], coh["RESET"]
        nm = min(len(sr), len(rr))
        cut = int(0.7 * nm) if g <= 1.3 else 0
        return sr[:nm][cut:], rr[:nm][cut:]

    # Helper to load array cell by label
    cell_sheet_map = {}
    for sh in range(14, 29):
        lab = idx_wb["names"][sh - 1].split("_", 1)[1]
        cell_sheet_map[lab] = sh

    def load_cell(lab: str):
        sh = cell_sheet_map[lab]
        coh, _ = iv.load_cohort(idx_wb, args.cache_dir, sh, 1.1)
        sr, rr = coh["SET"], coh["RESET"]
        nm = min(len(sr), len(rr))
        return sr[:nm], rr[:nm], sh - 14

    # =========================================================================
    # PAGE 6: p06_multi_gate_set_1x3.png (V_G = 0.9, 1.1, 1.3 V SET)
    # =========================================================================
    print("[2/6] Rendering Page 6 (multi-gate SET 1x3)...", flush=True)
    fig6, axes6 = plt.subplots(1, 3, figsize=(6.2, 2.15))
    fig6.subplots_adjust(left=0.11, right=0.985, bottom=0.22, top=0.77, wspace=0.24)
    for k, (g, sr_g) in enumerate([
        (0.9, groups[("1T1M", 0.9, "SET")][70:100]),
        (1.1, groups[("1T1M", 1.1, "SET")][:50]),
        (1.3, groups[("1T1M", 1.3, "SET")][70:101]),
    ]):
        ax = axes6[k]
        style_iv_box(ax, fontsize=7.0)
        vs = sr_g[0].voltage
        obs_s = np.abs(np.stack([s.current for s in sr_g]))
        fc = fwd_1t(g)
        i05 = np.array([read_i_at(s.voltage, s.current, 0.50, "outward") for s in sr_g])
        vpk = 1.75 if g == 1.1 else 1.50
        g0 = mdl.invert_read_to_g0(0.50, i05, fc, lam=float(mdl.prior_lambda(vpk)))
        ps, _, _, _, _, _ = mdl.simulate_set(vs, g0, nmos, g, vpk, step=0.0125, v_anchor_outward=0.50)
        aps = int(vs.argmax())
        m15, m50, m85 = np.quantile(obs_s, [0.15, 0.50, 0.85], axis=0)
        p50 = np.median(np.abs(ps), axis=0)
        for is_ret, sl in [(False, slice(1, aps + 1)), (True, slice(aps, len(vs) - 1))]:
            id_ = np.arange(len(vs))[sl]
            id_ = id_[vs[id_] > 0.04]
            ls = "--" if is_ret else "-"
            ax.fill_between(vs[id_], m15[id_], m85[id_], color=C_MEAS_SH, alpha=0.22, lw=0)
            ax.plot(vs[id_], m50[id_], color=C_MEAS, lw=1.05, ls=ls)
            ax.plot(vs[id_], p50[id_], color=C_MOD, lw=1.15, ls=ls)
        ax.set_yscale("log")
        ax.set_ylim(2e-11, 4e-4)
        ax.set_xlim(0.0, 5.15)
        ax.set_xticks([0, 1, 2, 3, 4, 5])
        ax.set_title(f"$V_G$ = {g:.1f} V", fontsize=7.8, pad=4)
        ax.set_xlabel("$V_{\\mathrm{app}}$ (V)", fontsize=7.5)
        if k == 0:
            ax.set_ylabel("|I| (A)", fontsize=7.8)
        else:
            ax.set_yticklabels([])
    leg6 = [
        Line2D([], [], color=C_MEAS, lw=1.15, label="Measured"),
        Line2D([], [], color=C_MOD, lw=1.25, label="Model (v6.0)"),
        Line2D([], [], color="#555555", lw=0.95, ls="-", label="Outward"),
        Line2D([], [], color="#555555", lw=0.95, ls="--", label="Return"),
    ]
    fig6.legend(handles=leg6, loc="upper center", bbox_to_anchor=(0.54, 0.99), ncol=4, frameon=False, fontsize=7.2, columnspacing=1.0)
    fig6.savefig(OUT_DIR / "p06_multi_gate_set_1x3.png", dpi=300)
    plt.close(fig6)

    # =========================================================================
    # PAGE 7: 4 replacement figures (thermal ablation, G(t), 1.1V loop, entry G)
    # =========================================================================
    print("[3/6] Rendering Page 7 (thermal ablation, G(t), 1.1V closed-loop, entry G)...", flush=True)

    # --- p07_1: Thermal feedback ablation (Bare 1M, 1.3 V, 1.4 V, 1.5 V) ---
    bs_ho, br_ho = groups[("1M", None, "SET")][14:], groups[("1M", None, "RESET")][14:]
    items_1m, _ = joint.bare_items(bs_ho, prior_beta)
    vs_1m, obs_s_1m, _, ig_1m = joint.observations(items_1m, circuits[("1M", None, "SET")])
    rv_1m = br_ho[0].voltage
    obs_r_1m = np.abs(np.stack([r.current for r in br_ho]))
    mr_1m = np.broadcast_to(np.abs(rv_1m) > 0.05, obs_r_1m.shape)
    g0_1m = mdl.invert_read_to_g0(0.50, ig_1m * 0.50, None, lam=float(mdl.prior_lambda(2.5)))
    ps_1m, _, _, ge_1m, _, _ = mdl.simulate_set(vs_1m, g0_1m, None, None, 2.5, step=0.0125, v_anchor_outward=0.50)
    lam_1m = mdl.last_set_end_lambda.copy()
    pr_1m_on, _, _ = mdl.simulate_reset(rv_1m, ge_1m, None, step=0.003, g_hrs_floor=0.90 * g0_1m, lam0_entry=lam_1m)
    pr_1m_off, _, _ = mdl_noth.simulate_reset(rv_1m, ge_1m, None, step=0.003, g_hrs_floor=0.90 * g0_1m, lam0_entry=lam_1m)
    ablation_labels = ["Bare 1M", "1.3 V", "1.4 V", "1.5 V"]
    ablation_off = [rmse(pr_1m_off, obs_r_1m, mr_1m)]
    ablation_on = [rmse(pr_1m_on, obs_r_1m, mr_1m)]

    # Also compute 7-gate entry conductance while looping over 0.9..1.5 V
    entry_gates = (0.9, 1.0, 1.1, 1.2, 1.3, 1.4, 1.5)
    entry_meas_uS, entry_pred_uS = [], []
    iv41_plot_cache = {}
    for g in entry_gates:
        sr, rr = load_iv41_ho(g)
        vs, vr = sr[0].voltage, rr[0].voltage
        fc, rc = fwd_1t(g), rev_1t(g)
        i05 = np.array([read_i_at(s.voltage, s.current, 0.50, "outward") for s in sr])
        is_025 = np.array([read_i_at(s.voltage, s.current, 0.25, "return") for s in sr])
        obs_s = np.abs(np.stack([s.current for s in sr]))
        obs_r = np.abs(np.stack([r.current for r in rr]))
        mr = np.stack([r.masks["use_unclamped"] for r in rr]) & (np.abs(vr) > 0.05)

        g0 = mdl.invert_read_to_g0(0.50, i05, fc, lam=float(mdl.prior_lambda(1.5)))
        ps, _, _, ge, _, _ = mdl.simulate_set(vs, g0, nmos, g, 1.5, step=0.0125, v_anchor_outward=0.50)
        lam_e = mdl.last_set_end_lambda.copy()
        pr_on, _, _ = mdl.simulate_reset(vr, ge, rc, fwd_1t_curve=fc, step=0.005, g_hrs_floor=0.90 * g0, lam0_entry=lam_e)
        if g in (1.3, 1.4, 1.5):
            pr_off, _, _ = mdl_noth.simulate_reset(vr, ge, rc, fwd_1t_curve=fc, step=0.005, g_hrs_floor=0.90 * g0, lam0_entry=lam_e)
            ablation_off.append(rmse(pr_off, obs_r, mr))
            ablation_on.append(rmse(pr_on, obs_r, mr))

        # Entry readback conductance at +0.25 V (direct, model-independent x-axis: |I(+0.25V)| / 0.25 V)
        ps_025 = np.array([read_i_at(vs, ps[k], 0.25, "return") for k in range(len(sr))])
        entry_meas_uS.append(float(np.median(is_025) / 0.25 * 1e6))
        entry_pred_uS.append(float(np.median(ps_025) / 0.25 * 1e6))

        if g in (0.9, 1.0, 1.1, 1.3, 1.4, 1.5):
            mc_g = var_wrap.simulate_ensemble_loop(
                vs, vr, g0, nmos, g, rev_1t_fn=rev_1t, v_reset_prev=1.5, n_mc=48, include_d2d=(g >= 1.3), seed=20261500 + int(round(g * 10))
            )
            iv41_plot_cache[g] = (vs, vr, obs_s, obs_r, mc_g)

    fig71, ax = plt.subplots(figsize=(4.4, 2.55))
    fig71.subplots_adjust(left=0.15, right=0.97, bottom=0.20, top=0.84)
    style_bar_axes(ax, fontsize=8.0)
    x = np.arange(len(ablation_labels))
    w = 0.34
    b1 = ax.bar(x - w / 2, ablation_off, width=w, color=C_GREY_BAR, edgecolor="#475569", lw=0.6, label="Without thermal feedback")
    b2 = ax.bar(x + w / 2, ablation_on, width=w, color=C_MOD, edgecolor="#1e3a5f", lw=0.6, label="With thermal feedback")
    for b, v in zip(b1, ablation_off):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.05, f"{v:.2f}", ha="center", va="bottom", fontsize=7.0, color="#475569")
    for b, v in zip(b2, ablation_on):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.05, f"{v:.2f}", ha="center", va="bottom", fontsize=7.0, color="#1e3a5f")
    ax.set_xticks(x, ablation_labels, fontsize=8.0)
    ax.set_ylabel("RESET RMSE (decade)", fontsize=8.4)
    ax.set_xlabel("Operating condition", fontsize=8.2)
    ax.set_ylim(0.0, max(ablation_off) * 1.18)
    ax.legend(loc="upper right", frameon=False, fontsize=7.3)
    fig71.savefig(OUT_DIR / "p07_1_thermal_feedback_ablation.png", dpi=300)
    plt.close(fig71)

    # --- p07_2: Internal conductance G(t) vs REAL TIME t (s) at V_G = 1.1 V ---
    s11_f2c, r11_f2c = groups[("1T1M", 1.1, "SET")][:50], groups[("1T1M", 1.1, "RESET")][:50]
    vs_11, vr_11 = s11_f2c[0].voltage, r11_f2c[0].voltage
    fc_11, rc_11 = fwd_1t(1.1), rev_1t(1.1)
    i05_11 = np.array([read_i_at(s.voltage, s.current, 0.50, "outward") for s in s11_f2c])
    g0_11 = mdl.invert_read_to_g0(0.50, i05_11, fc_11, lam=float(mdl.prior_lambda(1.75)))
    g0_med = np.array([float(np.median(g0_11))])
    v_full_11 = np.r_[vs_11, -np.abs(vr_11[1:])]
    # Real B1500A time axis (DT_B1500A_STEP_S = 0.020 s/pt at 1.00 V/s for Fig. 2c)
    t_full_11 = np.arange(len(v_full_11), dtype=float) * DT_B1500A_STEP_S
    _, _, _, g_traj_11, _ = mdl.integrate_waveform(v_full_11, g0_med, fc_11, rc_11, v_reset_prev=1.75, step=0.0125)
    g_tr = g_traj_11[0]
    aps_11 = int(vs_11.argmax())
    t_apex = t_full_11[aps_11]
    t_zero = t_full_11[len(vs_11) - 1]
    t_end = t_full_11[-1]

    fig72, ax = plt.subplots(figsize=(4.6, 2.75))
    fig72.subplots_adjust(left=0.17, right=0.97, bottom=0.19, top=0.86)
    style_iv_box(ax, fontsize=7.8)
    ax.plot(t_full_11, g_tr, color=C_MOD, lw=1.6)
    ax.axvline(t_apex, color="#94a3b8", ls=":", lw=0.9)
    ax.axvline(t_zero, color="#94a3b8", ls=":", lw=0.9)
    ax.set_yscale("log")
    g_lo = min(float(g_tr.min()) * 0.4, 2e-10)
    g_hi = max(float(g_tr.max()) * 4.0, 4e-5)
    ax.set_ylim(g_lo, g_hi)
    ax.set_xlim(0.0, t_end)
    ax.set_xlabel("Real elapsed time, $t$ (s)", fontsize=8.6)
    ax.set_ylabel("Internal conductance, $G$ (S)", fontsize=8.4)
    # Clean phase headers above box
    ax.text(t_apex * 0.5 / t_end, 1.04, "SET sweep", transform=ax.transAxes, ha="center", va="bottom", fontsize=7.5, color="#333333")
    ax.text((t_apex + t_zero) * 0.5 / t_end, 1.04, "SET return", transform=ax.transAxes, ha="center", va="bottom", fontsize=7.5, color="#333333")
    ax.text((t_zero + t_end) * 0.5 / t_end, 1.04, "RESET", transform=ax.transAxes, ha="center", va="bottom", fontsize=7.5, color="#333333")
    fig72.savefig(OUT_DIR / "p07_2_conductance_vs_time_1p1V.png", dpi=300)
    plt.close(fig72)

    # --- p07_3: 1.1 V closed-loop I-V (zero-shot Fig. 2c, 50 paired cycles) ---
    obs_s11 = np.abs(np.stack([s.current for s in s11_f2c]))
    obs_r11 = np.abs(np.stack([r.current for r in r11_f2c]))
    mc_11_f2c = var_wrap.simulate_ensemble_loop(
        vs_11, vr_11, g0_11, nmos, 1.1, rev_1t_fn=rev_1t, v_reset_prev=1.75, n_mc=64, include_d2d=False, seed=20261210
    )
    fig73, ax = plt.subplots(figsize=(4.7, 2.85))
    fig73.subplots_adjust(left=0.16, right=0.97, bottom=0.19, top=0.88)
    style_iv_box(ax, fontsize=7.8)
    plot_bipolar_iv(ax, vs_11, vr_11, obs_s11, obs_r11, mc_11_f2c, lw_m=1.25, lw_p=1.35, show_bands=True, xlim=(-1.80, 5.15), ylim=(2e-12, 2.5e-4))
    ax.set_xlabel("Signed applied voltage, $V_{\\mathrm{app}}$ (V)", fontsize=8.4)
    ax.set_ylabel("Current magnitude, |I| (A)", fontsize=8.4)
    ax.set_title("1T1M $V_G$ = 1.1 V · 50 paired cycles (zero-shot)", fontsize=8.2, pad=5)
    ax.text(0.04, 0.90, "RESET", transform=ax.transAxes, fontsize=7.6, color="#333333")
    ax.text(0.84, 0.72, "SET", transform=ax.transAxes, fontsize=7.6, color="#333333")
    leg73 = [
        Line2D([], [], color=C_MEAS, lw=1.2, label="Measured"),
        Line2D([], [], color=C_MOD, lw=1.3, label="Model (MC)"),
        Line2D([], [], color="#555555", lw=1.0, ls="-", label="Outward"),
        Line2D([], [], color="#555555", lw=1.0, ls="--", label="Return"),
    ]
    ax.legend(handles=leg73, loc="lower right", ncol=2, frameon=False, fontsize=6.9, handlelength=1.6, columnspacing=0.9)
    fig73.savefig(OUT_DIR / "p07_3_1p1V_closed_loop_iv.png", dpi=300)
    plt.close(fig73)

    # --- p07_4: Measured vs Autonomous SET-return readback conductance (0.9..1.5 V + 1.1V Fig.2c) ---
    fig74, ax = plt.subplots(figsize=(4.7, 2.65))
    fig74.subplots_adjust(left=0.16, right=0.96, bottom=0.20, top=0.92)
    style_iv_box(ax, fontsize=7.8)
    lo_g, hi_g = 0.05, 120.0
    ax.plot([lo_g, hi_g], [lo_g, hi_g], color="#64748b", ls="--", lw=0.95, zorder=1)
    ax.text(1.4, 2.9, "$y = x$", fontsize=7.6, color="#475569", rotation=28)
    ax.scatter(entry_meas_uS, entry_pred_uS, color=C_RUST, s=26, zorder=4)
    offsets = {
        0.9: (5, 3),
        1.0: (5, -8),
        1.1: (-18, 6),
        1.2: (5, -2),
        1.3: (-24, -10),
        1.4: (6, 2),
        1.5: (6, 2),
    }
    for g, xm, yp in zip(entry_gates, entry_meas_uS, entry_pred_uS):
        dx, dy = offsets[g]
        ax.annotate(f"{g:.1f} V", (xm, yp), xytext=(dx, dy), textcoords="offset points", fontsize=7.2, color="#1f2937")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(lo_g, hi_g)
    ax.set_ylim(lo_g, hi_g)
    ax.set_xlabel("Measured SET-return conductance at +0.25 V ($\\mu$S)", fontsize=7.9)
    ax.set_ylabel("Predicted conductance ($\\mu$S)", fontsize=8.0)
    fig74.savefig(OUT_DIR / "p07_4_reset_entry_conductance.png", dpi=300)
    plt.close(fig74)

    # =========================================================================
    # PAGE 8: 4 replacement figures (1.4 V, Cell 322 & 222, 1.4/1.5V bars, 15-cell stats)
    # =========================================================================
    print("[4/6] Rendering Page 8 (1.4V unseen, array cell 322/222, 1.4/1.5V bars, 15-cell stats)...", flush=True)

    # --- p08_1: Zero-shot holdout V_G = 1.4 V (101 pairs) ---
    vs14, vr14, os14, or14, mc14 = iv41_plot_cache[1.4]
    fig81, ax = plt.subplots(figsize=(4.5, 3.05))
    fig81.subplots_adjust(left=0.17, right=0.97, bottom=0.18, top=0.89)
    style_iv_box(ax, fontsize=7.8)
    plot_bipolar_iv(ax, vs14, vr14, os14, or14, mc14, lw_m=1.25, lw_p=1.35, show_bands=True, xlim=(-1.60, 5.15), ylim=(2e-12, 2.5e-4))
    ax.set_xlabel("Applied voltage, $V_{\\mathrm{app}}$ (V)", fontsize=8.4)
    ax.set_ylabel("Current magnitude, |I| (A)", fontsize=8.4)
    ax.set_title("Zero-shot holdout · $V_G$ = 1.4 V (101 pairs)", fontsize=8.4, pad=5)
    ax.text(0.05, 0.90, "RESET", transform=ax.transAxes, fontsize=7.6, color="#333333")
    ax.text(0.84, 0.90, "SET", transform=ax.transAxes, fontsize=7.6, color="#333333")
    ax.legend(handles=leg73, loc="lower right", ncol=2, frameon=False, fontsize=7.0, handlelength=1.6, columnspacing=0.9)
    fig81.savefig(OUT_DIR / "p08_1_1p4V_zeroshot_iv.png", dpi=300)
    plt.close(fig81)

    # Pre-simulate MC for the 5 array cells needed for Page 8 & Page 12
    cell_plot_cache = {}
    for lab in ("222", "333", "422", "322", "阵列_311"):
        sr_c, rr_c, idx_sh = load_cell(lab)
        vs_c, vr_c = sr_c[0].voltage, rr_c[0].voltage
        rpk = float(np.max(np.abs(vr_c)))
        i05_c = np.array([read_i_at(s.voltage, s.current, 0.50, "outward") for s in sr_c])
        g0_c = mdl.invert_read_to_g0(0.50, i05_c, fc_11, lam=float(mdl.prior_lambda(rpk)))
        os_c = np.abs(np.stack([s.current for s in sr_c]))
        or_c = np.abs(np.stack([r.current for r in rr_c]))
        mc_c = var_wrap.simulate_ensemble_loop(
            vs_c, vr_c, g0_c, nmos, 1.1, rev_1t_fn=rev_1t, v_reset_prev=rpk, n_mc=48, include_d2d=True, seed=20261309 + idx_sh
        )
        cell_plot_cache[lab] = (vs_c, vr_c, os_c, or_c, mc_c)

    # --- p08_2a (median cell 322) and p08_2b (cell 222) ---
    for fname, lab, title_str in [
        ("p08_2a_array_322_median_cell_iv.png", "322", "Zero-shot · Array device 322 (median cell)"),
        ("p08_2b_array_222_zeroshot_iv.png", "222", "Zero-shot · Array device 222"),
    ]:
        vs_c, vr_c, os_c, or_c, mc_c = cell_plot_cache[lab]
        rec = rep60["cross_cell_15_per_device"][lab]
        fig82, ax = plt.subplots(figsize=(4.5, 3.05))
        fig82.subplots_adjust(left=0.17, right=0.97, bottom=0.18, top=0.89)
        style_iv_box(ax, fontsize=7.8)
        plot_bipolar_iv(ax, vs_c, vr_c, os_c, or_c, mc_c, lw_m=1.25, lw_p=1.35, show_bands=True, xlim=(-1.80, 5.15), ylim=(2e-12, 2.5e-4))
        ax.set_xlabel("Applied voltage, $V_{\\mathrm{app}}$ (V)", fontsize=8.4)
        ax.set_ylabel("Current magnitude, |I| (A)", fontsize=8.4)
        ax.set_title(title_str, fontsize=8.3, pad=5)
        ax.text(
            0.96, 0.06,
            f"Full loop = {rec['Full_loop_zero_shot_RMSE']:.3f} dec\nRESET cov. = {rec['MC_d2d_c2c_RESET_coverage_pct']:.1f}%",
            transform=ax.transAxes, ha="right", va="bottom", fontsize=7.5, color="#1f2937",
        )
        fig82.savefig(OUT_DIR / fname, dpi=300)
        plt.close(fig82)

    # --- p08_3: Unseen gates 1.4 V & 1.5 V SET / RESET grouped bar chart ---
    g14 = rep60["iv41_7gates_heldout"]["1.4"]
    g15 = rep60["iv41_7gates_heldout"]["1.5"]
    fig83, ax = plt.subplots(figsize=(4.5, 2.35))
    fig83.subplots_adjust(left=0.16, right=0.97, bottom=0.22, top=0.82)
    style_bar_axes(ax, fontsize=8.0)
    xg = np.array([0, 1])
    wg = 0.30
    set_g = [g14["SET_RMSE_decade"], g15["SET_RMSE_decade"]]
    rst_g = [g14["RESET_auto_full_RMSE_decade"], g15["RESET_auto_full_RMSE_decade"]]
    bs_g = ax.bar(xg - wg / 2, set_g, width=wg, color=C_MOD, edgecolor="#1e3a5f", lw=0.6, label="SET")
    br_g = ax.bar(xg + wg / 2, rst_g, width=wg, color=C_RUST, edgecolor="#7c2d12", lw=0.6, label="RESET")
    for b, v in zip(bs_g, set_g):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.03, f"{v:.3f}", ha="center", va="bottom", fontsize=7.6, color="#1e3a5f")
    for b, v in zip(br_g, rst_g):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.03, f"{v:.3f}", ha="center", va="bottom", fontsize=7.6, color="#7c2d12")
    ax.set_xticks(xg, ["1.4 V (unseen)", "1.5 V (unseen)"], fontsize=8.2)
    ax.set_ylabel("Log-current RMSE (dec)", fontsize=8.2)
    ax.set_ylim(0.0, 1.32)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.18), ncol=2, frameon=False, fontsize=8.0)
    fig83.savefig(OUT_DIR / "p08_3_unseen_gates_1p4_1p5_bars.png", dpi=300)
    plt.close(fig83)

    # --- p08_4: Copy verified 15-cell cross-device transfer stats ---
    shutil.copy2(ITER15_DIR / "final_ppt_figures/final_04_15cell_cross_device_stats.png", OUT_DIR / "p08_4_15cell_cross_device_stats.png")

    # =========================================================================
    # PAGE 10: Integrated MC variability coverage chart (including 15-cell array!)
    # =========================================================================
    print("[5/6] Rendering Page 10 (MC p15-p85 coverage incl. 15-cell array)...", flush=True)
    c09_ho = res60["1t1m_cohorts"]["0p9V_heldout_last_30"]["monte_carlo_models"]["v60"]["C2C"]["RESET_all_p15_p85_coverage_pct"]
    c09_all = res60["1t1m_cohorts"]["0p9V_full_100"]["monte_carlo_models"]["v60"]["D2D_plus_C2C"]["RESET_all_p15_p85_coverage_pct"]
    c13_all = res60["1t1m_cohorts"]["1p3V_full_101"]["monte_carlo_models"]["v60"]["D2D_plus_C2C"]["RESET_outward_p15_p85_coverage_pct"]
    c15_rst = rep60["cross_cell_15_summary"]["median_MC_d2d_c2c_RESET_coverage_pct"]
    c15_lp = rep60["cross_cell_15_summary"]["median_MC_d2d_c2c_Full_loop_coverage_pct"]

    cov_labels = ["0.9 V\n(HO, C2C)", "0.9 V\n(Full)", "1.3 V\n(Outward)", "15-Cell\nRESET", "15-Cell\nFull Loop"]
    cov_vals = [c09_ho, c09_all, c13_all, c15_rst, c15_lp]
    fig10, ax = plt.subplots(figsize=(5.5, 3.45))
    fig10.subplots_adjust(left=0.14, right=0.97, bottom=0.22, top=0.87)
    style_bar_axes(ax, fontsize=8.0)
    xc = np.arange(len(cov_vals))
    ax.axhline(70.0, color="#374151", ls="--", lw=1.05, zorder=1, label="Theoretical target (70%)")
    bars_c = ax.bar(xc, cov_vals, width=0.50, color=C_MOD, edgecolor="#1e3a5f", lw=0.65, zorder=2)
    for b, val in zip(bars_c, cov_vals):
        inside = 65.5 <= val <= 71.5
        y_t = val - 6.8 if inside else val + 1.8
        col_t = "white" if inside else "#1e3a5f"
        ax.text(b.get_x() + b.get_width() / 2, y_t, f"{val:.1f}%", ha="center", va="bottom", fontsize=8.0, color=col_t)
    ax.set_xticks(xc, cov_labels, fontsize=7.9)
    ax.set_ylabel("Empirical p15–p85 coverage (%)", fontsize=8.8)
    ax.set_ylim(0.0, 95.0)
    ax.legend(loc="upper left", frameon=False, fontsize=8.0)
    ax.set_title("Hierarchical Monte Carlo (D2D + C2C) envelope validation", fontsize=9.0, pad=8)
    fig10.savefig(OUT_DIR / "p10_mc_coverage_with_15cells.png", dpi=300)
    plt.close(fig10)

    # =========================================================================
    # PAGE 12: Full 3x4 Twelve-Panel Unified Fit Grid (v6.0 + MC p15-p85)
    # =========================================================================
    print("[6/6] Rendering Page 12 (3x4 twelve-panel supplementary overview)...", flush=True)
    mc_bare = var_wrap.simulate_ensemble_loop(
        vs_1m, rv_1m, g0_1m, None, None, v_reset_prev=2.5, n_mc=48, include_d2d=False, seed=20261209
    )
    # Build deterministic median SET/RESET + MC band for Bare 1M
    panels_12 = [
        ("Held-out cycles · $V_G$ = 0.9 V", "iv41", 0.9),
        ("Unseen gate · $V_G$ = 1.0 V", "iv41", 1.0),
        ("Unseen gate · $V_G$ = 1.1 V", "iv41", 1.1),
        ("Held-out cycles · $V_G$ = 1.3 V", "iv41", 1.3),
        ("Unseen gate · $V_G$ = 1.4 V", "iv41", 1.4),
        ("Unseen gate · $V_G$ = 1.5 V", "iv41", 1.5),
        ("Bare 1M · held-out cycles", "bare", None),
        ("Device transfer · 222", "cell", "222"),
        ("Device transfer · 333", "cell", "333"),
        ("Device transfer · 422", "cell", "422"),
        ("Device transfer · 322", "cell", "322"),
        ("Device transfer · Array 311", "cell", "阵列_311"),
    ]
    fig12, axes12 = plt.subplots(3, 4, figsize=(13.2, 7.6))
    fig12.subplots_adjust(left=0.065, right=0.985, bottom=0.08, top=0.90, wspace=0.22, hspace=0.34)
    for idx_p, (ttl, kind, key) in enumerate(panels_12):
        ax = axes12[idx_p // 4, idx_p % 4]
        style_iv_box(ax, fontsize=7.2)
        if kind == "iv41":
            vs, vr, os_, or_, mc_ = iv41_plot_cache[key]
            plot_bipolar_iv(ax, vs, vr, os_, or_, mc_, lw_m=1.05, lw_p=1.15, show_bands=True, xlim=(-1.65, 5.15), ylim=(2e-12, 3e-4))
        elif kind == "cell":
            vs, vr, os_, or_, mc_ = cell_plot_cache[key]
            plot_bipolar_iv(ax, vs, vr, os_, or_, mc_, lw_m=1.05, lw_p=1.15, show_bands=True, xlim=(-1.80, 5.15), ylim=(2e-12, 3e-4))
        else:
            # Bare 1M
            aps_b, apr_b = int(vs_1m.argmax()), int(np.argmax(np.abs(rv_1m)))
            ms15, ms50, ms85 = np.quantile(obs_s_1m, [0.15, 0.50, 0.85], axis=0)
            mr15, mr50, mr85 = np.quantile(obs_r_1m, [0.15, 0.50, 0.85], axis=0)
            ps_m, pr_m = np.median(np.abs(ps_1m), axis=0), np.median(np.abs(pr_1m_on), axis=0)
            for is_ret, sl in [(False, slice(1, aps_b + 1)), (True, slice(aps_b, len(vs_1m)))]:
                id_ = np.arange(len(vs_1m))[sl]
                id_ = id_[vs_1m[id_] > 0.04]
                ls = "--" if is_ret else "-"
                ax.fill_between(vs_1m[id_], ms15[id_], ms85[id_], color=C_MEAS_SH, alpha=0.22, lw=0)
                ax.plot(vs_1m[id_], ms50[id_], color=C_MEAS, lw=1.05, ls=ls)
                ax.plot(vs_1m[id_], ps_m[id_], color=C_MOD, lw=1.15, ls=ls)
            vn_b = -np.abs(rv_1m)
            for is_ret, sl in [(False, slice(1, apr_b + 1)), (True, slice(apr_b, len(rv_1m) - 1))]:
                id_ = np.arange(len(rv_1m))[sl]
                id_ = id_[np.abs(vn_b[id_]) > 0.04]
                ls = "--" if is_ret else "-"
                ax.fill_between(vn_b[id_], mr15[id_], mr85[id_], color=C_MEAS_SH, alpha=0.22, lw=0)
                ax.fill_between(vn_b[id_], mc_bare["rst_p15"][id_], mc_bare["rst_p85"][id_], color=C_MOD_SH, alpha=0.18, lw=0)
                ax.plot(vn_b[id_], mr50[id_], color=C_MEAS, lw=1.05, ls=ls)
                ax.plot(vn_b[id_], pr_m[id_], color=C_MOD, lw=1.15, ls=ls)
            ax.set_yscale("log")
            ax.set_ylim(1e-11, 2e-2)
            ax.set_xlim(-2.6, 5.15)
        ax.set_title(ttl, fontsize=8.0, pad=4)
        ax.text(0.05, 0.87, "RESET", transform=ax.transAxes, fontsize=6.8, color="#475569")
        ax.text(0.82, 0.72, "SET", transform=ax.transAxes, fontsize=6.8, color="#475569")

    fig12.supylabel("Current magnitude, |I| (A)", fontsize=9.6, x=0.018)
    fig12.supxlabel("Applied voltage, $V_{\\mathrm{app}}$ (V)", fontsize=9.6, y=0.02)
    leg12 = [
        Line2D([], [], color=C_MEAS, lw=1.25, label="Measured (median)"),
        Patch(facecolor=C_MEAS_SH, alpha=0.30, label="Measured p15–p85"),
        Line2D([], [], color=C_MOD, lw=1.35, label="Model v6.0 (median)"),
        Patch(facecolor=C_MOD_SH, alpha=0.25, label="Model MC p15–p85"),
        Line2D([], [], color="#555555", lw=1.0, ls="-", label="Outward"),
        Line2D([], [], color="#555555", lw=1.0, ls="--", label="Return"),
    ]
    fig12.legend(handles=leg12, loc="upper center", bbox_to_anchor=(0.52, 0.975), ncol=6, frameon=False, fontsize=8.4, columnspacing=1.1)
    fig12.savefig(OUT_DIR / "p12_supp_12panel_v60_mc.png", dpi=300)
    plt.close(fig12)

    print(f"All 12 PPT drop-in figures generated in {time.time() - t0:.1f}s -> {OUT_DIR}", flush=True)


if __name__ == "__main__":
    main()
