"""Evaluate frozen UnifiedCompactV60 + HierarchicalVariabilityV60 across ALL 7 IV41 gates & ALL 15 array cells.

Strictly uses the frozen 12-parameter v6.0 checkpoint (calibrated ONLY on Bare 1M [:14] + 0.9V [:70] + 1.3V [:70]).
Evaluates 100% zero-shot across unseen IV41 gates (1.0, 1.1, 1.2, 1.4, 1.5 V) and all 15 array devices (2,152 pairs),
following the exact cohort parsing, screening, masking, and Monte Carlo coverage protocol of Iteration 2026-12-07-01.
Also generates 2 pure-result Nature/IEEE-style figures for direct drop-in to Page 8 / Page 10 of the PPT.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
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

from analysis import refit_iv41 as iv
from analysis.et_two_channel_model import StandaloneNMOS
from analysis.unified_compact_v44 import NMOS_GATE_OFFSET_V
from analysis.unified_compact_v50 import HierarchicalVariabilityConfig
from analysis.unified_compact_v60 import HierarchicalVariabilityV60, UnifiedCompactV60
from vulcan2d.transistor import load_reverse_lookup

DEFAULT_CACHE_DIR = Path(os.environ.get("VULCAN_IV41_CACHE", "/tmp/vulcan_iv41_cache"))
ITER15_DIR = REPO_ROOT / "docs/model-exploration/iterations/2026-12-09-01-去补丁化统一第一性原理紧凑模型v6.0"
ITER15_JSON = ITER15_DIR / "iteration_2026_12_09_01_results.json"
ITER14_JSON = REPO_ROOT / "docs/model-exploration/iterations/2026-12-07-01-B1500A实测驻留时间域统一动力学模型/iteration_2026_12_07_01_results.json"


def resolve_workbook(cli_workbook: str | None) -> Path:
    raw = cli_workbook or os.environ.get("VULCAN_FULL_WORKBOOK")
    if raw:
        p = Path(raw).expanduser()
        if p.exists():
            return p
        raise FileNotFoundError(f"Workbook not found: {p}")
    for candidate in (
        REPO_ROOT / "不同栅压_原始曲线数据.xlsx",
        REPO_ROOT.parent / "不同栅压_原始曲线数据.xlsx",
    ):
        if candidate.exists():
            return candidate
    raise FileNotFoundError(
        "Multi-gate & 15-cell workbook (`不同栅压_原始曲线数据.xlsx`) not found. "
        "Pass `--workbook /path/to/不同栅压_原始曲线数据.xlsx` or set `VULCAN_FULL_WORKBOOK`."
    )

C_MEAS = "#1f2937"
C_MEAS_SH = "#9ca3af"
C_MOD = "#2b5b84"
C_MOD_SH = "#4a7eb0"
C_RUST = "#b85d3b"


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
    ax.tick_params(direction="out", top=False, right=False, labelsize=8.2, colors="#222222")
    ax.grid(False)


def main(workbook: Path, cache_dir: Path):
    t0 = time.time()
    print(f"[1/4] Parsing/loading multi-gate & 15-cell workbook cache ({workbook.name})...", flush=True)
    idx = iv.origin_cache(workbook, cache_dir)
    print(f"  Cache ready in {time.time() - t0:.1f}s ({len(idx['names'])} sheets).", flush=True)

    res60 = json.loads(ITER15_JSON.read_text(encoding="utf-8"))
    res50 = json.loads(ITER14_JSON.read_text(encoding="utf-8"))
    mdl = UnifiedCompactV60.from_dict(res60["parameters"])
    var_wrap = HierarchicalVariabilityV60(mdl, HierarchicalVariabilityConfig(**res60["variability_config_task_separated"]))

    nmos = StandaloneNMOS.fit_fig2b(REPO_ROOT / "vulcan2d/data/fig2b_transistor_lookup.json")
    rev_lookup = load_reverse_lookup()
    vd = np.linspace(0.0, 2.0, 201)
    fwd_1t = lambda g, off=NMOS_GATE_OFFSET_V: nmos.monotone_table(g, scale=1.0, offset_v=off, vmax=6.0)
    rev_1t = lambda g: (vd, np.array([rev_lookup.current(float(v), float(g)) for v in vd]))

    # ---- 2. All 7 IV41 Gates (0.9..1.5 V, held-out splits matching Iteration 2026-12-07-01) ----
    print("[2/4] Evaluating frozen v6.0 on all 7 IV41 gates (0.9-1.5 V, held-out splits)...", flush=True)
    gates_7 = (0.9, 1.0, 1.1, 1.2, 1.3, 1.4, 1.5)
    iv41_results = {}
    m_set_sq, m_set_pts = 0.0, 0
    m_rst_sq, m_rst_pts = 0.0, 0
    for g in gates_7:
        sheet = round((g - 0.9) * 10) + 5
        coh, _ = iv.load_cohort(idx, cache_dir, sheet, g)
        sr_all, rr_all = coh["SET"], coh["RESET"]
        n_min = min(len(sr_all), len(rr_all))
        sr_all, rr_all = sr_all[:n_min], rr_all[:n_min]
        cut = int(0.7 * n_min) if g <= 1.3 else 0
        sr, rr = sr_all[cut:], rr_all[cut:]
        vs, vr = sr[0].voltage, rr[0].voltage
        fc, rc = fwd_1t(g), rev_1t(g)
        i05 = np.array([read_i_at(s.voltage, s.current, 0.50, "outward") for s in sr])
        obs_s = np.abs(np.stack([s.current for s in sr]))
        obs_r = np.abs(np.stack([r.current for r in rr]))
        msk_s = np.stack([s.masks["use_unclamped"] for s in sr]) & (vs > 0.55)
        msk_r = np.stack([r.masks["use_unclamped"] for r in rr]) & (np.abs(vr) > 0.05)
        apr = int(np.argmax(np.abs(vr)))
        out_r = np.arange(len(vr)) <= apr

        g0 = mdl.invert_read_to_g0(0.50, i05, fc, lam=float(mdl.prior_lambda(1.5)))
        ps, _, _, ge, _, _ = mdl.simulate_set(vs, g0, nmos, g, 1.5, step=0.0125, v_anchor_outward=0.50)
        pr, _, _ = mdl.simulate_reset(vr, ge, rc, fwd_1t_curve=fc, step=0.005, g_hrs_floor=0.90 * g0, lam0_entry=mdl.last_set_end_lambda)
        ps_a, pr_a = np.abs(ps), np.abs(pr)

        m_set_sq += float(np.sum((np.log10(np.maximum(ps_a[msk_s], 1e-18)) - np.log10(obs_s[msk_s])) ** 2))
        m_set_pts += int(msk_s.sum())
        m_rst_sq += float(np.sum((np.log10(np.maximum(pr_a[msk_r], 1e-18)) - np.log10(obs_r[msk_r])) ** 2))
        m_rst_pts += int(msk_r.sum())

        iv41_results[f"{g:.1f}"] = {
            "n_heldout_pairs": len(sr),
            "unseen_gate": g not in (0.9, 1.3),
            "SET_RMSE_decade": rmse(ps_a, obs_s, msk_s),
            "RESET_auto_full_RMSE_decade": rmse(pr_a, obs_r, msk_r),
            "RESET_auto_outward_RMSE_decade": rmse(pr_a, obs_r, msk_r & out_r),
            "RESET_auto_return_RMSE_decade": rmse(pr_a, obs_r, msk_r & ~out_r),
            "G_end_median_uS": float(np.median(ge) * 1e6),
        }
        print(
            f"  IV41 {g:.1f}V ({len(sr):3d} pairs, {'UNSEEN' if g not in (0.9,1.3) else 'HO    '}): "
            f"SET={iv41_results[f'{g:.1f}']['SET_RMSE_decade']:.3f} | "
            f"RST_auto={iv41_results[f'{g:.1f}']['RESET_auto_full_RMSE_decade']:.3f} "
            f"(out={iv41_results[f'{g:.1f}']['RESET_auto_outward_RMSE_decade']:.3f}, ret={iv41_results[f'{g:.1f}']['RESET_auto_return_RMSE_decade']:.3f})",
            flush=True,
        )
    merged_7_set = float(np.sqrt(m_set_sq / m_set_pts))
    merged_7_rst = float(np.sqrt(m_rst_sq / m_rst_pts))
    print(f"  => 7-Gate Merged Held-Out: SET = {merged_7_set:.3f} dec | Closed-Loop RESET = {merged_7_rst:.3f} dec", flush=True)

    # ---- 3. All 15 Cross-Device Array Cells (100% Zero-Shot!) ----
    print("[3/4] Evaluating frozen v6.0 100% zero-shot across ALL 15 array devices (2,152 pairs)...", flush=True)
    fc_11, rc_11 = fwd_1t(1.1), rev_1t(1.1)
    cross_records = {}
    plot_cache = {}
    set_list, rst_list, rst_out_list, loop_list = [], [], [], []
    rst_cal_list, loop_cal_list = [], []
    c2c_cov_list, hier_cov_rst_list, hier_cov_loop_list, c2c_bw_err_list = [], [], [], []

    for idx_sh, sheet in enumerate(range(14, 29)):
        coh, _ = iv.load_cohort(idx, cache_dir, sheet, 1.1)
        lab = idx["names"][sheet - 1].split("_", 1)[1]
        s_rows, r_rows = coh["SET"], coh["RESET"]
        n_pair = min(len(s_rows), len(r_rows))
        v_s, v_r = s_rows[0].voltage, r_rows[0].voltage
        rev_pk = float(np.max(np.abs(v_r)))

        init_all = np.array([read_i_at(r.voltage, r.current, 0.50, "outward") for r in s_rows])
        g0_all = mdl.invert_read_to_g0(0.50, init_all, fc_11, lam=float(mdl.prior_lambda(rev_pk)))
        ps_all, _, _, _, _, _ = mdl.simulate_set(v_s, g0_all, nmos, 1.1, rev_pk, step=0.0125, v_anchor_outward=0.50)

        meas_s_all = np.stack([np.abs(r.current) for r in s_rows])
        msk_s_gt055 = np.stack([r.masks["use_unclamped"] for r in s_rows]) & (v_s > 0.55)

        meas_s_p = meas_s_all[:n_pair]
        meas_r_p = np.stack([np.abs(r.current) for r in r_rows[:n_pair]])
        msk_s_loop = np.stack([r.masks["use_unclamped"] for r in s_rows[:n_pair]]) & (v_s > 0.05)
        msk_r_loop = np.stack([r.masks["use_unclamped"] for r in r_rows[:n_pair]]) & (np.abs(v_r) > 0.05)
        ap_vs, ap_vr = int(v_s.argmax()), int(np.argmax(np.abs(v_r)))
        out_vr = np.arange(len(v_r)) <= ap_vr

        v_loop_c = np.r_[v_s, v_r[1:]]
        cur_lp, _, _, _, _ = mdl.integrate_waveform(v_loop_c, g0_all[:n_pair], fc_11, rc_11, v_reset_prev=rev_pk, step=0.0125)
        ps_p = np.abs(cur_lp[:, : len(v_s)])
        pr_p = np.abs(np.c_[cur_lp[:, len(v_s) - 1], cur_lp[:, len(v_s) :]])

        # Optional single-point +5V 1T threshold calibration task (same protocol as v5.0)
        i_apex_med = float(np.median(meas_s_p[:, ap_vs]))
        dv_th = mdl.fit_cell_gate_offset(i_apex_med, nmos, 1.1, v_apex=float(v_s.max()))
        fc_c = fwd_1t(1.1, off=NMOS_GATE_OFFSET_V + dv_th)
        rc_c = rev_1t(float(np.clip(1.1 + dv_th, 0.85, 1.55)))
        g0_cal = mdl.invert_read_to_g0(0.50, init_all[:n_pair], fc_c, lam=float(mdl.prior_lambda(rev_pk)))
        cur_cal, _, _, _, _ = mdl.integrate_waveform(v_loop_c, g0_cal, fc_c, rc_c, v_reset_prev=rev_pk, step=0.0125)
        ps_cal = np.abs(cur_cal[:, : len(v_s)])
        pr_cal = np.abs(np.c_[cur_cal[:, len(v_s) - 1], cur_cal[:, len(v_s) :]])

        # Fixed-seed N=64 C2C & D2D+C2C Monte Carlo
        mc_c2c = var_wrap.simulate_ensemble_loop(
            v_s, v_r, g0_all[:n_pair], nmos, 1.1, rev_1t_fn=rev_1t, v_reset_prev=rev_pk, n_mc=64, include_d2d=False, seed=20261209 + idx_sh
        )
        mc_hier = var_wrap.simulate_ensemble_loop(
            v_s, v_r, g0_all[:n_pair], nmos, 1.1, rev_1t_fn=rev_1t, v_reset_prev=rev_pk, n_mc=64, include_d2d=True, seed=20261309 + idx_sh
        )

        mr_q15, mr_q85 = np.quantile(meas_r_p, [0.15, 0.85], axis=0)
        v_mid_m = np.abs(v_r) >= 0.20
        bw_meas = float(np.median(np.log10(np.maximum(mr_q85[v_mid_m], 1e-18) / np.maximum(mr_q15[v_mid_m], 1e-18))))
        bw_c2c = float(np.median(np.log10(np.maximum(mc_c2c["rst_p85"][v_mid_m], 1e-18) / np.maximum(mc_c2c["rst_p15"][v_mid_m], 1e-18))))
        cov_r_c2c = float(np.mean(((meas_r_p >= mc_c2c["rst_p15"][None, :]) & (meas_r_p <= mc_c2c["rst_p85"][None, :]))[msk_r_loop]) * 100.0)
        in_r_h = (meas_r_p >= mc_hier["rst_p15"][None, :]) & (meas_r_p <= mc_hier["rst_p85"][None, :])
        in_s_h = (meas_s_p >= mc_hier["set_p15"][None, :] * 0.85) & (meas_s_p <= mc_hier["set_p85"][None, :] * 1.15)
        cov_r_h = float(np.mean(in_r_h[msk_r_loop]) * 100.0)
        cov_lp_h = float((in_s_h[msk_s_loop].sum() + in_r_h[msk_r_loop].sum()) / (msk_s_loop.sum() + msk_r_loop.sum()) * 100.0)

        def _lp_rmse(ps_x, pr_x):
            sq_s = float(np.sum(np.log10(np.maximum(ps_x[msk_s_loop], 1e-18) / np.maximum(meas_s_p[msk_s_loop], 1e-18)) ** 2))
            sq_r = float(np.sum(np.log10(np.maximum(pr_x[msk_r_loop], 1e-18) / np.maximum(meas_r_p[msk_r_loop], 1e-18)) ** 2))
            return float(np.sqrt((sq_s + sq_r) / (msk_s_loop.sum() + msk_r_loop.sum())))

        r_set = rmse(ps_all, meas_s_all, msk_s_gt055)
        r_rst = rmse(pr_p, meas_r_p, msk_r_loop)
        r_rst_o = rmse(pr_p, meas_r_p, msk_r_loop & out_vr)
        r_lp = _lp_rmse(ps_p, pr_p)
        r_rst_c = rmse(pr_cal, meas_r_p, msk_r_loop)
        r_lp_c = _lp_rmse(ps_cal, pr_cal)

        set_list.append(r_set)
        rst_list.append(r_rst)
        rst_out_list.append(r_rst_o)
        loop_list.append(r_lp)
        rst_cal_list.append(r_rst_c)
        loop_cal_list.append(r_lp_c)
        c2c_cov_list.append(cov_r_c2c)
        hier_cov_rst_list.append(cov_r_h)
        hier_cov_loop_list.append(cov_lp_h)
        c2c_bw_err_list.append(abs(bw_c2c - bw_meas))

        cross_records[lab] = {
            "scans": len(s_rows),
            "paired_loops": n_pair,
            "SET_zero_shot_RMSE": r_set,
            "RESET_zero_shot_RMSE": r_rst,
            "RESET_zero_shot_outward_RMSE": r_rst_o,
            "Full_loop_zero_shot_RMSE": r_lp,
            "RESET_1t_calibrated_RMSE": r_rst_c,
            "Full_loop_1t_calibrated_RMSE": r_lp_c,
            "MC_c2c_RESET_coverage_pct": cov_r_c2c,
            "MC_d2d_c2c_RESET_coverage_pct": cov_r_h,
            "MC_d2d_c2c_Full_loop_coverage_pct": cov_lp_h,
            "MC_c2c_bandwidth_err_decade": abs(bw_c2c - bw_meas),
        }
        print(
            f"  Cell {lab:8s} ({n_pair:3d} pairs): SET={r_set:.3f} | RST={r_rst:.3f} (out={r_rst_o:.3f}) | "
            f"Loop={r_lp:.3f} (1T-cal={r_lp_c:.3f}) | MC D2D+C2C RST cov={cov_r_h:5.1f}%, Loop cov={cov_lp_h:5.1f}%",
            flush=True,
        )
        if lab in ("111", "322", "422"):
            plot_cache[lab] = (v_s, v_r, meas_s_p, meas_r_p, mc_c2c, mc_hier, r_lp, cov_r_h)

    summary_15 = {
        "n_devices": 15,
        "total_paired_loops": int(sum(d["paired_loops"] for d in cross_records.values())),
        "median_SET_zero_shot_RMSE": float(np.median(set_list)),
        "median_RESET_zero_shot_RMSE": float(np.median(rst_list)),
        "median_RESET_zero_shot_outward_RMSE": float(np.median(rst_out_list)),
        "median_Full_loop_zero_shot_RMSE": float(np.median(loop_list)),
        "median_RESET_1t_calibrated_RMSE": float(np.median(rst_cal_list)),
        "median_Full_loop_1t_calibrated_RMSE": float(np.median(loop_cal_list)),
        "median_MC_c2c_RESET_coverage_pct": float(np.median(c2c_cov_list)),
        "median_MC_d2d_c2c_RESET_coverage_pct": float(np.median(hier_cov_rst_list)),
        "median_MC_d2d_c2c_Full_loop_coverage_pct": float(np.median(hier_cov_loop_list)),
        "median_MC_c2c_bandwidth_err_decade": float(np.median(c2c_bw_err_list)),
    }
    print("\n=== 15-CELL ZERO-SHOT SUMMARY (v6.0 Frozen 12p) ===", flush=True)
    print(json.dumps(summary_15, indent=2), flush=True)

    payload = {
        "protocol": "Frozen UnifiedCompactV60 (calibrated strictly on Bare 1M [:14], 0.9 V [:70], 1.3 V [:70]) evaluated blind across all 7 IV41 gates and 100% zero-shot across all 15 array devices.",
        "iv41_7gates_heldout": iv41_results,
        "iv41_7gates_merged_SET_RMSE": merged_7_set,
        "iv41_7gates_merged_RESET_auto_RMSE": merged_7_rst,
        "cross_cell_15_summary": summary_15,
        "cross_cell_15_per_device": cross_records,
        "runtime_seconds": float(time.time() - t0),
    }
    out_json = ITER15_DIR / "v60_full_7gate_and_15cell_replay.json"
    out_json.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    # ---- 4. Render 2 Pure-Result Nature/IEEE PPT Figures for Page 8 / Page 10 ----
    render_figures(cross_records, summary_15, plot_cache)
    print(f"Done in {time.time() - t0:.1f}s -> {out_json}", flush=True)


def render_figures(cross_records, summary_15, plot_cache):
    print("[4/4] Rendering 2 Nature/IEEE-style cross-device transfer figures...", flush=True)
    out_fig_dir = ITER15_DIR / "final_ppt_figures"
    out_fig_dir.mkdir(parents=True, exist_ok=True)

    # Figure A: Direct upgrade of Page 8 right panel (15 devices Full loop / SET / RESET, sorted by Full loop)
    order = sorted(cross_records.keys(), key=lambda k: cross_records[k]["Full_loop_zero_shot_RMSE"])
    x = np.arange(len(order))
    lp_v = [cross_records[k]["Full_loop_zero_shot_RMSE"] for k in order]
    st_v = [cross_records[k]["SET_zero_shot_RMSE"] for k in order]
    rs_v = [cross_records[k]["RESET_zero_shot_RMSE"] for k in order]
    disp_names = [k.replace("阵列_", "A") for k in order]

    fig_a, ax = plt.subplots(figsize=(6.4, 3.65))
    fig_a.subplots_adjust(left=0.11, right=0.98, bottom=0.22, top=0.84)
    style_bar_axes(ax)
    ax.bar(x, lp_v, width=0.55, color="#cbd5e1", edgecolor="#64748b", lw=0.6, label="Full loop")
    ax.scatter(x, st_v, color=C_MOD, s=24, zorder=4, label="SET")
    ax.scatter(x, rs_v, color=C_RUST, marker="D", s=20, zorder=4, label="RESET")
    ax.axhline(summary_15["median_Full_loop_zero_shot_RMSE"], color="#334155", ls="--", lw=1.0, zorder=2)

    # Clean stacked median summary in top-left open white area (zero overlap with bars/markers)
    ax.text(0.05, 1.33, f"RESET median = {summary_15['median_RESET_zero_shot_RMSE']:.3f} dec", fontsize=8.0, color=C_RUST)
    ax.text(0.05, 1.21, f"Full-loop median = {summary_15['median_Full_loop_zero_shot_RMSE']:.3f} dec", fontsize=8.0, color="#1e293b")
    ax.text(0.05, 1.09, f"SET median = {summary_15['median_SET_zero_shot_RMSE']:.3f} dec", fontsize=8.0, color=C_MOD)

    ax.set_xticks(x, disp_names, rotation=45, ha="right", fontsize=7.8)
    ax.set_ylabel("Log-current RMSE (decade)", fontsize=9.0)
    ax.set_xlabel("Array device ID (15 devices, 2,152 pairs)", fontsize=8.8)
    ax.set_ylim(0.0, max(max(rs_v) * 1.18, 1.45))
    ax.set_title("Zero-shot cross-device transfer across 15 array cells", fontsize=9.4, pad=18)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.12), ncol=3, frameon=False, fontsize=8.2)
    fa = out_fig_dir / "final_04_15cell_cross_device_stats.png"
    fig_a.savefig(fa, dpi=300)
    plt.close(fig_a)

    # Figure B: 1x3 Representative Cross-Device Transfer Loops (111, 322 [exact median], 422) with MC p15-p85
    rep_cells = ("111", "322", "422")
    fig_b, axes_b = plt.subplots(1, 3, figsize=(11.4, 3.35))
    fig_b.subplots_adjust(left=0.065, right=0.99, bottom=0.17, top=0.80, wspace=0.25)
    for ax, lab in zip(axes_b, rep_cells):
        style_iv_box(ax)
        v_s, v_r, ms_p, mr_p, mc_c, mc_h, r_lp, cov_h = plot_cache[lab]
        aps, apr = int(v_s.argmax()), int(np.argmax(np.abs(v_r)))
        ms15, ms50, ms85 = np.quantile(ms_p, [0.15, 0.50, 0.85], axis=0)
        mr15, mr50, mr85 = np.quantile(mr_p, [0.15, 0.50, 0.85], axis=0)
        for is_ret, sl in [(False, slice(1, aps + 1)), (True, slice(aps, len(v_s) - 1))]:
            idx_s = np.arange(len(v_s))[sl]
            idx_s = idx_s[v_s[idx_s] > 0.03]
            ls = "--" if is_ret else "-"
            ax.fill_between(v_s[idx_s], ms15[idx_s], ms85[idx_s], color=C_MEAS_SH, alpha=0.22, lw=0)
            ax.fill_between(v_s[idx_s], mc_h["set_p15"][idx_s], mc_h["set_p85"][idx_s], color=C_MOD_SH, alpha=0.18, lw=0)
            ax.plot(v_s[idx_s], ms50[idx_s], color=C_MEAS, lw=1.25, ls=ls)
            ax.plot(v_s[idx_s], mc_c["set_p50"][idx_s], color=C_MOD, lw=1.35, ls=ls)
        vn = -np.abs(v_r)
        for is_ret, sl in [(False, slice(1, apr + 1)), (True, slice(apr, len(v_r) - 1))]:
            idx_r = np.arange(len(v_r))[sl]
            idx_r = idx_r[np.abs(vn[idx_r]) > 0.03]
            ls = "--" if is_ret else "-"
            ax.fill_between(vn[idx_r], mr15[idx_r], mr85[idx_r], color=C_MEAS_SH, alpha=0.22, lw=0)
            ax.fill_between(vn[idx_r], mc_h["rst_p15"][idx_r], mc_h["rst_p85"][idx_r], color=C_MOD_SH, alpha=0.18, lw=0)
            ax.plot(vn[idx_r], mr50[idx_r], color=C_MEAS, lw=1.25, ls=ls)
            ax.plot(vn[idx_r], mc_c["rst_p50"][idx_r], color=C_MOD, lw=1.35, ls=ls)
        ax.set_yscale("log")
        ax.set_ylim(2e-12, 2.5e-4)
        ax.set_xlim(-1.80, 5.15)
        ax.set_xlabel("Applied voltage, $V_{\\mathrm{app}}$ (V)", fontsize=9.0)
        if lab == rep_cells[0]:
            ax.set_ylabel("Current magnitude, |I| (A)", fontsize=9.0)
        tag = " (median cell)" if lab == "322" else ""
        ax.set_title(f"Zero-shot · Array device {lab}{tag}", fontsize=9.0, pad=6)
        ax.text(0.96, 0.06, f"Full loop {r_lp:.3f} dec\nRESET cov. {cov_h:.1f}%", transform=ax.transAxes, ha="right", va="bottom", fontsize=7.7, color="#333333")

    leg_b = [
        Line2D([], [], color=C_MEAS, lw=1.35, label="Measured (median)"),
        Patch(facecolor=C_MEAS_SH, alpha=0.30, label="Measured p15–p85"),
        Line2D([], [], color=C_MOD, lw=1.45, label="Model (median)"),
        Patch(facecolor=C_MOD_SH, alpha=0.25, label="Model MC p15–p85"),
        Line2D([], [], color="#555555", lw=1.1, ls="-", label="Outward"),
        Line2D([], [], color="#555555", lw=1.1, ls="--", label="Return"),
    ]
    fig_b.legend(handles=leg_b, loc="upper center", bbox_to_anchor=(0.52, 0.985), ncol=6, frameon=False, fontsize=8.3, columnspacing=1.1)
    fb = out_fig_dir / "final_05_15cell_representative_loops.png"
    fig_b.savefig(fb, dpi=300)
    plt.close(fig_b)


def replot_only(workbook: Path, cache_dir: Path):
    payload = json.loads((ITER15_DIR / "v60_full_7gate_and_15cell_replay.json").read_text(encoding="utf-8"))
    idx = iv.origin_cache(workbook, cache_dir)
    res60 = json.loads(ITER15_JSON.read_text(encoding="utf-8"))
    mdl = UnifiedCompactV60.from_dict(res60["parameters"])
    var_wrap = HierarchicalVariabilityV60(mdl, HierarchicalVariabilityConfig(**res60["variability_config_task_separated"]))
    nmos = StandaloneNMOS.fit_fig2b(REPO_ROOT / "vulcan2d/data/fig2b_transistor_lookup.json")
    rev_lookup = load_reverse_lookup()
    vd = np.linspace(0.0, 2.0, 201)
    fwd_1t = lambda g, off=NMOS_GATE_OFFSET_V: nmos.monotone_table(g, scale=1.0, offset_v=off, vmax=6.0)
    rev_1t = lambda g: (vd, np.array([rev_lookup.current(float(v), float(g)) for v in vd]))
    fc_11 = fwd_1t(1.1)

    plot_cache = {}
    for idx_sh, sheet in enumerate(range(14, 29)):
        lab = idx["names"][sheet - 1].split("_", 1)[1]
        if lab not in ("111", "322", "422"):
            continue
        coh, _ = iv.load_cohort(idx, cache_dir, sheet, 1.1)
        s_rows, r_rows = coh["SET"], coh["RESET"]
        n_pair = min(len(s_rows), len(r_rows))
        v_s, v_r = s_rows[0].voltage, r_rows[0].voltage
        rev_pk = float(np.max(np.abs(v_r)))
        init_all = np.array([read_i_at(r.voltage, r.current, 0.50, "outward") for r in s_rows[:n_pair]])
        g0_p = mdl.invert_read_to_g0(0.50, init_all, fc_11, lam=float(mdl.prior_lambda(rev_pk)))
        meas_s_p = np.stack([np.abs(r.current) for r in s_rows[:n_pair]])
        meas_r_p = np.stack([np.abs(r.current) for r in r_rows[:n_pair]])
        mc_c2c = var_wrap.simulate_ensemble_loop(
            v_s, v_r, g0_p, nmos, 1.1, rev_1t_fn=rev_1t, v_reset_prev=rev_pk, n_mc=64, include_d2d=False, seed=20261209 + idx_sh
        )
        mc_hier = var_wrap.simulate_ensemble_loop(
            v_s, v_r, g0_p, nmos, 1.1, rev_1t_fn=rev_1t, v_reset_prev=rev_pk, n_mc=64, include_d2d=True, seed=20261309 + idx_sh
        )
        rec = payload["cross_cell_15_per_device"][lab]
        plot_cache[lab] = (v_s, v_r, meas_s_p, meas_r_p, mc_c2c, mc_hier, rec["Full_loop_zero_shot_RMSE"], rec["MC_d2d_c2c_RESET_coverage_pct"])
    render_figures(payload["cross_cell_15_per_device"], payload["cross_cell_15_summary"], plot_cache)
    print("Replot complete!", flush=True)


def parse_args():
    ap = argparse.ArgumentParser(description="Evaluate frozen v6.0 across 7 IV41 gates and 15 array devices.")
    ap.add_argument("--workbook", type=str, default=None, help="Path to 不同栅压_原始曲线数据.xlsx (or set VULCAN_FULL_WORKBOOK).")
    ap.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR, help="Directory for parsed .npz sheet cache.")
    ap.add_argument("--replot-only", action="store_true", help="Re-render final_04/05 using saved JSON and cached .npz.")
    return ap.parse_args()


if __name__ == "__main__":
    args = parse_args()
    wb = resolve_workbook(args.workbook)
    if args.replot_only:
        replot_only(wb, args.cache_dir)
    else:
        main(wb, args.cache_dir)
