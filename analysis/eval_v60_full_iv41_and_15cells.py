"""Retrospective frozen v6.0 replay for IV41 and the 15 array sheets.

Read-conditioned per-cycle scores on screened Origin IDs. The independently
selected Fig. 2c branches cannot be used for within-cycle validation.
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
from analysis.origin_pairing import interval_metrics, pair_origin_cycles, rmse, scoring_mask
from analysis.et_two_channel_model import StandaloneNMOS
from analysis.unified_compact_v44 import NMOS_GATE_OFFSET_V
from analysis.unified_compact_v50 import HierarchicalVariabilityConfig
from analysis.unified_compact_v60 import HierarchicalVariabilityV60, UnifiedCompactV60
from vulcan2d.transistor import load_reverse_lookup

DEFAULT_CACHE_DIR = Path(os.environ.get("VULCAN_IV41_CACHE", "/tmp/vulcan_iv41_cache"))
ITER15_DIR = REPO_ROOT / "docs/model-exploration/iterations/2026-12-09-01-去补丁化统一第一性原理紧凑模型v6.0"
ITER15_JSON = ITER15_DIR / "iteration_2026_12_09_01_results.json"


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
        REPO_ROOT.parent / "VULCAN-2D-项目归档/2026-11-25/不同栅压_原始曲线数据.xlsx",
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


def simulate_paired(mdl, nmos, gate, vs, vr, i05, fwd_1t, rev_1t, delta_v=0.0):
    """Anchor on this cycle's SET read and pass its predicted G and lambda to RESET."""
    peak = float(np.max(np.abs(vr)))
    off = NMOS_GATE_OFFSET_V + delta_v
    fc = fwd_1t(gate, off)
    rc = rev_1t(float(np.clip(gate + delta_v, 0.85, 1.55)))
    g0 = mdl.invert_read_to_g0(0.50, i05, fc, lam=float(mdl.prior_lambda(peak)))
    ps, _, _, ge, _, _ = mdl.simulate_set(
        vs, g0, nmos, gate, peak, step=0.0125, v_anchor_outward=0.50, gate_offset_v=off,
    )
    pr, _, _ = mdl.simulate_reset(
        vr, ge, rc, fwd_1t_curve=fc, step=0.005,
        g_hrs_floor=0.90 * g0, lam0_entry=mdl.last_set_end_lambda,
    )
    return ps, pr, ge, g0


def interval_summary(mc, observed, masks):
    by_phase = {}
    for phase, prefix in (("SET", "set"), ("RESET", "rst")):
        by_phase[phase] = interval_metrics(
            observed[phase], mc[prefix + "_p15"], mc[prefix + "_p85"], masks[phase],
        )
    s, r = by_phase["SET"], by_phase["RESET"]
    total = s["points"] + r["points"]
    by_phase["Full_loop"] = {
        "points": total,
        "hits": s["hits"] + r["hits"],
        "coverage_pct": 100.0 * (s["hits"] + r["hits"]) / total,
        **{key: (s[key] * s["points"] + r[key] * r["points"]) / total
           for key in ("mean_width_decade", "interval_score_decade")},
    }
    return by_phase


def branch_scores(ps, pr, observed, masks, vr):
    out = np.arange(len(vr)) <= int(np.argmax(np.abs(vr)))
    ns, nr = (int(masks[k].sum()) for k in ("SET", "RESET"))
    s = rmse(ps, observed["SET"], masks["SET"])
    r = rmse(pr, observed["RESET"], masks["RESET"])
    return {
        "SET_RMSE_decade": s, "RESET_auto_full_RMSE_decade": r,
        "RESET_auto_outward_RMSE_decade": rmse(pr, observed["RESET"], masks["RESET"] & out),
        "RESET_auto_return_RMSE_decade": rmse(pr, observed["RESET"], masks["RESET"] & ~out),
        "Full_loop_RMSE_decade": float(np.sqrt((ns*s*s + nr*r*r) / (ns+nr))),
        "SET_points": ns, "RESET_points": nr,
    }


def main(workbook: Path, cache_dir: Path, output_dir: Path, *, replot_only=False):
    t0 = time.time()
    if output_dir.resolve() == ITER15_DIR.resolve():
        raise ValueError("Choose a new output directory to preserve the archived replay")
    output_dir.mkdir(parents=True, exist_ok=True)
    out_json = output_dir / "v60_full_7gate_and_15cell_replay.json"
    print(f"Loading Origin scans ({workbook.name})...", flush=True)
    idx = iv.origin_cache(workbook, cache_dir)
    sources = {
        "workbook": iv.sha_file(workbook), "checkpoint": iv.sha_file(ITER15_JSON),
        **{f: iv.sha_file(REPO_ROOT / f) for f in (
            "analysis/eval_v60_full_iv41_and_15cells.py", "analysis/origin_pairing.py",
            "analysis/refit_iv41.py", "analysis/unified_compact_v60.py",
            "vulcan2d/data/fig2b_transistor_lookup.json", "vulcan2d/data/bookoutput2_reverse_transistor_lookup.json",
        )},
    }
    if replot_only:
        payload = json.loads(out_json.read_text(encoding="utf-8"))
        if payload.get("source_sha256") != sources:
            raise ValueError("Cannot replot a replay with different inputs, pairing or scoring")
    res60 = json.loads(ITER15_JSON.read_text(encoding="utf-8"))
    mdl = UnifiedCompactV60.from_dict(res60["parameters"])
    var_wrap = HierarchicalVariabilityV60(mdl, HierarchicalVariabilityConfig(**res60["variability_config_task_separated"]))
    nmos = StandaloneNMOS.fit_fig2b(REPO_ROOT / "vulcan2d/data/fig2b_transistor_lookup.json")
    rev_lookup = load_reverse_lookup()
    vd = np.linspace(0.0, 2.0, 201)

    def fwd_1t(g, off):
        return nmos.monotone_table(g, scale=1.0, offset_v=off, vmax=6.0)

    def rev_1t(g):
        return vd, np.array([rev_lookup.current(float(v), float(g)) for v in vd])

    iv41_results, cross_records, plot_cache, pairing = {}, {}, {}, {}
    for sheet in (*range(5, 12), *range(14, 29)):
        array = sheet >= 14
        name = idx["names"][sheet - 1]
        lab = name.split("_", 1)[1]
        if replot_only and (not array or lab not in ("111", "322", "422")):
            continue
        g = 1.1 if array else round(0.9 + (sheet - 5) / 10, 1)
        cohort, rejected = iv.load_cohort(idx, cache_dir, sheet, g)
        pairs = pair_origin_cycles(idx, sheet, g, cohort)
        # Keep the frozen acquisition boundary, even if a scan is later excluded.
        cut = 70 if not array and g <= 1.3 else 0
        start = int(np.searchsorted(pairs.ids, cut, side="right"))
        sr, rr = pairs.sets[start:], pairs.resets[start:]
        if not sr:
            raise ValueError(f"No paired scans after cycle {cut} in {name}")
        pairing[name] = {**pairs.report(), "rejections": rejected, "score_after_cycle": cut}
        vs, vr = sr[0].voltage, rr[0].voltage
        i05 = np.array([read_i_at(s.voltage, s.current, 0.50) for s in sr])
        observed = {k: np.abs(np.stack([s.current for s in rows])) for k, rows in (("SET", sr), ("RESET", rr))}
        masks = {"SET": scoring_mask(sr, "SET"), "RESET": scoring_mask(rr, "RESET")}
        ps, pr, ge, g0 = simulate_paired(mdl, nmos, g, vs, vr, i05, fwd_1t, rev_1t)
        scores = branch_scores(ps, pr, observed, masks, vr)
        print(f"{name} ({len(sr)} pairs) SET={scores['SET_RMSE_decade']:.4f} "
              f"RESET={scores['RESET_auto_full_RMSE_decade']:.4f} "
              f"loop={scores['Full_loop_RMSE_decade']:.4f}", flush=True)

        if not array:
            iv41_results[f"{g:.1f}"] = {
                "n_heldout_pairs": len(sr), "outside_core_fit_gates": g not in (0.9, 1.3),
                "G_end_median_uS": float(np.median(ge) * 1e6), **scores,
            }
            continue

        # Two different target populations. Both ensembles resample this device's
        # initial reads. No identification of an MC trajectory with a measured ID.
        def ensemble(d2d):
            return var_wrap.simulate_ensemble_loop(
                vs, vr, g0, nmos, g, rev_1t_fn=rev_1t, v_reset_prev=float(np.max(np.abs(vr))),
                n_mc=64, include_d2d=d2d, seed=(20261309 if d2d else 20261209) + sheet - 14,
            )

        mc_hier = ensemble(True)
        hier = interval_summary(mc_hier, observed, masks)
        if lab in ("111", "322", "422"):
            plot_cache[lab] = (vs, vr, observed["SET"], observed["RESET"], mc_hier,
                               scores["Full_loop_RMSE_decade"], hier["RESET"]["coverage_pct"])
        if replot_only:
            continue
        mc_c2c = ensemble(False)
        c2c = interval_summary(mc_c2c, observed, masks)

        # Diagnostic only. This uses the median apex of the evaluated cycles.
        peak_i = float(np.median(observed["SET"][:, int(vs.argmax())]))
        delta = mdl.fit_cell_gate_offset(peak_i, nmos, g, v_apex=float(vs.max()))
        pc_s, pc_r, _, _ = simulate_paired(mdl, nmos, g, vs, vr, i05, fwd_1t, rev_1t, delta)
        calibrated = branch_scores(pc_s, pc_r, observed, masks, vr)
        cross_records[lab] = {
            "scans": len(cohort["SET"]), "paired_loops": len(sr), **scores,
            "RESET_1t_calibrated_RMSE": calibrated["RESET_auto_full_RMSE_decade"],
            "Full_loop_1t_calibrated_RMSE": calibrated["Full_loop_RMSE_decade"],
            "diagnostic_gate_offset_V": delta,
            "MC_c2c": c2c, "MC_d2d_c2c": hier,
        }

    if replot_only:
        render_figures(payload["cross_cell_15_per_device"], payload["cross_cell_15_summary"], plot_cache, output_dir)
        return

    def pooled(key, points):
        values = list(iv41_results.values())
        return float(np.sqrt(np.average([v[key]**2 for v in values], weights=[v[points] for v in values])))

    devices = list(cross_records.values())
    summary_15 = {
        "n_devices": len(devices),
        "total_paired_loops": sum(d["paired_loops"] for d in devices),
        **{"median_" + key: float(np.median([d[key] for d in devices])) for key in (
            "SET_RMSE_decade", "RESET_auto_full_RMSE_decade", "RESET_auto_outward_RMSE_decade",
            "RESET_auto_return_RMSE_decade", "Full_loop_RMSE_decade",
            "RESET_1t_calibrated_RMSE", "Full_loop_1t_calibrated_RMSE",
        )},
        **{f"median_{mode}_{phase}_{key}": float(np.median([d[mode][phase][key] for d in devices]))
           for mode in ("MC_c2c", "MC_d2d_c2c") for phase in ("SET", "RESET", "Full_loop")
           for key in ("coverage_pct", "mean_width_decade", "interval_score_decade")},
    }
    payload = {
        "protocol": "Frozen v6.0, same-sheet and same-gate Origin suffix join. "
                    "One +0.50 V SET read per cycle. RESET uses predicted G, lambda and 0.90 G0 floor. "
                    "Historical retrospective evaluation. Fig. 2c excluded. "
                    "1T apex calibration is a separate same-device diagnostic.",
        "scoring": "Unclamped SET > 0.55 V, RESET |V| > 0.05 V, apex in outward. "
                   "log10(max(|I|,1e-18 A)). Loop and IV41 pool points. Array medians weight devices equally. "
                   "Raw marginal MC p15-p85, alpha=0.30; 64 draws per device and population. "
                   "C2C seed=20261209+sheet-14, D2D+C2C seed=20261309+sheet-14.",
        "source_sha256": sources, "origin_pairing": pairing,
        "iv41_7gates_heldout": iv41_results,
        "iv41_7gates_merged_SET_RMSE": pooled("SET_RMSE_decade", "SET_points"),
        "iv41_7gates_merged_RESET_auto_RMSE": pooled("RESET_auto_full_RMSE_decade", "RESET_points"),
        "cross_cell_15_summary": summary_15, "cross_cell_15_per_device": cross_records,
        "runtime_seconds": float(time.time() - t0),
    }
    out_json.write_text(json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    render_figures(cross_records, summary_15, plot_cache, output_dir)
    print(f"Done in {time.time() - t0:.1f}s -> {out_json}", flush=True)


def render_figures(cross_records, summary_15, plot_cache, output_dir):
    print("[4/4] Rendering 2 Nature/IEEE-style cross-device transfer figures...", flush=True)
    out_fig_dir = output_dir / "final_ppt_figures"
    out_fig_dir.mkdir(parents=True, exist_ok=True)

    # Figure A: Direct upgrade of Page 8 right panel (15 devices Full loop / SET / RESET, sorted by Full loop)
    order = sorted(cross_records.keys(), key=lambda k: cross_records[k]["Full_loop_RMSE_decade"])
    x = np.arange(len(order))
    lp_v = [cross_records[k]["Full_loop_RMSE_decade"] for k in order]
    st_v = [cross_records[k]["SET_RMSE_decade"] for k in order]
    rs_v = [cross_records[k]["RESET_auto_full_RMSE_decade"] for k in order]
    disp_names = [k.replace("阵列_", "A") for k in order]

    fig_a, ax = plt.subplots(figsize=(6.4, 3.65))
    fig_a.subplots_adjust(left=0.11, right=0.98, bottom=0.22, top=0.84)
    style_bar_axes(ax)
    ax.bar(x, lp_v, width=0.55, color="#cbd5e1", edgecolor="#64748b", lw=0.6, label="Full loop")
    ax.scatter(x, st_v, color=C_MOD, s=24, zorder=4, label="SET")
    ax.scatter(x, rs_v, color=C_RUST, marker="D", s=20, zorder=4, label="RESET")
    ax.axhline(summary_15["median_Full_loop_RMSE_decade"], color="#334155", ls="--", lw=1.0, zorder=2)

    # Clean stacked median summary in top-left open white area (zero overlap with bars/markers)
    ax.text(0.05, 1.33, f"RESET median = {summary_15['median_RESET_auto_full_RMSE_decade']:.3f} dec", fontsize=8.0, color=C_RUST)
    ax.text(0.05, 1.21, f"Full-loop median = {summary_15['median_Full_loop_RMSE_decade']:.3f} dec", fontsize=8.0, color="#1e293b")
    ax.text(0.05, 1.09, f"SET median = {summary_15['median_SET_RMSE_decade']:.3f} dec", fontsize=8.0, color=C_MOD)

    ax.set_xticks(x, disp_names, rotation=45, ha="right", fontsize=7.8)
    ax.set_ylabel("Log-current RMSE (decade)", fontsize=9.0)
    ax.set_xlabel(f"Array device ID ({len(order)} devices, {summary_15['total_paired_loops']:,} pairs)", fontsize=8.8)
    ax.set_ylim(0.0, max(max(rs_v) * 1.18, 1.45))
    ax.set_title("Per-cycle read-conditioned replay across 15 array cells", fontsize=9.4, pad=18)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.12), ncol=3, frameon=False, fontsize=8.2)
    fa = out_fig_dir / "final_04_15cell_cross_device_stats.png"
    fig_a.savefig(fa, dpi=300)
    plt.close(fig_a)

    # Figure B: 1x3 Representative Cross-Device Transfer Loops (111, 322, 422) with MC p15-p85
    rep_cells = ("111", "322", "422")
    fig_b, axes_b = plt.subplots(1, 3, figsize=(11.4, 3.35))
    fig_b.subplots_adjust(left=0.065, right=0.99, bottom=0.17, top=0.80, wspace=0.25)
    for ax, lab in zip(axes_b, rep_cells):
        style_iv_box(ax)
        v_s, v_r, ms_p, mr_p, mc_h, r_lp, cov_h = plot_cache[lab]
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
            ax.plot(v_s[idx_s], mc_h["set_p50"][idx_s], color=C_MOD, lw=1.35, ls=ls)
        vn = -np.abs(v_r)
        for is_ret, sl in [(False, slice(1, apr + 1)), (True, slice(apr, len(v_r) - 1))]:
            idx_r = np.arange(len(v_r))[sl]
            idx_r = idx_r[np.abs(vn[idx_r]) > 0.03]
            ls = "--" if is_ret else "-"
            ax.fill_between(vn[idx_r], mr15[idx_r], mr85[idx_r], color=C_MEAS_SH, alpha=0.22, lw=0)
            ax.fill_between(vn[idx_r], mc_h["rst_p15"][idx_r], mc_h["rst_p85"][idx_r], color=C_MOD_SH, alpha=0.18, lw=0)
            ax.plot(vn[idx_r], mr50[idx_r], color=C_MEAS, lw=1.25, ls=ls)
            ax.plot(vn[idx_r], mc_h["rst_p50"][idx_r], color=C_MOD, lw=1.35, ls=ls)
        ax.set_yscale("log")
        ax.set_ylim(2e-12, 2.5e-4)
        ax.set_xlim(-1.80, 5.15)
        ax.set_xlabel("Applied voltage, $V_{\\mathrm{app}}$ (V)", fontsize=9.0)
        if lab == rep_cells[0]:
            ax.set_ylabel("Current magnitude, |I| (A)", fontsize=9.0)
        ax.set_title(f"Read-conditioned · Device {lab}", fontsize=9.0, pad=6)
        ax.text(0.96, 0.06, f"Full loop {r_lp:.3f} dec\nRESET cov. {cov_h:.1f}%", transform=ax.transAxes, ha="right", va="bottom", fontsize=7.7, color="#333333")

    leg_b = [
        Line2D([], [], color=C_MEAS, lw=1.35, label="Measured (median)"),
        Patch(facecolor=C_MEAS_SH, alpha=0.30, label="Measured p15–p85"),
        Line2D([], [], color=C_MOD, lw=1.45, label="D2D+C2C (median)"),
        Patch(facecolor=C_MOD_SH, alpha=0.25, label="D2D+C2C p15–p85"),
        Line2D([], [], color="#555555", lw=1.1, ls="-", label="Outward"),
        Line2D([], [], color="#555555", lw=1.1, ls="--", label="Return"),
    ]
    fig_b.legend(handles=leg_b, loc="upper center", bbox_to_anchor=(0.52, 0.985), ncol=6, frameon=False, fontsize=8.3, columnspacing=1.1)
    fb = out_fig_dir / "final_05_15cell_representative_loops.png"
    fig_b.savefig(fb, dpi=300)
    plt.close(fig_b)


def parse_args():
    ap = argparse.ArgumentParser(description="Evaluate frozen v6.0 across 7 IV41 gates and 15 array devices.")
    ap.add_argument("--workbook", type=str, default=None, help="Path to 不同栅压_原始曲线数据.xlsx (or set VULCAN_FULL_WORKBOOK).")
    ap.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR, help="Directory for parsed .npz sheet cache.")
    ap.add_argument("--output-dir", type=Path, required=True, help="New replay directory, separate from the historical results.")
    ap.add_argument("--replot-only", action="store_true", help="Re-render final_04/05 using saved JSON and cached .npz.")
    return ap.parse_args()


if __name__ == "__main__":
    args = parse_args()
    wb = resolve_workbook(args.workbook)
    main(wb, args.cache_dir, args.output_dir, replot_only=args.replot_only)
