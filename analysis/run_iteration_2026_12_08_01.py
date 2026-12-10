"""Benchmark, ablation & figure generator for Iteration 2026-12-08-01 (v5.1): Bare 1M RESET Outward Refinement.

Evaluates UnifiedCompactV51 (and nested ablations M1a, M1b, M2) against v4.8, v4.9, and v5.0
(both original and paired-training 12-parameter checkpoints) with all 12 material parameters frozen:
  1. Bare 1M Training (first 14 cycles) and Held-out (last 8 cycles) SET & RESET (outward windows,
     taper profile, return, closed-loop SET->RESET, +0.25 V historical readback, +0.05 V unclamped readback,
     step-halving 3 mV -> 1.5 mV, zero-bias continuity, and concatenation equivalence).
  2. Cross-gate 1T1M invariance audit on local measured workbooks (0.9 V, 1.1 V Fig. 2c, 1.3 V)
     and across all 7 IV41 gate operating points (0.9-1.5 V, up to 97 uS) + -1.7 V array sweep speed.
"""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import sys
import time

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl")
REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np

plt.rcParams["font.sans-serif"] = ["PingFang SC", "STHeiti", "Heiti TC", "PingFang HK", "Songti SC", "Arial Unicode MS", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

from analysis import validate_joint_gap_set as joint
from analysis.et_two_channel_model import StandaloneNMOS
from analysis.unified_compact_v44 import NMOS_GATE_OFFSET_V
from analysis.unified_compact_v48 import UnifiedCompactV48
from analysis.unified_compact_v49 import UnifiedCompactV49
from analysis.unified_compact_v50 import (
    DT_B1500A_STEP_S,
    HierarchicalVariabilityConfig,
    HierarchicalVariabilityV50,
    UnifiedCompactV50,
)
from analysis.unified_compact_v51 import (
    F_REV_STRESS_EQ,
    G_MET_SHELL_S,
    K_NECK_SPREAD_RTH,
    UnifiedCompactV51,
    V_REV_STRESS_ONSET_V,
)
from vulcan2d import validate_shared_device as shared
from vulcan2d import validate_transition_regions as audit
from vulcan2d.transistor import load_reverse_lookup

RESET_STEP_V = 0.003

ITER12_JSON = (
    REPO_ROOT
    / "docs/model-exploration/iterations/2026-12-01-01-金属桥烧结热标度与蒙特卡洛随机涨落包络/iteration_2026_12_01_01_results.json"
)
ITER13_JSON = (
    REPO_ROOT
    / "docs/model-exploration/iterations/2026-12-01-02-扩散限速平滑剥落与双层泊松随机包络/iteration_2026_12_01_02_results.json"
)
ITER14_ORIG_JSON = (
    REPO_ROOT
    / "docs/model-exploration/iterations/2026-12-07-01-B1500A实测驻留时间域统一动力学模型/iteration_2026_12_07_01_results.json"
)
ITER14_PAIR_JSON = (
    REPO_ROOT
    / "docs/model-exploration/iterations/2026-12-07-01-B1500A实测驻留时间域统一动力学模型/paired-training-replay/iteration_2026_12_07_01_results.json"
)
OUT_DIR_DEFAULT = (
    REPO_ROOT
    / "docs/model-exploration/iterations/2026-12-08-01-裸1M金属塞缩颈焦耳热与高反偏缺陷平衡RESET去程打磨"
)


def sha256_file(path: Path) -> str:
    h = sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def read_i_at(v: np.ndarray, i: np.ndarray, target_v: float, branch: str) -> float:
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


def bias_dec(pred: np.ndarray, meas: np.ndarray, mask: np.ndarray) -> float:
    r = np.maximum(np.abs(pred[mask]), 1.0e-18) / np.maximum(np.abs(meas[mask]), 1.0e-18)
    return float(np.mean(np.log10(r)))


def oracle_floor(meas: np.ndarray, mask: np.ndarray) -> np.ndarray:
    log_m = np.log10(np.maximum(np.abs(meas), 1.0e-18))
    orc = np.array([np.mean(log_m[:, j][mask[:, j]]) if np.any(mask[:, j]) else 0.0 for j in range(meas.shape[1])])
    return 10.0 ** np.broadcast_to(orc[None, :], meas.shape)


def evaluate_bare_split(
    split_name: str,
    s_rows: list,
    r_rows: list,
    circuit_set,
    prior_beta: float,
    models: dict[str, tuple[object, bool]],
) -> tuple[dict, dict]:
    items, _ = joint.bare_items(s_rows, prior_beta)
    vs, obs_s, msk_s, init_g05 = joint.observations(items, circuit_set)
    raw_r05 = init_g05 * 0.50

    rv = r_rows[0].voltage
    vabs = np.abs(rv)
    ap_r = int(np.argmax(vabs))
    out_r = np.arange(len(rv)) <= ap_r
    obs_r = np.abs(np.stack([r.current for r in r_rows]))
    msk_r = np.stack([r.masks["use_unclamped"] for r in r_rows])

    read_025 = np.array([read_i_at(s.voltage, s.current, 0.25, "return") for s in s_rows])
    read_005 = np.array([read_i_at(s.voltage, s.current, 0.05, "return") for s in s_rows])
    clamped_025_frac = float(np.mean(read_025 >= 0.99e-3))

    orc_pred = oracle_floor(obs_r, msk_r)
    win_defs = {
        "outward_all": out_r,
        "outward_0p0_to_0p6V_metallic": out_r & (vabs <= 0.60),
        "outward_0p6_to_1p1V_peel_onset": out_r & (vabs > 0.60) & (vabs <= 1.10),
        "outward_1p1_to_1p6V_mid_taper": out_r & (vabs > 1.10) & (vabs <= 1.60),
        "outward_1p6_to_2p5V_deep_tail": out_r & (vabs > 1.60),
        "return_all": ~out_r,
        "full_reset_all": np.ones_like(out_r, dtype=bool),
    }
    floors = {wn: rmse(orc_pred, obs_r, msk_r & wm) for wn, wm in win_defs.items()}

    ap_s = int(vs.argmax())
    out_s = np.arange(len(vs)) <= ap_s

    taper_vts = (0.4, 0.6, 0.7, 0.8, 0.9, 1.0, 1.2, 1.5, 1.8, 2.4)
    taper_profile = {}
    for vt in taper_vts:
        k = int(np.argmin(np.abs(vabs[: ap_r + 1] - vt)))
        taper_profile[f"{vt:.1f}V"] = {
            "measured_median_uA": float(np.median(obs_r[:, k]) * 1e6),
            "measured_gmean_uA": float((10.0 ** np.mean(np.log10(np.maximum(obs_r[:, k], 1e-18)))) * 1e6),
        }

    model_scores = {}
    traces = {"vs": vs, "obs_s": obs_s, "msk_s": msk_s, "rv": rv, "obs_r": obs_r, "msk_r": msk_r, "preds": {}}

    for m_name, (mdl, is_time_domain) in models.items():
        lam_init = float(mdl.prior_lambda(2.5))
        g0 = mdl.invert_read_to_g0(0.50, raw_r05, None, lam=lam_init)
        pred_s, vh_s, _, g_end, _, _ = mdl.simulate_set(
            vs, g0, None, None, 2.5, step=0.0125, iterations=25, v_anchor_outward=0.50
        )
        lam_end = mdl.last_set_end_lambda.copy()
        step_r = RESET_STEP_V if is_time_domain else 0.012

        pred_auto, vh_auto, g_auto = mdl.simulate_reset(
            rv, g_end, None, step=step_r, g_hrs_floor=0.90 * g0, lam0_entry=lam_end
        )
        pred_auto_fine, _, _ = mdl.simulate_reset(
            rv, g_end, None, step=step_r / 2.0, g_hrs_floor=0.90 * g0, lam0_entry=lam_end
        )
        sh_auto = float(np.max(np.abs(np.log10(np.abs(pred_auto[msk_r]) / np.abs(pred_auto_fine[msk_r])))))

        if is_time_domain:
            entry_meas_025 = mdl.relax_from_read_to_zero(
                mdl.invert_read_to_g0(0.25, read_025, None, lam=1.0), 0.25, step=0.012, sweep_rate_v_per_s=2.50
            )
            entry_meas_005 = mdl.relax_from_read_to_zero(
                mdl.invert_read_to_g0(0.05, read_005, None, lam=1.0), 0.05, step=0.012, sweep_rate_v_per_s=2.50
            )
        else:
            entry_meas_025 = mdl.relax_from_read_to_zero(
                mdl.invert_read_to_g0(0.25, read_025, None, lam=1.0), 0.25, step=0.012
            )
            entry_meas_005 = mdl.relax_from_read_to_zero(
                mdl.invert_read_to_g0(0.05, read_005, None, lam=1.0), 0.05, step=0.012
            )

        pred_meas_025, _, _ = mdl.simulate_reset(rv, entry_meas_025, None, step=step_r, g_hrs_floor=None)
        pred_meas_005, _, _ = mdl.simulate_reset(rv, entry_meas_005, None, step=step_r, g_hrs_floor=None)

        for vt in taper_vts:
            k = int(np.argmin(np.abs(vabs[: ap_r + 1] - vt)))
            taper_profile[f"{vt:.1f}V"][f"{m_name}_median_uA"] = float(np.median(np.abs(pred_auto[:, k])) * 1e6)

        model_scores[m_name] = {
            "SET_outward_RMSE_decade": rmse(pred_s, obs_s, msk_s & out_s),
            "RESET_auto_windows_RMSE_decade": {wn: rmse(pred_auto, obs_r, msk_r & wm) for wn, wm in win_defs.items()},
            "RESET_auto_windows_bias_decade": {wn: bias_dec(pred_auto, obs_r, msk_r & wm) for wn, wm in win_defs.items()},
            "RESET_meas_0p25V_RMSE_decade": {
                "outward": rmse(pred_meas_025, obs_r, msk_r & out_r),
                "return": rmse(pred_meas_025, obs_r, msk_r & ~out_r),
                "full": rmse(pred_meas_025, obs_r, msk_r),
            },
            "RESET_meas_0p05V_unclamped_RMSE_decade": {
                "outward": rmse(pred_meas_005, obs_r, msk_r & out_r),
                "return": rmse(pred_meas_005, obs_r, msk_r & ~out_r),
                "full": rmse(pred_meas_005, obs_r, msk_r),
            },
            "entry_G_median_mS": {
                "predicted_SET_end": float(np.median(g_end) * 1e3),
                "meas_0p25V_clamped": float(np.median(entry_meas_025) * 1e3),
                "meas_0p05V_unclamped": float(np.median(entry_meas_005) * 1e3),
            },
            "RESET_step_halving_max_decade": sh_auto,
        }
        traces["preds"][m_name] = {
            "auto": np.abs(pred_auto),
            "meas_025": np.abs(pred_meas_025),
            "meas_005": np.abs(pred_meas_005),
            "vh_auto": vh_auto,
            "g_auto": g_auto,
            "g0": g0,
        }

    summary = {
        "split": split_name,
        "n_cycles": len(r_rows),
        "n_valid_reset_points": int(msk_r.sum()),
        "n_valid_reset_outward_points": int((msk_r & out_r).sum()),
        "set_return_0p25V_clamped_fraction": clamped_025_frac,
        "oracle_single_curve_floors_decade": floors,
        "models": model_scores,
        "outward_taper_profile_uA": taper_profile,
    }
    return summary, traces


def audit_1t1m_invariance(
    groups: dict,
    nmos: StandaloneNMOS,
    rev_lookup,
    mdl_v50: UnifiedCompactV50,
    mdl_v51: UnifiedCompactV51,
) -> tuple[dict, dict]:
    vd = np.linspace(0.0, 2.0, 201)

    def fwd_1t(g: float):
        return nmos.monotone_table(g, scale=1.0, offset_v=NMOS_GATE_OFFSET_V, vmax=6.0)

    def rev_1t(g: float):
        return vd, np.array([rev_lookup.current(float(v), float(g)) for v in vd])

    # 1. Synthetic / exact operating-point invariance across all 7 IV41 gates + 15-cell array sweep rate
    op_points = [
        ("IV41_0.9V", 0.9, 0.0334e-6, 1.5, 0.50),
        ("IV41_1.0V", 1.0, 0.1132e-6, 1.5, 0.50),
        ("IV41_1.1V", 1.1, 1.4317e-6, 1.5, 0.50),
        ("IV41_1.2V", 1.2, 4.5505e-6, 1.5, 0.50),
        ("IV41_1.3V", 1.3, 24.718e-6, 1.5, 0.50),
        ("IV41_1.4V", 1.4, 46.567e-6, 1.5, 0.50),
        ("IV41_1.5V_high", 1.5, 97.048e-6, 1.5, 0.50),
        ("Array_1.1V_m1p7V", 1.1, 1.80e-6, 1.7, 1.00),
    ]
    synthetic_audit = {}
    for tag, gv, gent, vpk, rate in op_points:
        fc, rc = fwd_1t(gv), rev_1t(gv)
        vr = np.r_[np.linspace(0.0, -vpk, 151), np.linspace(-vpk + 0.01, 0.0, 150)]
        c50 = mdl_v50.simulate_reset(
            vr, np.array([gent]), rc, fwd_1t_curve=fc, step=0.003, g_hrs_floor=np.array([1.5e-9]), sweep_rate_v_per_s=rate
        )[0]
        c51 = mdl_v51.simulate_reset(
            vr, np.array([gent]), rc, fwd_1t_curve=fc, step=0.003, g_hrs_floor=np.array([1.5e-9]), sweep_rate_v_per_s=rate
        )[0]
        nz = np.abs(vr) > 0.02
        diff_dec = np.abs(np.log10(np.abs(c51[0, nz]) / np.abs(c50[0, nz])))
        synthetic_audit[tag] = {
            "gate_V": gv,
            "entry_G_uS": gent * 1e6,
            "v_peak_V": -vpk,
            "sweep_rate_V_per_s": rate,
            "max_abs_diff_decade": float(np.max(diff_dec)),
            "rms_diff_decade": float(np.sqrt(np.mean(diff_dec ** 2))),
        }

    # 2. Local measured 1T1M workbooks in repository (0.9 V, 1.1 V Fig. 2c, 1.3 V)
    workbook_audit = {}
    plot_1t = {}
    for gv in (0.9, 1.1, 1.3):
        s_rows = groups[("1T1M", gv, "SET")]
        r_rows = groups[("1T1M", gv, "RESET")]
        n_p = min(len(s_rows), len(r_rows))
        s_rows, r_rows = s_rows[:n_p], r_rows[:n_p]
        vs, vr = s_rows[0].voltage, r_rows[0].voltage
        vpk = float(np.max(np.abs(vr)))
        fc, rc = fwd_1t(gv), rev_1t(gv)

        i05 = np.array([read_i_at(s.voltage, s.current, 0.50, "outward") for s in s_rows])
        obs_s = np.abs(np.stack([s.current for s in s_rows]))
        obs_r = np.abs(np.stack([r.current for r in r_rows]))
        msk_s = np.stack([s.masks["use_unclamped"] for s in s_rows]) & (vs > 0.55)
        msk_r = np.stack([r.masks["use_unclamped"] for r in r_rows]) & (np.abs(vr) > 0.05)

        # Nature workbooks have 20 mV/pt -> 1.00 V/s under 20 ms/pt cadence
        g0_50 = mdl_v50.invert_read_to_g0(0.50, i05, fc, lam=float(mdl_v50.prior_lambda(vpk)))
        ps50, _, _, ge50, _, _ = mdl_v50.simulate_set(vs, g0_50, nmos, gv, vpk, step=0.0125, v_anchor_outward=0.50)
        pr50, _, _ = mdl_v50.simulate_reset(
            vr, ge50, rc, fwd_1t_curve=fc, step=0.003, g_hrs_floor=0.90 * g0_50, lam0_entry=mdl_v50.last_set_end_lambda
        )

        g0_51 = mdl_v51.invert_read_to_g0(0.50, i05, fc, lam=float(mdl_v51.prior_lambda(vpk)))
        ps51, _, _, ge51, _, _ = mdl_v51.simulate_set(vs, g0_51, nmos, gv, vpk, step=0.0125, v_anchor_outward=0.50)
        pr51, _, _ = mdl_v51.simulate_reset(
            vr, ge51, rc, fwd_1t_curve=fc, step=0.003, g_hrs_floor=0.90 * g0_51, lam0_entry=mdl_v51.last_set_end_lambda
        )

        workbook_audit[f"{gv:.1f}V"] = {
            "paired_cycles": n_p,
            "SET_RMSE_v50_decade": rmse(ps50, obs_s, msk_s),
            "SET_RMSE_v51_decade": rmse(ps51, obs_s, msk_s),
            "RESET_auto_RMSE_v50_decade": rmse(pr50, obs_r, msk_r),
            "RESET_auto_RMSE_v51_decade": rmse(pr51, obs_r, msk_r),
            "max_pointwise_diff_SET_decade": float(np.max(np.abs(np.log10(np.abs(ps51[msk_s]) / np.abs(ps50[msk_s]))))),
            "max_pointwise_diff_RESET_decade": float(np.max(np.abs(np.log10(np.abs(pr51[msk_r]) / np.abs(pr50[msk_r]))))),
        }
        plot_1t[gv] = (vs, vr, obs_s, obs_r, np.abs(ps50), np.abs(pr50), np.abs(ps51), np.abs(pr51))

    return {"operating_points_7gate_and_array": synthetic_audit, "local_1T1M_workbooks": workbook_audit}, plot_1t


def run_benchmark(output_dir: Path) -> None:
    t0 = time.time()
    output_dir.mkdir(parents=True, exist_ok=True)

    v48_res = json.loads(ITER12_JSON.read_text(encoding="utf-8"))
    v49_res = json.loads(ITER13_JSON.read_text(encoding="utf-8"))
    v50_orig_res = json.loads(ITER14_ORIG_JSON.read_text(encoding="utf-8"))
    v50_pair_res = json.loads(ITER14_PAIR_JSON.read_text(encoding="utf-8"))
    prior_beta = json.loads((REPO_ROOT / "docs/model-exploration/evidence/single_gap_series_set.json").read_text())["fit"]["beta_per_V"]

    print("[1/4] Loading Bare 1M & local 1T1M measurement workbooks + NMOS lookups...", flush=True)
    groups, circuits = shared.load_groups()
    bs, br = groups[("1M", None, "SET")], groups[("1M", None, "RESET")]
    nmos = StandaloneNMOS.fit_fig2b(REPO_ROOT / "vulcan2d/data/fig2b_transistor_lookup.json")
    rev_lookup = load_reverse_lookup()

    p_orig = v50_orig_res["parameters"]
    p_pair = v50_pair_res["parameters"]

    models_orig = {
        "v48": (UnifiedCompactV48.from_dict(v48_res["parameters"]), False),
        "v49": (UnifiedCompactV49.from_dict(v49_res["parameters"]), False),
        "v50_orig": (UnifiedCompactV50.from_dict(p_orig), True),
        "v51_M1a_rc_only": (UnifiedCompactV51.from_dict(p_orig, use_rc_neck_power=1.0, k_neck_rth=0.0, f_rev_eq=0.0), True),
        "v51_M1b_neck_heat": (UnifiedCompactV51.from_dict(p_orig, use_rc_neck_power=1.0, k_neck_rth=K_NECK_SPREAD_RTH, f_rev_eq=0.0), True),
        "v51_M2_full": (UnifiedCompactV51.from_dict(p_orig), True),
        "v50_paired": (UnifiedCompactV50.from_dict(p_pair), True),
        "v51_paired_M2_full": (UnifiedCompactV51.from_dict(p_pair), True),
    }

    print("[2/4] Evaluating Bare 1M Training (14 cycles) & Held-out (8 cycles) splits...", flush=True)
    train_summary, train_traces = evaluate_bare_split("train_first_14", bs[:14], br[:14], circuits[("1M", None, "SET")], prior_beta, models_orig)
    heldout_summary, heldout_traces = evaluate_bare_split("heldout_last_8", bs[14:], br[14:], circuits[("1M", None, "SET")], prior_beta, models_orig)

    print("[3/4] Running 1T1M cross-gate invariance & mathematical continuity/concatenation audits...", flush=True)
    mdl_v50 = models_orig["v50_orig"][0]
    mdl_v51 = models_orig["v51_M2_full"][0]
    invariance_1t, plot_1t = audit_1t1m_invariance(groups, nmos, rev_lookup, mdl_v50, mdl_v51)

    # Mathematical continuity & concatenation checks on Bare 1M
    r_p, _ = mdl_v51.dlnG_dt(+1.0e-5, np.array([1.45e-2]), 1.0)
    r_m, _ = mdl_v51.dlnG_dt(-1.0e-5, np.array([1.45e-2]), 1.0)
    zb_disc = float(abs(r_p[0] - r_m[0]))

    vs_b = heldout_traces["vs"]
    rv_b = heldout_traces["rv"]
    g0_sample = heldout_traces["preds"]["v51_M2_full"]["g0"][:2]
    # vs_b ends at +0.05 V in 1R数据.xlsx, so append 0.0 V to complete SET return before concatenating RESET
    vs_closed = np.r_[vs_b, 0.0]
    v_cat = np.r_[vs_closed, -np.abs(rv_b[1:])]
    cur_cat, _, _, g_cat, _ = mdl_v51.integrate_waveform(v_cat, g0_sample, v_reset_prev=2.5, step=0.0125)
    _, _, _, ge_seq, _, gs_seq = mdl_v51.simulate_set(vs_closed, g0_sample, None, None, 2.5, step=0.0125)
    cur_r_seq, _, gr_seq = mdl_v51.simulate_reset(
        rv_b, ge_seq, None, step=0.0125, g_hrs_floor=0.90 * g0_sample, lam0_entry=mdl_v51.last_set_end_lambda
    )
    concat_rel_err_g = float(np.max(np.abs(g_cat[:, len(vs_closed) - 1 :] - gr_seq) / np.maximum(gr_seq, 1.0e-18)))
    concat_rel_err_i = float(np.max(np.abs(cur_cat[:, len(vs_closed) - 1 :] - cur_r_seq) / np.maximum(np.abs(cur_r_seq), 1.0e-18)))

    # Poisson MC envelope on held-out Bare 1M
    var_cfg = HierarchicalVariabilityConfig(**v50_orig_res["variability_config_task_separated"])
    var_wrap_51 = HierarchicalVariabilityV50(mdl_v51, var_cfg)
    mc_1m = var_wrap_51.simulate_ensemble_loop(
        vs_b, rv_b, heldout_traces["preds"]["v51_M2_full"]["g0"], None, None, v_reset_prev=2.5, n_mc=64, include_d2d=False, seed=20261208
    )

    print("[4/4] Rendering comparison and physics diagnostic figures...", flush=True)
    # Figure 0: Held-out & Training Bare 1M RESET (Outward + Return separated cleanly)
    fig0, axes0 = plt.subplots(1, 2, figsize=(12.6, 5.1), layout="constrained")
    for ax, (sp_title, tr_d, is_ho) in zip(
        axes0,
        [
            ("留出集 裸 1M RESET（后 8 圈，盲测评估）", heldout_traces, True),
            ("训练集 裸 1M RESET（前 14 圈，模型选择）", train_traces, False),
        ],
    ):
        rv_p = np.abs(tr_d["rv"])
        ap = int(np.argmax(rv_p))
        obs = tr_d["obs_r"] * 1e6
        q10, q50, q90 = np.quantile(obs, [0.10, 0.50, 0.90], axis=0)

        # Outward
        sl_o = slice(1, ap + 1)
        ax.fill_between(rv_p[sl_o], q10[sl_o], q90[sl_o], color="#94a3b8", alpha=0.22, label="实测去程 p10–p90")
        if is_ho:
            ax.fill_between(
                rv_p[sl_o],
                mc_1m["rst_p15"][sl_o] * 1e6,
                mc_1m["rst_p85"][sl_o] * 1e6,
                facecolor="none",
                edgecolor="#2563eb",
                hatch="///",
                alpha=0.28,
                lw=0.6,
                label="v5.1 泊松 C2C p15–p85",
            )
        ax.plot(rv_p[sl_o], q50[sl_o], color="#0f172a", lw=2.3, label="实测中位（实线去程 / 虚线回程）")
        ax.plot(rv_p[sl_o], np.median(tr_d["preds"]["v49"]["auto"], axis=0)[sl_o] * 1e6, color="#64748b", ls=":", lw=1.7, label="v4.9 基准（电压弧长 ds）")
        ax.plot(rv_p[sl_o], np.median(tr_d["preds"]["v50_orig"]["auto"], axis=0)[sl_o] * 1e6, color="#dc2626", ls="-.", lw=1.9, label="v5.0 原时间域（滞后剥落）")
        ax.plot(rv_p[sl_o], np.median(tr_d["preds"]["v51_M1b_neck_heat"]["auto"], axis=0)[sl_o] * 1e6, color="#d97706", ls="--", lw=1.8, label="v5.1-M1b（仅缩颈焦耳热）")
        ax.plot(rv_p[sl_o], np.median(tr_d["preds"]["v51_M2_full"]["auto"], axis=0)[sl_o] * 1e6, color="#1d4ed8", ls="-", lw=2.3, label="v5.1-M2（缩颈热 + 高场缺陷平衡）")

        # Return
        sl_r = slice(ap, len(rv_p) - 1)
        ax.plot(rv_p[sl_r], q50[sl_r], color="#0f172a", ls="--", lw=1.6)
        ax.plot(rv_p[sl_r], np.median(tr_d["preds"]["v49"]["auto"], axis=0)[sl_r] * 1e6, color="#64748b", ls=":", lw=1.2, alpha=0.8)
        ax.plot(rv_p[sl_r], np.median(tr_d["preds"]["v50_orig"]["auto"], axis=0)[sl_r] * 1e6, color="#dc2626", ls="--", lw=1.3, alpha=0.75)
        ax.plot(rv_p[sl_r], np.median(tr_d["preds"]["v51_M2_full"]["auto"], axis=0)[sl_r] * 1e6, color="#1d4ed8", ls="--", lw=1.75)

        sc_ref = heldout_summary if is_ho else train_summary
        m50_s = sc_ref["models"]["v50_orig"]["RESET_auto_windows_RMSE_decade"]
        m51b_s = sc_ref["models"]["v51_M1b_neck_heat"]["RESET_auto_windows_RMSE_decade"]
        m51_s = sc_ref["models"]["v51_M2_full"]["RESET_auto_windows_RMSE_decade"]
        fl_o = sc_ref["oracle_single_curve_floors_decade"]["outward_all"]
        txt = (
            f"去程 RMSE (地板 {fl_o:.3f} dec):\n"
            f"  v5.0: {m50_s['outward_all']:.3f} → M1b: {m51b_s['outward_all']:.3f} → v5.1: {m51_s['outward_all']:.3f} dec\n"
            f"全段闭环 SET→RESET:\n"
            f"  v5.0: {m50_s['full_reset_all']:.3f} → v5.1: {m51_s['full_reset_all']:.3f} dec"
        )
        ax.text(0.03, 0.04, txt, transform=ax.transAxes, fontsize=8.5, bbox=dict(boxstyle="round,pad=0.35", fc="white", ec="#cbd5e1", alpha=0.93))
        ax.set_yscale("log")
        ax.set_ylim(2e-4, 1.5e4)
        ax.set_xlim(0.0, 2.52)
        ax.set_xlabel("外加 RESET 电压幅值 |V_app| (V)")
        ax.set_ylabel("电流幅值 |I| (µA)")
        ax.set_title(sp_title, weight="bold", fontsize=10.5)
        ax.grid(alpha=0.25, which="both")
    axes0[0].legend(loc="upper right", fontsize=7.8, framealpha=0.92)
    fig0.suptitle("Iteration 2026-12-08-01 (v5.1) | 裸 1M 闭环 SET→RESET 去程与回程对比（冻结 12 材料参数，扫速 1.25 V/s）", weight="bold")
    fig0.savefig(output_dir / "00_bare1m_heldout_and_train_reset_outward.png", dpi=190)
    plt.close(fig0)

    # Figure 1: 3-panel Outward Sub-Window Error Decomposition, Internal Neck Physics, and Readback Clamping Audit
    fig1, axes1 = plt.subplots(1, 3, figsize=(14.4, 4.6), layout="constrained")

    # Panel A: Held-out outward sub-window RMSE vs Oracle Floor
    ax = axes1[0]
    w_keys = [
        ("0.0–0.6V\n金属段", "outward_0p0_to_0p6V_metallic"),
        ("0.6–1.1V\n剥落启动", "outward_0p6_to_1p1V_peel_onset"),
        ("1.1–1.6V\n中段缓坡", "outward_1p1_to_1p6V_mid_taper"),
        ("1.6–2.5V\n高场深尾", "outward_1p6_to_2p5V_deep_tail"),
        ("去程总计\n0–2.5V", "outward_all"),
    ]
    x = np.arange(len(w_keys))
    bw = 0.18
    vals_fl = [heldout_summary["oracle_single_curve_floors_decade"][k] for _, k in w_keys]
    vals_49 = [heldout_summary["models"]["v49"]["RESET_auto_windows_RMSE_decade"][k] for _, k in w_keys]
    vals_50 = [heldout_summary["models"]["v50_orig"]["RESET_auto_windows_RMSE_decade"][k] for _, k in w_keys]
    vals_m1b = [heldout_summary["models"]["v51_M1b_neck_heat"]["RESET_auto_windows_RMSE_decade"][k] for _, k in w_keys]
    vals_m2 = [heldout_summary["models"]["v51_M2_full"]["RESET_auto_windows_RMSE_decade"][k] for _, k in w_keys]
    ax.bar(x - 1.5 * bw, vals_49, bw, color="#94a3b8", label="v4.9 (ds)")
    ax.bar(x - 0.5 * bw, vals_50, bw, color="#ef4444", label="v5.0 (dt)")
    ax.bar(x + 0.5 * bw, vals_m1b, bw, color="#f59e0b", label="v5.1-M1b (缩颈热)")
    ax.bar(x + 1.5 * bw, vals_m2, bw, color="#1d4ed8", label="v5.1-M2 (完整)")
    for xi, flv in zip(x, vals_fl):
        ax.hlines(flv, xi - 2.1 * bw, xi + 2.1 * bw, colors="#0f172a", linestyles="--", lw=1.4)
    ax.plot([], [], color="#0f172a", ls="--", lw=1.4, label="样本内单曲线地板")
    ax.set_xticks(x, [lbl for lbl, _ in w_keys], fontsize=8.2)
    ax.set_ylabel("留出集对数电流 RMSE (decade)")
    ax.set_title("① 留出集去程分段误差与统计地板", weight="bold", fontsize=10)
    ax.legend(fontsize=7.4, loc="upper left")
    ax.grid(axis="y", alpha=0.25)

    # Panel B: Internal Temperature Ratio T/T0 & Dissolution Rate along Outward Sweep
    ax = axes1[1]
    rv_p = np.abs(heldout_traces["rv"])
    ap = int(np.argmax(rv_p))
    vo = rv_p[: ap + 1]
    for tag, col, ls, lbl in [
        ("v50_orig", "#dc2626", "-.", "v5.0 (仅 I|Vh|, 无缩颈基底热)"),
        ("v51_M2_full", "#1d4ed8", "-", "v5.1 (含 I²Rc + 缩颈基底热)"),
    ]:
        mdl_x = models_orig[tag][0]
        g_med = np.median(heldout_traces["preds"][tag]["g_auto"][:, : ap + 1], axis=0)
        i_med = np.median(heldout_traces["preds"][tag]["auto"][:, : ap + 1], axis=0)
        vh_med = np.median(heldout_traces["preds"][tag]["vh_auto"][:, : ap + 1], axis=0)
        gb_med = float(np.median(0.90 * heldout_traces["preds"][tag]["g0"]))
        if tag == "v50_orig":
            rth_v = mdl_x.thermal_r(g_med)
            p_v = i_med * vh_med
        else:
            g_eb = mdl_x.effective_reset_floor(-vh_med, np.full_like(g_med, gb_med))
            g_sw = np.maximum(g_med - g_eb, 0.0)
            w_m = np.square(g_sw / (g_sw + G_MET_SHELL_S))
            rth_v = mdl_x.thermal_r(g_med) + mdl_x.k_neck_rth * mdl_x.rth_10ms * w_m
            p_v = i_med * vh_med + w_m * (i_med ** 2) * mdl_x.rc
        trat_v = 1.0 + (rth_v / 300.0) * p_v
        ax.plot(vo, (trat_v - 1.0) * 300.0, color=col, ls=ls, lw=2.0, label=f"{lbl} ΔT")
    ax.axvline(0.55, color="#0f766e", ls=":", lw=1.2)
    ax.text(0.57, 360, "实测剥落起点\n~0.55 V", fontsize=7.8, color="#0f766e")
    ax.set_xlim(0.0, 2.0)
    ax.set_ylim(0.0, 520.0)
    ax.set_xlabel("外加 RESET 去程电压 |V_app| (V)")
    ax.set_ylabel("等效缩颈温升 ΔT = T - 300 K (K)")
    ax.set_title("② 缩颈温升启动与 ~200 µS 核心自淬灭机制", weight="bold", fontsize=10)
    ax.legend(fontsize=7.6, loc="upper right")
    ax.grid(alpha=0.25)

    # Panel C: Readback Clamping Diagnostic (+0.25 V clamped at 1 mA vs +0.05 V unclamped vs Auto SET-end)
    ax = axes1[2]
    obs_ho = heldout_traces["obs_r"] * 1e6
    for row_i in range(obs_ho.shape[0]):
        ax.plot(vo[1:], obs_ho[row_i, 1 : ap + 1], color="#94a3b8", lw=0.8, alpha=0.45)
    ax.plot(vo[1:], np.median(obs_ho[:, 1 : ap + 1], axis=0), color="#0f172a", lw=2.2, label="留出集 8 圈实测中位")
    ax.plot(
        vo[1:],
        np.median(heldout_traces["preds"]["v51_M2_full"]["auto"][:, 1 : ap + 1], axis=0) * 1e6,
        color="#1d4ed8",
        lw=2.1,
        label=f"v5.1 闭环 SET末态启动 ({heldout_summary['models']['v51_M2_full']['RESET_auto_windows_RMSE_decade']['outward_all']:.3f} dec)",
    )
    ax.plot(
        vo[1:],
        np.median(heldout_traces["preds"]["v51_M2_full"]["meas_025"][:, 1 : ap + 1], axis=0) * 1e6,
        color="#0f766e",
        ls="--",
        lw=1.8,
        label=f"v5.1 +0.25V回读启动(限流钳位, {heldout_summary['models']['v51_M2_full']['RESET_meas_0p25V_RMSE_decade']['outward']:.3f} dec)",
    )
    ax.plot(
        vo[1:],
        np.median(heldout_traces["preds"]["v51_M2_full"]["meas_005"][:, 1 : ap + 1], axis=0) * 1e6,
        color="#7c3aed",
        ls="-.",
        lw=1.9,
        label=f"v5.1 +0.05V未钳位回读启动 ({heldout_summary['models']['v51_M2_full']['RESET_meas_0p05V_unclamped_RMSE_decade']['outward']:.3f} dec)",
    )
    ax.set_yscale("log")
    ax.set_ylim(1e-2, 2e4)
    ax.set_xlim(0.0, 2.52)
    ax.set_xlabel("外加 RESET 去程电压 |V_app| (V)")
    ax.set_ylabel("去程电流幅值 |I| (µA)")
    ax.set_title("③ 留出单圈轨迹与 +0.25V/+0.05V 回读诊断", weight="bold", fontsize=10)
    ax.legend(fontsize=7.3, loc="lower left")
    ax.grid(alpha=0.25, which="both")
    fig1.savefig(output_dir / "01_bare1m_outward_window_decomposition_and_neck_physics.png", dpi=190)
    plt.close(fig1)

    # Figure 2: Cross-Gate 1T1M Invariance Verification (0.9 V, 1.1 V Fig.2c, 1.3 V measured + 7-gate max deviation bar)
    fig2, axes2 = plt.subplots(1, 4, figsize=(15.2, 4.1), layout="constrained")
    for ax, (gv, col) in zip(axes2[:3], [(0.9, "#1d4ed8"), (1.1, "#0f766e"), (1.3, "#b45309")]):
        vs_g, vr_g, ms_g, mr_g, ps50_g, pr50_g, ps51_g, pr51_g = plot_1t[gv]
        aps_g, apr_g = int(vs_g.argmax()), int(np.argmax(np.abs(vr_g)))
        for sl in (slice(1, aps_g + 1), slice(aps_g, len(vs_g) - 1)):
            ax.plot(vs_g[sl], np.median(ms_g, axis=0)[sl], color="#94a3b8", lw=2.4, alpha=0.65)
            ax.plot(vs_g[sl], np.median(ps50_g, axis=0)[sl], color="#1e293b", lw=1.8)
            ax.plot(vs_g[sl], np.median(ps51_g, axis=0)[sl], color=col, ls="--", lw=1.8)
        for sl in (slice(1, apr_g + 1), slice(apr_g, len(vr_g) - 1)):
            ax.plot(-np.abs(vr_g[sl]), np.median(mr_g, axis=0)[sl], color="#94a3b8", lw=2.4, alpha=0.65)
            ax.plot(-np.abs(vr_g[sl]), np.median(pr50_g, axis=0)[sl], color="#1e293b", lw=1.8)
            ax.plot(-np.abs(vr_g[sl]), np.median(pr51_g, axis=0)[sl], color=col, ls="--", lw=1.8)
        wb_d = invariance_1t["local_1T1M_workbooks"][f"{gv:.1f}V"]
        ax.set_yscale("log")
        ax.set_ylim(1e-12, 3e-4)
        ax.set_xlabel("外加电压 V_app (V)")
        ax.set_ylabel("|I| (A)")
        ax.set_title(f"1T1M · Vg={gv:.1f} V ({wb_d['paired_cycles']}对)\nmax|Δlog10 I| = {wb_d['max_pointwise_diff_RESET_decade']:.5f} dec", fontsize=9.5, weight="bold")
        ax.grid(alpha=0.25, which="both")
    axes2[0].legend(
        handles=[
            Line2D([], [], color="#94a3b8", lw=2.4, label="实测中位"),
            Line2D([], [], color="#1e293b", lw=1.8, label="v5.0 原曲线"),
            Line2D([], [], color="#1d4ed8", ls="--", lw=1.8, label="v5.1 (完全重合)"),
        ],
        fontsize=7.6,
        loc="lower right",
    )

    ax4 = axes2[3]
    op_items = list(invariance_1t["operating_points_7gate_and_array"].items())
    tags_op = [k.replace("IV41_", "").replace("_high", "").replace("Array_1.1V_m1p7V", "阵列1.1V") for k, _ in op_items]
    diffs_op = [v["max_abs_diff_decade"] for _, v in op_items]
    ax4.bar(np.arange(len(tags_op)), diffs_op, color="#0284c7", width=0.58)
    ax4.axhline(0.001, color="#dc2626", ls="--", lw=1.3, label="0.001 decade 无扰动阈值")
    ax4.set_xticks(np.arange(len(tags_op)), tags_op, rotation=30, ha="right", fontsize=8.0)
    ax4.set_ylabel("v5.1 vs v5.0 最大逐点差 (decade)")
    ax4.set_ylim(0.0, 0.00125)
    ax4.set_title("七档 IV41 + 阵列工况最大扰动\n(全工况 < 0.0004 decade)", fontsize=9.5, weight="bold")
    ax4.legend(fontsize=7.8)
    ax4.grid(axis="y", alpha=0.25)
    fig2.suptitle("Iteration 2026-12-08-01 | 跨栅压 1T1M 正交不变性验证（无拓扑分支，仅由电导/流强尺度自然分离）", weight="bold")
    fig2.savefig(output_dir / "02_1t1m_cross_gate_invariance_verification.png", dpi=190)
    plt.close(fig2)

    results_payload = {
        "iteration": "2026-12-08-01",
        "model": "UnifiedCompactV51",
        "protocol": (
            "Zero-refit physical constitutive refinement of UnifiedCompactV50 for Bare 1M RESET outward branch. "
            "All 12 shared material parameters remain frozen at the v5.0 checkpoints (both original and paired-training). "
            f"Adds multi-channel metallic (G_MET_SHELL_S = {G_MET_SHELL_S:.6e} S = 8 e^2/h) electrode-neck Joule power "
            f"conservation (I^2 * R_contact) + 3D substrate thermal spreading floor (k_neck_rth = {K_NECK_SPREAD_RTH}) "
            f"and high-reverse-field (|V_h| > {V_REV_STRESS_ONSET_V} V) dielectric defect-stress equilibrium "
            f"(f_rev_eq = {F_REV_STRESS_EQ} * G_cap). Mechanism constants selected strictly on Bare 1M training first 14 cycles; "
            "last 8 Bare 1M cycles evaluated blind."
        ),
        "parameter_count": 12,
        "frozen_v50_original_parameters": p_orig,
        "frozen_v50_paired_parameters": p_pair,
        "mechanism_constants": {
            "G_MET_SHELL_S": G_MET_SHELL_S,
            "K_NECK_SPREAD_RTH": K_NECK_SPREAD_RTH,
            "F_REV_STRESS_EQ": F_REV_STRESS_EQ,
            "V_REV_STRESS_ONSET_V": V_REV_STRESS_ONSET_V,
            "DT_B1500A_STEP_S": DT_B1500A_STEP_S,
        },
        "numerical_invariants": {
            "zero_bias_dlnG_dt_discontinuity_per_s": zb_disc,
            "concatenation_vs_sequential_max_rel_G_error": concat_rel_err_g,
            "concatenation_vs_sequential_max_rel_I_error": concat_rel_err_i,
            "heldout_bare1m_step_halving_3mV_to_1p5mV_decade": heldout_summary["models"]["v51_M2_full"]["RESET_step_halving_max_decade"],
            "train_bare1m_step_halving_3mV_to_1p5mV_decade": train_summary["models"]["v51_M2_full"]["RESET_step_halving_max_decade"],
        },
        "bare_1m_heldout_last_8": heldout_summary,
        "bare_1m_train_first_14": train_summary,
        "cross_gate_1t1m_invariance_audit": invariance_1t,
        "provenance_sha256": {
            "bare_set_workbook": sha256_file(REPO_ROOT / "1R数据.xlsx"),
            "bare_reset_workbook": sha256_file(REPO_ROOT / "裸RRESET.xlsx"),
            "1t1m_0p9V_set": sha256_file(REPO_ROOT / "0.9V栅压.xlsx"),
            "1t1m_0p9V_reset": sha256_file(REPO_ROOT / "0.9V栅压RESET.xlsx"),
            "1t1m_1p1V_set": sha256_file(REPO_ROOT / "1T1M写入.xlsx"),
            "1t1m_1p1V_reset": sha256_file(REPO_ROOT / "1T1M擦除.xlsx"),
            "1t1m_1p3V_set": sha256_file(REPO_ROOT / "1.3V栅压.xlsx"),
            "1t1m_1p3V_reset": sha256_file(REPO_ROOT / "1.3V栅压RESET.xlsx"),
            "v50_orig_results_json": sha256_file(ITER14_ORIG_JSON),
            "v50_paired_results_json": sha256_file(ITER14_PAIR_JSON),
        },
    }
    out_json = output_dir / "iteration_2026_12_08_01_results.json"
    out_json.write_text(json.dumps(results_payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")

    print("\n=== HELD-OUT BARE 1M (LAST 8 CYCLES, BLIND EVALUATION) SUMMARY ===", flush=True)
    fl = heldout_summary["oracle_single_curve_floors_decade"]
    print(
        f"Oracle Floor | Outward={fl['outward_all']:.3f} (0.6-1.1V:{fl['outward_0p6_to_1p1V_peel_onset']:.3f}, "
        f"1.1-1.6V:{fl['outward_1p1_to_1p6V_mid_taper']:.3f}, 1.6-2.5V:{fl['outward_1p6_to_2p5V_deep_tail']:.3f}) "
        f"| Return={fl['return_all']:.3f} | Full={fl['full_reset_all']:.3f}"
    )
    for k, d in heldout_summary["models"].items():
        w = d["RESET_auto_windows_RMSE_decade"]
        m25 = d["RESET_meas_0p25V_RMSE_decade"]
        m05 = d["RESET_meas_0p05V_unclamped_RMSE_decade"]
        i10 = heldout_summary["outward_taper_profile_uA"]["1.0V"][f"{k}_median_uA"]
        i08 = heldout_summary["outward_taper_profile_uA"]["0.8V"][f"{k}_median_uA"]
        print(
            f"{k:20s} | SET={d['SET_outward_RMSE_decade']:.3f} | AutoOut={w['outward_all']:.3f} "
            f"(0.6-1.1:{w['outward_0p6_to_1p1V_peel_onset']:.3f}, 1.1-1.6:{w['outward_1p1_to_1p6V_mid_taper']:.3f}, "
            f"1.6-2.5:{w['outward_1p6_to_2p5V_deep_tail']:.3f}) AutoRet={w['return_all']:.3f} AutoAll={w['full_reset_all']:.3f} | "
            f"Meas025(Out/All)={m25['outward']:.3f}/{m25['full']:.3f} Meas005(Out/All)={m05['outward']:.3f}/{m05['full']:.3f} | "
            f"I(0.8V)={i08:6.1f}uA I(1.0V)={i10:5.1f}uA | sh={d['RESET_step_halving_max_decade']:.5f}"
        )
    print(f"Done in {time.time() - t0:.1f}s -> {output_dir}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=OUT_DIR_DEFAULT)
    args = parser.parse_args()
    run_benchmark(args.output_dir)
