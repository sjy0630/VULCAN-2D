"""Benchmark, empirical transition-kernel validator & figure generator for Iteration 2026-12-13-01.

Compares Static-Parameter Perturbation MC (`HierarchicalVariabilityV60`, quenched pre-sweep parameter draws)
against the State-Dependent Intrinsic Markov Jump-Kinetic Model (`IntrinsicStochasticV60`, Compound-Poisson
birth/peeling + discrete Rayleigh-Plateau neck snap + event-driven coordination state + reversible RTN) across:
  1. Empirical state-conditional 20 ms transition kernel P(|Delta ln G| >= 0.30 | V_app, G) & regime shot-noise scaling;
  2. Single-trajectory microscopic jump realism (step-jump kurtosis, per-cycle max 20 ms RESET drop, residual lag-1 ACF);
  3. Mid-sweep conditional branching forecast from a single frozen internal state (G(t0), lambda(t0));
  4. Blind held-out (Bare 1M [14:], 0.9 V [70:], 1.3 V [70:]) & 100% zero-shot (1.1 V Fig. 2c [:50]) ensemble
     coverage and SET hysteresis window preservation.
"""
from __future__ import annotations

import argparse
from hashlib import sha256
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
from scipy import stats

plt.rcParams["font.sans-serif"] = [
    "PingFang SC",
    "STHeiti",
    "Heiti TC",
    "PingFang HK",
    "Arial Unicode MS",
    "DejaVu Sans",
]
plt.rcParams["axes.unicode_minus"] = False

from analysis import validate_joint_gap_set as joint
from analysis.et_two_channel_model import StandaloneNMOS
from analysis.stochastic_jump_v60 import IntrinsicJumpConfig, IntrinsicStochasticV60
from analysis.unified_compact_v44 import NMOS_GATE_OFFSET_V
from analysis.unified_compact_v50 import DT_B1500A_STEP_S, HierarchicalVariabilityConfig
from analysis.unified_compact_v60 import HierarchicalVariabilityV60, UnifiedCompactV60
from vulcan2d import validate_shared_device as shared
from vulcan2d.transistor import load_reverse_lookup

V60_JSON = (
    REPO_ROOT
    / "docs/model-exploration/iterations/2026-12-09-01-去补丁化统一第一性原理紧凑模型v6.0/iteration_2026_12_09_01_results.json"
)
OUT_DIR_DEFAULT = (
    REPO_ROOT
    / "docs/model-exploration/iterations/2026-12-13-01-状态依赖内生随机跳变生灭动力学"
)


def sha256_file(path: Path) -> str:
    h = sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def invert_trace_g(
    core: UnifiedCompactV60,
    v_arr: np.ndarray,
    i_arr: np.ndarray,
    circuit_1t: tuple[np.ndarray, np.ndarray] | None,
    polarity: int,
    lam: float = 1.0,
    v_min: float = 0.08,
) -> tuple[np.ndarray, np.ndarray]:
    """Invert measured I(V) point-by-point into instantaneous apparent internal state G(t_k) and local V_h(t_k)."""
    v_abs = np.abs(v_arr)
    i_abs = np.maximum(np.abs(i_arr), 1.0e-14)
    g_out = np.full_like(v_abs, np.nan, dtype=float)
    vh_out = np.full_like(v_abs, np.nan, dtype=float)
    valid = (v_abs >= v_min) & np.isfinite(i_arr)
    if not np.any(valid):
        return g_out, vh_out

    vv = v_abs[valid]
    ii = i_abs[valid]
    v_drop = core.rc * ii
    if circuit_1t is not None:
        vd_tab, id_tab = circuit_1t
        lev, iu = np.unique(id_tab, return_index=True)
        v_drop = v_drop + np.interp(np.minimum(ii, lev[-1] * 0.998), lev, vd_tab[iu])
    vh = np.maximum(vv - v_drop, 0.025)
    vh_s = vh if polarity >= 0 else -vh

    lo = np.full_like(ii, 1.0e-15)
    hi = np.full_like(ii, 5.0e-2)
    for _ in range(30):
        mid = np.sqrt(lo * hi)
        im = np.abs(core.current_signed(vh_s, mid, lam_0=lam))
        lo = np.where(im < ii, mid, lo)
        hi = np.where(im < ii, hi, mid)
    g_out[valid] = np.sqrt(lo * hi)
    vh_out[valid] = vh
    return g_out, vh_out


def jump_micro_metrics(g_trajs: np.ndarray, valid_cols: np.ndarray) -> dict[str, float]:
    """Compute microscopic single-trajectory 20 ms step-jump metrics across an ensemble of G(t) traces."""
    idx = np.flatnonzero(valid_cols)
    if len(idx) < 8:
        return {}
    u_sub = np.log(np.maximum(g_trajs[:, idx], 1.0e-15))
    dl = np.diff(u_sub, axis=1)
    flat = dl.ravel()
    flat = flat[np.isfinite(flat)]
    max_drops, max_ups, acfs, rough = [], [], [], []
    ker = np.ones(5) / 5.0
    for row in dl:
        if not np.all(np.isfinite(row)) or len(row) < 8:
            continue
        max_drops.append(float(np.min(row)))
        max_ups.append(float(np.max(row)))
        res = row - np.convolve(row, ker, mode="same")
        if float(np.std(res)) > 1.0e-9:
            acfs.append(float(np.corrcoef(res[:-1], res[1:])[0, 1]))
        rough.append(float(np.sqrt(np.mean(np.square(np.diff(row))))))
    iqr_sd = float((np.quantile(flat, 0.85) - np.quantile(flat, 0.15)) / 2.073)
    return {
        "step_excess_kurtosis": float(stats.kurtosis(flat)),
        "step_iqr_sigma_lnG": iqr_sd,
        "prob_drop_gt_0p30_lnG_pct": float(np.mean(flat < -0.30) * 100.0),
        "prob_drop_gt_0p80_lnG_pct": float(np.mean(flat < -0.80) * 100.0),
        "median_per_cycle_max_drop_lnG": float(np.median(max_drops)) if max_drops else 0.0,
        "median_per_cycle_max_up_lnG": float(np.median(max_ups)) if max_ups else 0.0,
        "median_residual_lag1_acf": float(np.median(acfs)) if acfs else 0.0,
        "median_second_diff_roughness_lnG": float(np.median(rough)) if rough else 0.0,
    }


def evaluate_cohort_comparison(
    label: str,
    gate_v: float,
    s_rows: list,
    r_rows: list,
    core: UnifiedCompactV60,
    static_mc: HierarchicalVariabilityV60,
    stoch_jump: IntrinsicStochasticV60,
    nmos: StandaloneNMOS,
    rev_fn,
    seed_offset: int,
) -> tuple[dict, dict]:
    vs, vr = s_rows[0].voltage, r_rows[0].voltage
    aps, apr = int(np.argmax(vs)), int(np.argmax(np.abs(vr)))
    vpk = float(np.max(np.abs(vr)))
    obs_s = np.abs(np.stack([s.current for s in s_rows]))
    obs_r = np.abs(np.stack([r.current for r in r_rows]))
    fc = nmos.monotone_table(gate_v, scale=1.0, offset_v=NMOS_GATE_OFFSET_V, vmax=6.0)
    rc = rev_fn(gate_v)

    i05 = np.array([np.interp(0.50, s.voltage[: aps + 1], np.abs(s.current[: aps + 1])) for s in s_rows])
    g0 = core.invert_read_to_g0(0.50, i05, fc, lam=float(core.prior_lambda(vpk)))

    # Invert empirical RESET outward G(t) for single-curve micro-jump ground truth
    g_emp_rst = np.stack([invert_trace_g(core, r.voltage[: apr + 1], r.current[: apr + 1], rc, -1)[0] for r in r_rows])
    valid_rst_out = (np.abs(vr[: apr + 1]) >= 0.15) & np.all(np.isfinite(g_emp_rst), axis=0)
    emp_micro = jump_micro_metrics(g_emp_rst, valid_rst_out)

    mr_mask = np.stack([r.masks["use_unclamped"] for r in r_rows]) & (np.abs(vr) > 0.05)
    out_mask = mr_mask & (np.arange(len(vr))[None, :] <= apr)
    ret_mask = mr_mask & (np.arange(len(vr))[None, :] >= apr)
    nz_s = vs > 0.05
    ko05 = int(np.argmin(np.abs(vs[: aps + 1] - 0.50)))
    kr05 = aps + int(np.argmin(np.abs(vs[aps:] - 0.50)))
    ko08 = int(np.argmin(np.abs(vs[: aps + 1] - 0.80)))
    kr08 = aps + int(np.argmin(np.abs(vs[aps:] - 0.80)))

    ms_q = np.quantile(obs_s, [0.15, 0.50, 0.85], axis=0)
    mr_q = np.quantile(obs_r, [0.15, 0.50, 0.85], axis=0)

    res_models = {}
    traces_models = {}
    for m_name, runner in [("static_mc_v60", static_mc), ("intrinsic_jump_v60", stoch_jump)]:
        res_models[m_name] = {}
        traces_models[m_name] = {}
        for inc_d2d, mode_key in [(False, "C2C"), (True, "D2D_plus_C2C")]:
            mc = runner.simulate_ensemble_loop(
                vs,
                vr,
                g0,
                nmos,
                gate_v,
                rev_1t_fn=rev_fn,
                v_reset_prev=vpk,
                n_mc=64,
                include_d2d=inc_d2d,
                seed=20261213 + seed_offset,
            )
            sq15, sq50, sq85 = mc["set_p15"], mc["set_p50"], mc["set_p85"]
            rq15, rq50, rq85 = mc["rst_p15"], mc["rst_p50"], mc["rst_p85"]

            set_cov = float(np.mean((obs_s[:, nz_s] >= sq15[None, nz_s]) & (obs_s[:, nz_s] <= sq85[None, nz_s])) * 100.0)
            b_r15 = np.broadcast_to(rq15, obs_r.shape)
            b_r85 = np.broadcast_to(rq85, obs_r.shape)
            rst_out_cov = float(np.mean((obs_r[out_mask] >= b_r15[out_mask]) & (obs_r[out_mask] <= b_r85[out_mask])) * 100.0)
            rst_ret_cov = float(np.mean((obs_r[ret_mask] >= b_r15[ret_mask]) & (obs_r[ret_mask] <= b_r85[ret_mask])) * 100.0)
            rst_all_cov = float(np.mean((obs_r[mr_mask] >= b_r15[mr_mask]) & (obs_r[mr_mask] <= b_r85[mr_mask])) * 100.0)

            bw_meas = np.log10(np.maximum(mr_q[2, 1 : apr + 1], 1e-15) / np.maximum(mr_q[0, 1 : apr + 1], 1e-15))
            bw_pred = np.log10(np.maximum(rq85[1 : apr + 1], 1e-15) / np.maximum(rq15[1 : apr + 1], 1e-15))
            bw_mae = float(np.mean(np.abs(bw_pred - bw_meas)))

            n_s = len(vs)
            has_tail = abs(float(vs[-1])) > 1.0e-9
            rst_start = n_s if has_tail else n_s - 1
            g_rst_out_mc = np.c_[mc["g_samples"][:, rst_start], mc["g_samples"][:, rst_start + 1 : rst_start + 1 + apr]]
            sim_micro = jump_micro_metrics(g_rst_out_mc, valid_rst_out)

            res_models[m_name][mode_key] = {
                "SET_p15_p85_coverage_pct": set_cov,
                "SET_hysteresis_hole_0p50V_ratio": float(sq15[kr05] / max(sq85[ko05], 1.0e-18)),
                "SET_hysteresis_hole_0p80V_ratio": float(sq15[kr08] / max(sq85[ko08], 1.0e-18)),
                "RESET_outward_p15_p85_coverage_pct": rst_out_cov,
                "RESET_return_p15_p85_coverage_pct": rst_ret_cov,
                "RESET_all_p15_p85_coverage_pct": rst_all_cov,
                "RESET_outward_bandwidth_MAE_decade": bw_mae,
                "single_trajectory_reset_outward_micro_jumps": sim_micro,
            }
            traces_models[m_name][mode_key] = mc

    summary = {
        "cohort": label,
        "gate_v": gate_v,
        "n_pairs": len(s_rows),
        "measured_SET_hysteresis_hole_0p50V_ratio": float(ms_q[0, kr05] / max(ms_q[2, ko05], 1.0e-18)),
        "measured_SET_hysteresis_hole_0p80V_ratio": float(ms_q[0, kr08] / max(ms_q[2, ko08], 1.0e-18)),
        "measured_reset_outward_micro_jumps": emp_micro,
        "models": res_models,
    }
    pack = {
        "vs": vs,
        "vr": vr,
        "aps": aps,
        "apr": apr,
        "obs_s": obs_s,
        "obs_r": obs_r,
        "ms_q": ms_q,
        "mr_q": mr_q,
        "g0": g0,
        "fc": fc,
        "rc": rc,
        "mc": traces_models,
    }
    return summary, pack


def run_experiment(output_dir: Path) -> None:
    t0 = time.time()
    output_dir.mkdir(parents=True, exist_ok=True)

    v60_payload = json.loads(V60_JSON.read_text(encoding="utf-8"))
    prior_beta = json.loads((REPO_ROOT / "docs/model-exploration/evidence/single_gap_series_set.json").read_text())["fit"]["beta_per_V"]

    core = UnifiedCompactV60.from_dict(v60_payload["parameters"])
    static_mc = HierarchicalVariabilityV60(core, HierarchicalVariabilityConfig(**v60_payload["variability_config_task_separated"]))
    stoch_jump = IntrinsicStochasticV60(core, IntrinsicJumpConfig())

    print("[1/4] Loading measurement workbooks & NMOS load lines...", flush=True)
    groups, circuits = shared.load_groups()
    nmos = StandaloneNMOS.fit_fig2b(REPO_ROOT / "vulcan2d/data/fig2b_transistor_lookup.json")
    rev_lookup = load_reverse_lookup()
    vd = np.linspace(0.0, 2.0, 201)
    rev_fn = lambda g: (vd, np.array([rev_lookup.current(float(v), float(g)) for v in vd]))

    # Bare 1M held-out [14:]
    bs_ho, br_ho = groups[("1M", None, "SET")][14:], groups[("1M", None, "RESET")][14:]
    items_1m, _ = joint.bare_items(bs_ho, prior_beta)
    vs_1m, obs_s_1m, _, ig_1m = joint.observations(items_1m, circuits[("1M", None, "SET")])
    rv_1m = br_ho[0].voltage
    apr_1m = int(np.argmax(np.abs(rv_1m)))
    obs_r_1m = np.abs(np.stack([r.current for r in br_ho]))
    g0_1m = core.invert_read_to_g0(0.50, ig_1m * 0.50, None, lam=float(core.prior_lambda(2.5)))

    mc_1m_static = static_mc.simulate_ensemble_loop(vs_1m, rv_1m, g0_1m, None, None, v_reset_prev=2.5, n_mc=64, seed=20261209)
    mc_1m_jump = stoch_jump.simulate_ensemble_loop(vs_1m, rv_1m, g0_1m, None, None, v_reset_prev=2.5, n_mc=64, seed=20261213)
    g_emp_1m = np.stack([invert_trace_g(core, r.voltage[: apr_1m + 1], r.current[: apr_1m + 1], None, -1)[0] for r in br_ho])
    valid_1m_out = (np.abs(rv_1m[: apr_1m + 1]) >= 0.15) & np.all(np.isfinite(g_emp_1m), axis=0)
    nz_1m = (np.arange(len(rv_1m)) <= apr_1m) & (np.abs(rv_1m) > 0.05)
    cov_1m_static = float(np.mean((obs_r_1m[:, nz_1m] >= mc_1m_static["rst_p15"][None, nz_1m]) & (obs_r_1m[:, nz_1m] <= mc_1m_static["rst_p85"][None, nz_1m])) * 100.0)
    cov_1m_jump = float(np.mean((obs_r_1m[:, nz_1m] >= mc_1m_jump["rst_p15"][None, nz_1m]) & (obs_r_1m[:, nz_1m] <= mc_1m_jump["rst_p85"][None, nz_1m])) * 100.0)

    n_s_1m = len(vs_1m)
    rs_1m = n_s_1m if abs(float(vs_1m[-1])) > 1e-9 else n_s_1m - 1
    bare_summary = {
        "n_heldout_pairs": len(bs_ho),
        "RESET_outward_C2C_coverage_static_mc_pct": cov_1m_static,
        "RESET_outward_C2C_coverage_intrinsic_jump_pct": cov_1m_jump,
        "measured_reset_outward_micro_jumps": jump_micro_metrics(g_emp_1m, valid_1m_out),
        "static_mc_reset_outward_micro_jumps": jump_micro_metrics(
            np.c_[mc_1m_static["g_samples"][:, rs_1m], mc_1m_static["g_samples"][:, rs_1m + 1 : rs_1m + 1 + apr_1m]], valid_1m_out
        ),
        "intrinsic_jump_reset_outward_micro_jumps": jump_micro_metrics(
            np.c_[mc_1m_jump["g_samples"][:, rs_1m], mc_1m_jump["g_samples"][:, rs_1m + 1 : rs_1m + 1 + apr_1m]], valid_1m_out
        ),
    }

    print("[2/4] Evaluating Static-MC vs Intrinsic Markov Jump Kinetics across 0.9 V, 1.1 V (zero-shot), 1.3 V...", flush=True)
    s09, r09 = groups[("1T1M", 0.9, "SET")][:100], groups[("1T1M", 0.9, "RESET")][:100]
    s11, r11 = groups[("1T1M", 1.1, "SET")][:50], groups[("1T1M", 1.1, "RESET")][:50]
    s13, r13 = groups[("1T1M", 1.3, "SET")][:101], groups[("1T1M", 1.3, "RESET")][:101]

    sum_09_tr, _ = evaluate_cohort_comparison("0p9V_train_first_70", 0.9, s09[:70], r09[:70], core, static_mc, stoch_jump, nmos, rev_fn, 10)
    sum_09_ho, pack_09_ho = evaluate_cohort_comparison("0p9V_heldout_last_30", 0.9, s09[70:], r09[70:], core, static_mc, stoch_jump, nmos, rev_fn, 11)
    sum_09_all, pack_09_all = evaluate_cohort_comparison("0p9V_full_100", 0.9, s09, r09, core, static_mc, stoch_jump, nmos, rev_fn, 0)
    sum_11_zs, pack_11_zs = evaluate_cohort_comparison("1p1V_fig2c_zeroshot_50", 1.1, s11, r11, core, static_mc, stoch_jump, nmos, rev_fn, 1)
    sum_13_tr, _ = evaluate_cohort_comparison("1p3V_train_first_70", 1.3, s13[:70], r13[:70], core, static_mc, stoch_jump, nmos, rev_fn, 20)
    sum_13_ho, pack_13_ho = evaluate_cohort_comparison("1p3V_heldout_last_31", 1.3, s13[70:], r13[70:], core, static_mc, stoch_jump, nmos, rev_fn, 21)
    sum_13_all, pack_13_all = evaluate_cohort_comparison("1p3V_full_101", 1.3, s13, r13, core, static_mc, stoch_jump, nmos, rev_fn, 2)

    # =========================================================================
    # FIGURE 0: Empirical vs Analytical State-Dependent Jump Probabilities (2x3)
    # =========================================================================
    print("[3/4] Extracting 2D empirical phase-space jump map & rendering 3 diagnostic figures...", flush=True)
    fc_13, rc_13 = pack_13_all["fc"], pack_13_all["rc"]
    aps_13, apr_13 = pack_13_all["aps"], pack_13_all["apr"]

    # Collect (V_app_signed, G_t, |Delta ln G|) across training 1.3 V [:70] SET outward + RESET outward
    v_emp_pts, g_emp_pts, dl_emp_pts = [], [], []
    for s_c in s13[:70]:
        gt, _ = invert_trace_g(core, s_c.voltage[: aps_13 + 1], s_c.current[: aps_13 + 1], fc_13, +1, lam=1.01)
        ok = np.isfinite(gt[:-1]) & np.isfinite(gt[1:]) & (s_c.voltage[:aps_13] <= 2.4)
        v_emp_pts.append(s_c.voltage[:aps_13][ok])
        g_emp_pts.append(gt[:-1][ok])
        dl_emp_pts.append(np.diff(np.log(gt))[ok])
    for r_c in r13[:70]:
        gt, _ = invert_trace_g(core, r_c.voltage[: apr_13 + 1], r_c.current[: apr_13 + 1], rc_13, -1, lam=1.0)
        ok = np.isfinite(gt[:-1]) & np.isfinite(gt[1:])
        v_emp_pts.append(-np.abs(r_c.voltage[:apr_13][ok]))
        g_emp_pts.append(gt[:-1][ok])
        dl_emp_pts.append(np.diff(np.log(gt))[ok])
    v_emp_all = np.concatenate(v_emp_pts)
    g_emp_all = np.concatenate(g_emp_pts)
    dl_emp_all = np.concatenate(dl_emp_pts)

    fig0, axes0 = plt.subplots(2, 3, figsize=(15.6, 9.2), layout="constrained")

    # (a) Empirical 2D phase-space jump probability P(|Delta ln G| >= 0.30 | V_app, G)
    ax = axes0[0, 0]
    v_edges = np.linspace(-1.50, 2.40, 27)
    lg_edges = np.linspace(-10.2, -3.8, 23)
    emp_jump_map = np.full((len(lg_edges) - 1, len(v_edges) - 1), np.nan)
    lg_emp = np.log10(np.maximum(g_emp_all, 1e-15))
    for iv_i in range(len(v_edges) - 1):
        for ig_i in range(len(lg_edges) - 1):
            m_cell = (v_emp_all >= v_edges[iv_i]) & (v_emp_all < v_edges[iv_i + 1]) & (lg_emp >= lg_edges[ig_i]) & (lg_emp < lg_edges[ig_i + 1])
            if int(np.sum(m_cell)) >= 6:
                emp_jump_map[ig_i, iv_i] = float(np.mean(np.abs(dl_emp_all[m_cell]) >= 0.30))
    im_a = ax.pcolormesh(v_edges, 10 ** lg_edges, emp_jump_map, cmap="YlOrRd", vmin=0.0, vmax=0.55, shading="flat")
    ax.set_yscale("log")
    ax.axvline(0.0, color="#334155", ls=":", lw=1.0)
    ax.set_xlabel("有符号端口电压 V_app (V)")
    ax.set_ylabel("当前内在电导状态 G(t) (S)")
    ax.set_title("① 实测经验跳变概率 P(|ΔlnG| ≥ 0.30 | V, G)\n(1.3 V 训练集 70 圈逐点反演, Δt = 20 ms)", fontsize=9.8, weight="bold")
    fig0.colorbar(im_a, ax=ax, label="20 ms 单步大跳变概率")

    # (b) Analytical Markov transition kernel map P(|Delta ln G| >= 0.30 | V_app, G)
    ax = axes0[0, 1]
    v_centers = 0.5 * (v_edges[:-1] + v_edges[1:])
    g_centers = 10 ** (0.5 * (lg_edges[:-1] + lg_edges[1:]))
    mod_jump_map = np.zeros((len(g_centers), len(v_centers)))
    pin_13 = stoch_jump.defect_pinning_factor(pack_13_all["g0"][:70])
    for iv_i, vc in enumerate(v_centers):
        ker = stoch_jump.query_transition_kernel(
            float(vc), g_centers, lam_state=1.0, dt_s=0.020, fwd_1t=fc_13, rev_1t=rc_13, pin_fac=pin_13, major_jump_lnG=0.30
        )
        mod_jump_map[:, iv_i] = np.clip(ker["P_major_up_jump"] + ker["P_major_down_jump"], 0.0, 1.0)
    im_b = ax.pcolormesh(v_edges, 10 ** lg_edges, mod_jump_map, cmap="YlOrRd", vmin=0.0, vmax=0.55, shading="flat")
    ax.set_yscale("log")
    ax.axvline(0.0, color="#334155", ls=":", lw=1.0)
    ax.set_xlabel("有符号端口电压 V_app (V)")
    ax.set_ylabel("当前内在电导状态 G(t) (S)")
    ax.set_title("② 模型解析一步转移核 P(|ΔlnG| ≥ 0.30 | V, G)\n(query_transition_kernel 闭式计算, Δt = 20 ms)", fontsize=9.8, weight="bold")
    fig0.colorbar(im_b, ax=ax, label="20 ms 单步大跳变概率")

    # (c) Mechanism-specific conditional event probabilities given 3 representative internal states G(t)
    ax = axes0[0, 2]
    v_scan = np.linspace(-1.60, 2.40, 161)
    g_probes = np.array([5.0e-9, 2.5e-7, 1.2e-5])  # 5 nS (HRS), 0.25 uS (sub-consolidated soft bridge), 12 uS (LRS filament)
    p_grow_5n, p_snap_025u, p_peel_025u, p_peel_12u = [], [], [], []
    for vv in v_scan:
        kq = stoch_jump.query_transition_kernel(float(vv), g_probes, dt_s=0.050, fwd_1t=fc_13, rev_1t=rc_13, pin_fac=pin_13)
        p_grow_5n.append(float(kq["P_grow_event"][0]))
        p_snap_025u.append(float(kq["P_snap_event"][1]))
        p_peel_025u.append(float(kq["P_peel_event"][1]))
        p_peel_12u.append(float(kq["P_peel_event"][2]))
    ax.plot(v_scan, p_grow_5n, color="#0f766e", lw=2.3, label="成丝生长 P_grow (已知 G = 5 nS 高阻态)")
    ax.plot(v_scan, p_snap_025u, color="#d97706", lw=2.2, ls="--", label="张力断颈 P_snap (已知 G = 0.25 µS 弱软桥)")
    ax.plot(v_scan, p_peel_025u, color="#7c3aed", lw=2.0, ls="-.", label="反偏剥落 P_peel (已知 G = 0.25 µS 弱软桥)")
    ax.plot(v_scan, p_peel_12u, color="#dc2626", lw=2.3, label="壳层剥落 P_peel (已知 G = 12 µS 多通道态)")
    ax.axvline(0.0, color="#64748b", ls=":", lw=1.0)
    ax.set_ylim(-0.02, 1.03)
    ax.set_xlim(-1.60, 2.40)
    ax.set_xlabel("当前施加端口电压 V_app (V)")
    ax.set_ylabel("未来 Δt = 50 ms 内事件发生概率")
    ax.set_title("③ 给定当前内在状态 G(t) 的三类微观事件发生概率\n(直接回答：多大概率长细丝 / 断颈 / 壳层剥落)", fontsize=9.8, weight="bold")
    ax.legend(fontsize=7.6, loc="center left", framealpha=0.92)
    ax.grid(alpha=0.22)

    # (d) Step-jump log-conductance density P(Delta ln G) on 1.1 V zero-shot RESET outward
    ax = axes0[1, 0]
    apr_11 = pack_11_zs["apr"]
    g_emp_11 = np.stack([invert_trace_g(core, r.voltage[: apr_11 + 1], r.current[: apr_11 + 1], pack_11_zs["rc"], -1)[0] for r in r11])
    val_11 = (np.abs(pack_11_zs["vr"][: apr_11 + 1]) >= 0.15) & np.all(np.isfinite(g_emp_11), axis=0)
    idx_11 = np.flatnonzero(val_11)
    dl_11_emp = np.diff(np.log(g_emp_11[:, idx_11]), axis=1).ravel()

    n_s_11 = len(pack_11_zs["vs"])
    rs_11 = n_s_11 if abs(float(pack_11_zs["vs"][-1])) > 1e-9 else n_s_11 - 1
    mc11_st = pack_11_zs["mc"]["static_mc_v60"]["C2C"]["g_samples"]
    mc11_jp = pack_11_zs["mc"]["intrinsic_jump_v60"]["C2C"]["g_samples"]
    g11_st = np.c_[mc11_st[:, rs_11], mc11_st[:, rs_11 + 1 : rs_11 + 1 + apr_11]]
    g11_jp = np.c_[mc11_jp[:, rs_11], mc11_jp[:, rs_11 + 1 : rs_11 + 1 + apr_11]]
    dl_11_st = np.diff(np.log(np.maximum(g11_st[:, idx_11], 1e-15)), axis=1).ravel()
    dl_11_jp = np.diff(np.log(np.maximum(g11_jp[:, idx_11], 1e-15)), axis=1).ravel()

    bins_dl = np.linspace(-1.6, 0.8, 49)
    ax.hist(dl_11_emp, bins=bins_dl, density=True, color="#475569", alpha=0.35, label=f"实测单步跳变 (峰度={stats.kurtosis(dl_11_emp):.1f})")
    ax.hist(dl_11_st, bins=bins_dl, density=True, histtype="step", color="#dc2626", lw=2.0, ls="--", label=f"旧静态参数 MC (峰度={stats.kurtosis(dl_11_st):.1f}, 过度光滑)")
    ax.hist(dl_11_jp, bins=bins_dl, density=True, histtype="step", color="#0f766e", lw=2.3, label=f"内生跳变动力学 (峰度={stats.kurtosis(dl_11_jp):.1f}, 重尾还原)")
    ax.set_yscale("log")
    ax.set_ylim(2e-3, 3e1)
    ax.set_xlabel("单步 (20 ms) 电导对数跳变 Δln G")
    ax.set_ylabel("概率密度 (对数坐标)")
    ax.set_title("④ 零样本 1.1 V RESET 单步跳变重尾谱检验", fontsize=9.8, weight="bold")
    ax.legend(fontsize=7.7, loc="upper left")
    ax.grid(alpha=0.22, which="both")

    # (e) Emergent shot-noise scaling sigma(Delta ln G | G) vs conductance G
    ax = axes0[1, 1]
    g_bins = np.geomspace(2.0e-9, 8.0e-5, 9)
    g_mids, sd_emp_b, sd_jp_b, sd_st_b = [], [], [], []
    neg_emp = v_emp_all < -0.15
    g_neg_emp, dl_neg_emp = g_emp_all[neg_emp], dl_emp_all[neg_emp]

    rs_13 = len(pack_13_all["vs"]) if abs(float(pack_13_all["vs"][-1])) > 1e-9 else len(pack_13_all["vs"]) - 1
    mc13_jp = pack_13_all["mc"]["intrinsic_jump_v60"]["C2C"]["g_samples"]
    mc13_st = pack_13_all["mc"]["static_mc_v60"]["C2C"]["g_samples"]
    g13_jp_r = np.c_[mc13_jp[:, rs_13], mc13_jp[:, rs_13 + 1 : rs_13 + 1 + apr_13]][:, 8:]
    g13_st_r = np.c_[mc13_st[:, rs_13], mc13_st[:, rs_13 + 1 : rs_13 + 1 + apr_13]][:, 8:]
    dl13_jp = np.diff(np.log(np.maximum(g13_jp_r, 1e-15)), axis=1).ravel()
    g13_jp_f = g13_jp_r[:, :-1].ravel()
    dl13_st = np.diff(np.log(np.maximum(g13_st_r, 1e-15)), axis=1).ravel()
    g13_st_f = g13_st_r[:, :-1].ravel()

    for b_i in range(len(g_bins) - 1):
        m_e = (g_neg_emp >= g_bins[b_i]) & (g_neg_emp < g_bins[b_i + 1])
        m_j = (g13_jp_f >= g_bins[b_i]) & (g13_jp_f < g_bins[b_i + 1])
        m_s = (g13_st_f >= g_bins[b_i]) & (g13_st_f < g_bins[b_i + 1])
        if np.sum(m_e) >= 20 and np.sum(m_j) >= 20:
            g_mids.append(float(np.sqrt(g_bins[b_i] * g_bins[b_i + 1])) * 1e6)
            sd_emp_b.append(float((np.quantile(dl_neg_emp[m_e], 0.85) - np.quantile(dl_neg_emp[m_e], 0.15)) / 2.073))
            sd_jp_b.append(float((np.quantile(dl13_jp[m_j], 0.85) - np.quantile(dl13_jp[m_j], 0.15)) / 2.073))
            sd_st_b.append(float((np.quantile(dl13_st[m_s], 0.85) - np.quantile(dl13_st[m_s], 0.15)) / 2.073) if np.sum(m_s) >= 10 else np.nan)

    ax.plot(g_mids, sd_emp_b, "o-", color="#0f172a", lw=2.2, label="实测反演单步涨落 IQR-σ(ΔlnG | G)")
    ax.plot(g_mids, sd_jp_b, "s-", color="#0f766e", lw=2.2, label="内生生灭跳变自然涌现标度")
    ax.plot(g_mids, sd_st_b, "^--", color="#dc2626", lw=1.8, label="旧静态参数 MC (仅确定性漂移斜率)")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("当前细丝电导 G (µS)")
    ax.set_ylabel("20 ms 单步对数电导涨落幅度")
    ax.set_title("⑤ 多通道散粒噪声标度：细丝越粗单步相对跳变越小", fontsize=9.8, weight="bold")
    ax.legend(fontsize=7.6, loc="lower left")
    ax.grid(alpha=0.22, which="both")

    # (f) Cumulative 50%-conductance RESET rupture probability P(V_G50 <= |V_app|) across gates
    ax = axes0[1, 2]
    for gv_c, pk_c, col_c, lbl_c in [
        (1.1, pack_11_zs, "#0f766e", "1.1 V (零样本)"),
        (1.3, pack_13_all, "#b45309", "1.3 V (101 圈)"),
    ]:
        vr_c = np.abs(pk_c["vr"][: pk_c["apr"] + 1])
        # Empirical V_G50 CDF using inverted internal state G(|V|) <= 0.5 * G_entry(0.15-0.30 V)
        def _cdf_g50(i_mat, v_vec, rc_curve):
            v50s = []
            m = v_vec >= 0.15
            vv = v_vec[m]
            m_ref = (vv >= 0.15) & (vv <= 0.32)
            for row in i_mat:
                gt, _ = invert_trace_g(core, vv, row[m], rc_curve, -1, v_min=0.12)
                g_ref = float(np.nanmedian(gt[m_ref]))
                post = np.flatnonzero((vv >= 0.32) & (gt <= 0.5 * g_ref))
                v50s.append(float(vv[int(post[0])]) if post.size else np.inf)
            v50s = np.asarray(v50s)
            return np.array([np.mean(v50s <= x) for x in vv]), vv

        cdf_e, vv_e = _cdf_g50(pk_c["obs_r"][:, : pk_c["apr"] + 1], vr_c, pk_c["rc"])
        cdf_j, _ = _cdf_g50(pk_c["mc"]["intrinsic_jump_v60"]["D2D_plus_C2C"]["rst_samples"][:, : pk_c["apr"] + 1], vr_c, pk_c["rc"])
        ax.plot(vv_e, cdf_e, color=col_c, lw=2.2, ls="-", label=f"实测 {lbl_c} 断裂累积概率")
        ax.plot(vv_e, cdf_j, color=col_c, lw=2.1, ls="--", label=f"内生跳变预测 {lbl_c}")
    ax.set_ylim(-0.03, 1.03)
    ax.set_xlim(0.12, 1.68)
    ax.set_xlabel("外加反向端口电压幅值 |V_app| (V)")
    ax.set_ylabel("电导衰减 ≥ 50% 的累积发生概率")
    ax.set_title("⑥ 细丝半衰断裂累积概率曲线 P(G ≤ 0.5 G_max | |V|)", fontsize=9.8, weight="bold")
    ax.legend(fontsize=7.6, loc="lower right")
    ax.grid(alpha=0.22)

    fig0.suptitle(
        "Iteration 2026-12-13-01 | 从『静态置信包络』到『状态依赖内生随机跳变动力学』：一步转移概率与微观跳变谱验证",
        fontsize=12.0,
        weight="bold",
    )
    fig0.savefig(output_dir / "00_state_dependent_jump_probabilities_and_hazards.png", dpi=200)
    plt.close(fig0)

    # =========================================================================
    # FIGURE 1: Single-Trajectory Realism & Mid-Sweep Conditional Branching (2x2)
    # =========================================================================
    fig1, axes1 = plt.subplots(2, 2, figsize=(13.6, 8.8), layout="constrained")

    # (a) Single-cycle RESET trajectory comparison on 1.1 V Fig. 2c zero-shot
    ax = axes1[0, 0]
    vr11_abs = np.abs(pack_11_zs["vr"][: apr_11 + 1])
    sl_11 = vr11_abs > 0.04
    ax.plot(vr11_abs[sl_11], pack_11_zs["obs_r"][7, : apr_11 + 1][sl_11] * 1e6, color="#0f172a", lw=1.9, label="实测单圈轨迹 (#11, 含真实台阶与抖动)")
    ax.plot(vr11_abs[sl_11], pack_11_zs["obs_r"][22, : apr_11 + 1][sl_11] * 1e6, color="#475569", lw=1.5, alpha=0.8, label="实测单圈轨迹 (#26)")
    ax.plot(
        vr11_abs[sl_11],
        pack_11_zs["mc"]["static_mc_v60"]["C2C"]["rst_samples"][3, : apr_11 + 1][sl_11] * 1e6,
        color="#dc2626",
        ls="--",
        lw=2.0,
        label="旧静态参数 MC 单条 (确定性光滑假轨迹)",
    )
    ax.plot(
        vr11_abs[sl_11],
        pack_11_zs["mc"]["intrinsic_jump_v60"]["C2C"]["rst_samples"][3, : apr_11 + 1][sl_11] * 1e6,
        color="#0f766e",
        lw=1.9,
        label="新内生跳变模型单条 (#A, 真实台阶剥落)",
    )
    ax.plot(
        vr11_abs[sl_11],
        pack_11_zs["mc"]["intrinsic_jump_v60"]["C2C"]["rst_samples"][14, : apr_11 + 1][sl_11] * 1e6,
        color="#0284c7",
        lw=1.6,
        alpha=0.88,
        label="新内生跳变模型单条 (#B)",
    )
    ax.set_yscale("log")
    ax.set_xlabel("RESET 去程端口电压 |V_app| (V)")
    ax.set_ylabel("电流幅值 |I| (µA)")
    ax.set_title("① 单条轨迹形态真实度对照 (1.1 V 零样本 RESET 去程)\n静态参数 MC 绝对光滑 vs 内生跳变还原离散剥落台阶", fontsize=9.8, weight="bold")
    ax.legend(fontsize=7.6, loc="lower left")
    ax.grid(alpha=0.22, which="both")

    # (b) Bare 1M single-cycle critical-neck snap rupture realism
    ax = axes1[0, 1]
    rv1m_abs = np.abs(rv_1m[: apr_1m + 1])
    sl_1m = rv1m_abs > 0.04
    ax.plot(rv1m_abs[sl_1m], obs_r_1m[2, : apr_1m + 1][sl_1m] * 1e6, color="#0f172a", lw=2.0, label="实测裸 1M 留出单圈 (金属段平滑→缩颈雪崩跳变)")
    ax.plot(rv1m_abs[sl_1m], mc_1m_static["rst_samples"][2, : apr_1m + 1][sl_1m] * 1e6, color="#dc2626", ls="--", lw=1.9, label="旧静态参数 MC 单条 (全程无台阶光滑衰减)")
    ax.plot(rv1m_abs[sl_1m], mc_1m_jump["rst_samples"][2, : apr_1m + 1][sl_1m] * 1e6, color="#0f766e", lw=2.0, label="内生跳变模型单条 (金属段低噪→微西门子突发断颈)")
    ax.set_yscale("log")
    ax.set_ylim(2e-2, 1.5e4)
    ax.set_xlabel("裸 1M RESET 去程电压 |V_app| (V)")
    ax.set_ylabel("电流幅值 |I| (µA)")
    ax.set_title("② 裸 1M 单圈临界缩颈雪崩断裂 (留出集)\n自动涌现『粗金属塞平滑、细颈区大台阶跳变』", fontsize=9.8, weight="bold")
    ax.legend(fontsize=7.6, loc="upper right")
    ax.grid(alpha=0.22, which="both")

    # (c) Mid-sweep conditional branching forecast 1: SET halfway in pre-breakdown HRS at V = +0.95 V, known G(t0) = 0.40 nS
    ax = axes1[1, 0]
    fc_11, rc_11 = pack_11_zs["fc"], pack_11_zs["rc"]
    vs_11_out = pack_11_zs["vs"][: pack_11_zs["aps"] + 1]
    k_mid_set = int(np.argmin(np.abs(vs_11_out - 0.95)))
    g_mid_set = 4.0e-10
    # History before t0 (single deterministic/observed prefix)
    i_hist_set, _, _, _ = core.solve_circuit(vs_11_out[: k_mid_set + 1], np.full(k_mid_set + 1, g_mid_set), 1.0, core._prep_1t(fc_11), None)
    fc_set_br = stoch_jump.forecast_from_mid_state(
        vs_11_out[k_mid_set:],
        g_current=g_mid_set,
        lam_current=1.0,
        g_hrs_floor=3.0e-10,
        fwd_1t=fc_11,
        rev_1t=rc_11,
        n_futures=128,
        pin_fac=1.0,
        seed=20261220,
    )
    v_rem_s = fc_set_br["v_remaining"]
    ax.plot(vs_11_out[1 : k_mid_set + 1], np.abs(i_hist_set[1:]), color="#0f172a", lw=2.4, label="t ≤ t0 已知历史轨迹")
    ax.scatter([vs_11_out[k_mid_set]], [abs(float(i_hist_set[-1]))], color="#dc2626", s=55, zorder=6, label="锁定当前状态 (V=0.95 V, G=0.40 nS)")
    ax.fill_between(v_rem_s, fc_set_br["i_p15"], fc_set_br["i_p85"], color="#0f766e", alpha=0.22, label="条件随机未来 p15–p85 扇面 (128 条)")
    for tr_i in (1, 7, 15, 28, 41, 55):
        ax.plot(v_rem_s, fc_set_br["current_samples"][tr_i], color="#0f766e", lw=0.85, alpha=0.58)
    ax.plot(v_rem_s, fc_set_br["i_p50"], color="#0f766e", lw=2.2, ls="--", label="条件未来中位轨迹")
    ax.set_yscale("log")
    ax.set_xlim(0.05, 2.60)
    ax.set_ylim(2e-10, 1.2e-4)
    ax.set_xlabel("SET 正向扫描电压 V_app (V)")
    ax.set_ylabel("电流幅值 |I| (A)")
    ax.set_title("③ 已知中间内在状态的条件分叉预测 (SET 成核前锁定)\n同一高阻态 (G=0.40 nS) 往后随机成丝雪崩的时刻与轨迹分叉", fontsize=9.8, weight="bold")
    ax2c = ax.twinx()
    ax2c.plot(v_rem_s, fc_set_br["P_cumulative_growth_5x"] * 100.0, color="#b45309", lw=1.9, ls=":")
    ax2c.set_ylabel("累积成丝跃迁 (G ≥ 5 G0) 概率 (%)", color="#b45309", fontsize=8.5)
    ax2c.tick_params(axis="y", colors="#b45309")
    ax2c.set_ylim(-2, 105)
    ax.legend(fontsize=7.4, loc="lower right")
    ax.grid(alpha=0.22, which="both")

    # (d) Mid-sweep conditional branching forecast 2: RESET halfway at V = -0.65 V, known G(t0) = 9.0 uS
    ax = axes1[1, 1]
    vr_13_out = -np.abs(pack_13_all["vr"][: apr_13 + 1])
    k_mid_rst = int(np.argmin(np.abs(np.abs(vr_13_out) - 0.65)))
    g_mid_rst = 9.0e-6
    i_hist_rst, _, _, _ = core.solve_circuit(vr_13_out[: k_mid_rst + 1], np.full(k_mid_rst + 1, g_mid_rst), 1.0, core._prep_1t(fc_13), core._prep_1t(rc_13))
    fc_rst_br = stoch_jump.forecast_from_mid_state(
        vr_13_out[k_mid_rst:],
        g_current=g_mid_rst,
        lam_current=1.0,
        g_hrs_floor=2.0e-9,
        fwd_1t=fc_13,
        rev_1t=rc_13,
        n_futures=128,
        pin_fac=pin_13,
        seed=20261221,
    )
    v_rem_r = np.abs(fc_rst_br["v_remaining"])
    ax.plot(np.abs(vr_13_out[1 : k_mid_rst + 1]), np.abs(i_hist_rst[1:]) * 1e6, color="#0f172a", lw=2.4, label="t ≤ t0 已知历史轨迹")
    ax.scatter([abs(float(vr_13_out[k_mid_rst]))], [abs(float(i_hist_rst[-1])) * 1e6], color="#dc2626", s=55, zorder=6, label="锁定当前状态 (|V|=0.65 V, G=9.0 µS)")
    ax.fill_between(v_rem_r, fc_rst_br["i_p15"] * 1e6, fc_rst_br["i_p85"] * 1e6, color="#7c3aed", alpha=0.20, label="条件随机剥落 p15–p85 扇面 (128 条)")
    for tr_i in (2, 9, 18, 33, 50):
        ax.plot(v_rem_r, fc_rst_br["current_samples"][tr_i] * 1e6, color="#7c3aed", lw=0.85, alpha=0.55)
    ax.plot(v_rem_r, fc_rst_br["i_p50"] * 1e6, color="#7c3aed", lw=2.2, ls="--", label="条件未来中位轨迹")
    ax.set_yscale("log")
    ax.set_xlim(0.05, 1.50)
    ax.set_ylim(8e-2, 4.5e1)
    ax.set_xlabel("RESET 反向扫描电压 |V_app| (V)")
    ax.set_ylabel("电流幅值 |I| (µA)")
    ax.set_title("④ 已知中间内在状态的条件分叉预测 (RESET 半途锁定)\n同一状态 (G=9.0 µS) 后续何时发生壳层剥落与断颈", fontsize=9.8, weight="bold")
    ax2d = ax.twinx()
    ax2d.plot(v_rem_r, fc_rst_br["P_cumulative_rupture_2x"] * 100.0, color="#b45309", lw=1.9, ls=":")
    ax2d.set_ylabel("累积半衰断裂 (G ≤ 0.5 G0) 概率 (%)", color="#b45309", fontsize=8.5)
    ax2d.tick_params(axis="y", colors="#b45309")
    ax2d.set_ylim(-2, 105)
    ax.legend(fontsize=7.4, loc="lower left")
    ax.grid(alpha=0.22, which="both")

    fig1.suptitle(
        "Iteration 2026-12-13-01 | 单条随机跳变轨迹真实度与『给定当前内在状态』的马尔可夫条件分叉预测",
        fontsize=12.0,
        weight="bold",
    )
    fig1.savefig(output_dir / "01_single_trajectory_realism_and_conditional_branching.png", dpi=200)
    plt.close(fig1)

    # =========================================================================
    # FIGURE 2: Blind Held-Out & Zero-Shot Emergent Ensemble Comparison (1x4)
    # =========================================================================
    fig2, axes2 = plt.subplots(1, 4, figsize=(15.6, 3.95), layout="constrained")

    # Panel 0: Bare 1M held-out
    ax = axes2[0]
    aps_1m = int(np.argmax(vs_1m))
    ms15_b, ms50_b, ms85_b = np.quantile(obs_s_1m, [0.15, 0.50, 0.85], axis=0)
    mr15_b, mr50_b, mr85_b = np.quantile(obs_r_1m, [0.15, 0.50, 0.85], axis=0)
    for is_ret, sl in [(False, slice(1, aps_1m + 1)), (True, slice(aps_1m, len(vs_1m)))]:
        idx = np.arange(len(vs_1m))[sl]
        idx = idx[vs_1m[idx] > 0.04]
        ls = "--" if is_ret else "-"
        ax.fill_between(vs_1m[idx], ms15_b[idx], ms85_b[idx], color="#94a3b8", alpha=0.24)
        ax.fill_between(vs_1m[idx], mc_1m_jump["set_p15"][idx], mc_1m_jump["set_p85"][idx], color="#0f766e", alpha=0.20)
        ax.plot(vs_1m[idx], ms50_b[idx], color="#0f172a", lw=1.4, ls=ls)
        ax.plot(vs_1m[idx], mc_1m_jump["set_p50"][idx], color="#0f766e", lw=1.5, ls=ls)
    vn_b = -np.abs(rv_1m)
    for is_ret, sl in [(False, slice(1, apr_1m + 1)), (True, slice(apr_1m, len(rv_1m) - 1))]:
        idx = np.arange(len(rv_1m))[sl]
        idx = idx[np.abs(vn_b[idx]) > 0.04]
        ls = "--" if is_ret else "-"
        ax.fill_between(vn_b[idx], mr15_b[idx], mr85_b[idx], color="#94a3b8", alpha=0.24)
        ax.fill_between(vn_b[idx], mc_1m_jump["rst_p15"][idx], mc_1m_jump["rst_p85"][idx], color="#0f766e", alpha=0.20)
        ax.plot(vn_b[idx], mr50_b[idx], color="#0f172a", lw=1.4, ls=ls)
        ax.plot(vn_b[idx], mc_1m_jump["rst_p50"][idx], color="#0f766e", lw=1.5, ls=ls)
    ax.set_yscale("log")
    ax.set_ylim(1e-11, 2e-2)
    ax.set_xlim(-2.6, 5.15)
    ax.set_title(f"(a) 裸 1M 盲测留出 (8 对)\n去程覆盖: 静态 {cov_1m_static:.1f}% → 内生 {cov_1m_jump:.1f}%", fontsize=9.2, weight="bold")
    ax.set_xlabel("外加电压 V_app (V)")
    ax.set_ylabel("电流幅值 |I| (A)")
    ax.grid(alpha=0.20, which="both")

    for ax, pk, sm, mode_k, ttl in [
        (axes2[1], pack_09_all, sum_09_all, "C2C", "(b) 1T1M Vg = 0.9 V (100 对, C2C)"),
        (axes2[2], pack_11_zs, sum_11_zs, "C2C", "(c) 1T1M Vg = 1.1 V (50 对 100%零样本)"),
        (axes2[3], pack_13_all, sum_13_all, "C2C", "(d) 1T1M Vg = 1.3 V (101 对, C2C)"),
    ]:
        vs_c, vr_c, aps_c, apr_c = pk["vs"], pk["vr"], pk["aps"], pk["apr"]
        ms15, ms50, ms85 = pk["ms_q"]
        mr15, mr50, mr85 = pk["mr_q"]
        mc_jp = pk["mc"]["intrinsic_jump_v60"][mode_k]
        mc_st = pk["mc"]["static_mc_v60"][mode_k]
        for is_ret, sl in [(False, slice(1, aps_c + 1)), (True, slice(aps_c, len(vs_c) - 1))]:
            idx = np.arange(len(vs_c))[sl]
            idx = idx[vs_c[idx] > 0.03]
            ls = "--" if is_ret else "-"
            ax.fill_between(vs_c[idx], ms15[idx], ms85[idx], color="#94a3b8", alpha=0.24)
            ax.fill_between(vs_c[idx], mc_jp["set_p15"][idx], mc_jp["set_p85"][idx], color="#0f766e", alpha=0.20)
            ax.plot(vs_c[idx], ms50[idx], color="#0f172a", lw=1.4, ls=ls)
            ax.plot(vs_c[idx], mc_st["set_p50"][idx], color="#dc2626", lw=1.1, ls=":", alpha=0.8)
            ax.plot(vs_c[idx], mc_jp["set_p50"][idx], color="#0f766e", lw=1.5, ls=ls)
        vn_c = -np.abs(vr_c)
        for is_ret, sl in [(False, slice(1, apr_c + 1)), (True, slice(apr_c, len(vr_c) - 1))]:
            idx = np.arange(len(vr_c))[sl]
            idx = idx[np.abs(vn_c[idx]) > 0.03]
            ls = "--" if is_ret else "-"
            ax.fill_between(vn_c[idx], mr15[idx], mr85[idx], color="#94a3b8", alpha=0.24)
            ax.fill_between(vn_c[idx], mc_jp["rst_p15"][idx], mc_jp["rst_p85"][idx], color="#0f766e", alpha=0.20)
            ax.plot(vn_c[idx], mr50[idx], color="#0f172a", lw=1.4, ls=ls)
            ax.plot(vn_c[idx], mc_st["rst_p50"][idx], color="#dc2626", lw=1.1, ls=":", alpha=0.8)
            ax.plot(vn_c[idx], mc_jp["rst_p50"][idx], color="#0f766e", lw=1.5, ls=ls)
        c_st = sm["models"]["static_mc_v60"][mode_k]["RESET_all_p15_p85_coverage_pct"]
        c_jp = sm["models"]["intrinsic_jump_v60"][mode_k]["RESET_all_p15_p85_coverage_pct"]
        hole_jp = sm["models"]["intrinsic_jump_v60"][mode_k]["SET_hysteresis_hole_0p50V_ratio"]
        ax.set_yscale("log")
        ax.set_ylim(2e-12, 2.5e-4)
        ax.set_xlim(-1.80, 5.15)
        ax.set_title(f"{ttl}\nRST覆盖: 静态 {c_st:.1f}% → 内生 {c_jp:.1f}% | SET洞 {hole_jp:.0f}×", fontsize=9.0, weight="bold")
        ax.set_xlabel("外加电压 V_app (V)")
        ax.grid(alpha=0.20, which="both")

    leg2 = [
        Line2D([], [], color="#0f172a", lw=1.6, label="实测 p50 (实线去/虚线回)"),
        Patch(facecolor="#94a3b8", alpha=0.30, label="实测 p15–p85"),
        Line2D([], [], color="#0f766e", lw=1.7, label="内生跳变动力学 p50"),
        Patch(facecolor="#0f766e", alpha=0.25, label="内生跳变涌现 p15–p85"),
        Line2D([], [], color="#dc2626", lw=1.3, ls=":", label="旧静态参数 MC p50"),
    ]
    fig2.legend(handles=leg2, loc="outside upper center", ncol=5, frameon=False, fontsize=8.8)
    fig2.savefig(output_dir / "02_emergent_ensemble_blind_comparison.png", dpi=200)
    plt.close(fig2)

    wb_names = [
        "1R数据.xlsx",
        "裸RRESET.xlsx",
        "0.9V栅压.xlsx",
        "0.9V栅压RESET.xlsx",
        "1T1M写入.xlsx",
        "1T1M擦除.xlsx",
        "1.3V栅压.xlsx",
        "1.3V栅压RESET.xlsx",
    ]
    provenance = {fn: sha256_file(REPO_ROOT / fn) for fn in wb_names if (REPO_ROOT / fn).exists()}

    # Sample query_transition_kernel snapshot table for direct inspection in JSON
    sample_queries = {}
    for desc, vq, gq in [
        ("HRS_pre_SET_at_p1p85V_5nS", +1.85, 5.0e-9),
        ("SubConsolidated_SoftBridge_at_p0p05V_250nS", +0.05, 2.5e-7),
        ("Consolidated_LRS_at_m0p95V_12uS", -0.95, 1.2e-5),
    ]:
        kq = stoch_jump.query_transition_kernel(vq, np.array([gq]), dt_s=0.020, fwd_1t=fc_13, rev_1t=rc_13, pin_fac=pin_13)
        sample_queries[desc] = {k: float(val[0]) for k, val in kq.items()}

    payload = {
        "iteration": "2026-12-13-01",
        "version": "IntrinsicStochasticV60 (State-Dependent Markov Jump-Kinetic / Birth-Death-Coordination Process)",
        "core_12_parameters_frozen_from_v60": core.to_dict(),
        "intrinsic_jump_config": stoch_jump.to_config_dict(),
        "data_sha256_provenance": provenance,
        "sample_20ms_conditional_transition_queries_1p3V": sample_queries,
        "mid_sweep_branching_examples": {
            "SET_1p1V_from_0p95V_0p40nS_end_prob_5x_growth": float(fc_set_br["P_cumulative_growth_5x"][-1]),
            "RESET_1p3V_from_m0p65V_9uS_end_prob_2x_rupture": float(fc_rst_br["P_cumulative_rupture_2x"][-1]),
            "RESET_1p3V_from_m0p65V_9uS_end_G_p15_p50_p85_uS": [
                float(fc_rst_br["g_p15"][-1] * 1e6),
                float(fc_rst_br["g_p50"][-1] * 1e6),
                float(fc_rst_br["g_p85"][-1] * 1e6),
            ],
        },
        "bare_1m_heldout_last_8": bare_summary,
        "1t1m_cohorts": {
            "0p9V_train_first_70": sum_09_tr,
            "0p9V_heldout_last_30": sum_09_ho,
            "0p9V_full_100": sum_09_all,
            "1p1V_fig2c_zeroshot_50": sum_11_zs,
            "1p3V_train_first_70": sum_13_tr,
            "1p3V_heldout_last_31": sum_13_ho,
            "1p3V_full_101": sum_13_all,
        },
        "runtime_seconds": float(time.time() - t0),
    }
    out_json = output_dir / "iteration_2026_12_13_01_results.json"
    out_json.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[4/4] Done in {time.time() - t0:.1f}s -> {out_json}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--output-dir", type=Path, default=OUT_DIR_DEFAULT)
    args = ap.parse_args()
    run_experiment(args.output_dir)
