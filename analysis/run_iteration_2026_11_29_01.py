"""End-to-end calibration, cross-device full-loop verification, and archiving for Iteration 2026-11-29-01 (v4.5).

Validates the 12-parameter quantum-partitioned closed-loop unified ODE model (v4.5) against
v4.1, v4.2, v4.3, and v4.4 across all held-out benchmarks AND full-loop cross-device (-1.70 V) RESET:
1. Zero-shot 15-group cross-cell full-loop (SET + -1.70 V RESET) generalization (2,156 scans);
2. Exact C^0 & C^1/C^2 zero-bias handoff audit & step-refinement invariance across all 8 groups;
3. Held-out SET across Bare 1M + 7 gates (0.9-1.5 V, 288,608 points) + +0.25 V readback;
4. Held-out closed-cycle SET -> RESET (outward + return + all, 104,740 points) across all 8 groups;
5. Zero-shot IV41 5.0 V SET outward & return.
"""
from __future__ import annotations

import os

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl")

from dataclasses import asdict
from hashlib import sha256
import json
from pathlib import Path
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

plt.rcParams["font.sans-serif"] = ["PingFang HK", "Heiti TC", "Songti SC", "Arial Unicode MS", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
import numpy as np
from scipy.optimize import minimize

from analysis import refit_iv41 as iv
from analysis import validate_joint_gap_set as joint
from analysis.et_two_channel_model import StandaloneNMOS
from analysis.unified_compact_v43 import UnifiedCompactV43
from analysis.unified_compact_v44 import NMOS_GATE_OFFSET_V, UnifiedCompactV44
from analysis.unified_compact_v45 import UnifiedCompactV45
from vulcan2d import validate_shared_device as shared
from vulcan2d.transistor import load_reverse_lookup

REPO_ROOT = Path(__file__).resolve().parents[1]
HANDOFF_DATA_ROOT = REPO_ROOT.parent / "VULCAN-2D-handoff-2026-11-24"
CACHE_DIR = REPO_ROOT.parent / "outputs" / "vulcan-handoff" / "iv41_cache"
WORKBOOK_IV41 = Path("/Users/sujiangyu/Desktop/VULCAN-2D/不同栅压_原始曲线数据.xlsx")
AUDIT_V41_DIR = REPO_ROOT.parent / "outputs" / "VULCAN-2D-v4.1-只读测评-2026-11-27"
ITER06_JSON = (
    REPO_ROOT
    / "docs"
    / "model-exploration"
    / "iterations"
    / "2026-11-27-01-回程坍塌与全自动整圈交接"
    / "iteration_2026_11_27_01_results.json"
)
ITER07_JSON = (
    REPO_ROOT
    / "docs"
    / "model-exploration"
    / "iterations"
    / "2026-11-27-02-十二参数精简整圈闭环模型"
    / "iteration_2026_11_27_02_results.json"
)
ITER08_JSON = (
    REPO_ROOT
    / "docs"
    / "model-exploration"
    / "iterations"
    / "2026-11-28-01-零偏连续无分段统一状态方程"
    / "iteration_2026_11_28_01_results.json"
)
EVIDENCE_DIR = REPO_ROOT / "docs" / "model-exploration" / "evidence"
ITER09_DIR = (
    REPO_ROOT
    / "docs"
    / "model-exploration"
    / "iterations"
    / "2026-11-29-01-量子通道拆分与闭环高阻态跨器件RESET修复"
)


def sha256_file(path: Path) -> str:
    h = sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def read_i_at(v: np.ndarray, i: np.ndarray, target_v: float, branch: str) -> float:
    ap = int(np.argmax(np.abs(v)))
    if branch == "outward":
        vx, ix = np.abs(v[: ap + 1]), np.abs(i[: ap + 1])
    else:
        vx, ix = np.abs(v[ap:][::-1]), np.abs(i[ap:][::-1])
    uv, ui = np.unique(vx, return_index=True)
    return max(float(np.interp(target_v, uv, ix[ui])), 1.0e-14)


def rmse(pred: np.ndarray, meas: np.ndarray, mask: np.ndarray) -> float | None:
    if not np.any(mask):
        return None
    r = np.maximum(pred[mask], 1.0e-18) / np.maximum(meas[mask], 1.0e-18)
    return float(np.sqrt(np.mean(np.log10(r) ** 2)))


def suffix(meta: list) -> int:
    name = meta[7]
    return int(name.rsplit("@", 1)[1]) if "@" in name else 1


def calibrate_v45(
    train_set: dict,
    iv41_cohorts: dict,
    bare_set_tr: list,
    bare_rst_tr: list,
    fwd_1t_fn,
    rev_1t_fn,
    v44_params: dict[str, float],
) -> tuple[np.ndarray, float, int]:
    """Joint closed-loop calibration strictly on training splits (zero held-out or cross-cell leakage)."""
    set_blocks = []
    set_sub_idx = {}
    for name, (items, circuit) in train_set.items():
        bare = name == "1M"
        if not bare:
            sub = np.linspace(0, len(items) - 1, min(10, len(items)), dtype=int)
            set_sub_idx[float(name)] = sub
            items = [items[i] for i in sub]
        voltage, actual, mask_gt055, init_g05 = joint.observations(items, circuit)
        raw_unclamped = np.stack([row.masks["use_unclamped"] for _, row, _ in items])
        ap = int(voltage.argmax())
        ret_low_mask = raw_unclamped & (np.arange(len(voltage)) > ap) & (voltage >= 0.18) & (voltage <= 0.55)

        i05_raw = (
            init_g05 * 0.50
            if bare
            else np.array([read_i_at(row.voltage, row.current, 0.50, "outward") for _, row, _ in items])
        )
        reg = joint.regions(voltage, bare)
        raw_t = []
        for k, sub_m in reg.items():
            if np.any(mask_gt055 & sub_m):
                w = 1.8 if k in ("pre_switch", "low_outward", "transition_outward") else 1.2
                raw_t.append((mask_gt055 & sub_m, w))
        if not bare and np.any(ret_low_mask):
            raw_t.append((ret_low_mask, 2.0))

        top_w = 0.28 if bare else (0.22 if name == "0.9" else 0.50 / (len(train_set) - 2))
        tot_w = sum(w for _, w in raw_t) + (3.4 if bare else 0.0)
        compiled = [
            (keep, np.log10(np.maximum(actual[keep], 1.0e-16)), w * top_w / (tot_w * keep.sum()))
            for keep, w in raw_t
        ]
        onset_info = None
        if bare:
            pts = np.array([joint.clamp_indices(voltage, r, circuit.compliance_a) for r in actual])
            idx_235 = int(np.argmin(np.abs(voltage[: ap + 1] - 2.35)))
            onset_info = (
                voltage[: ap + 1],
                voltage[pts],
                np.log10(np.maximum(actual[:, idx_235], 1.0e-15)),
                idx_235,
                3.4 * top_w / (tot_w * len(pts)),
            )
        set_blocks.append((name, voltage, bare, None if bare else float(name), i05_raw, compiled, onset_info))

    rst_blocks = [
        (
            "1M",
            bare_rst_tr[0].voltage,
            True,
            None,
            np.array([read_i_at(s.voltage, s.current, 0.25, "return") for s in bare_set_tr]),
            np.abs(np.stack([r.current for r in bare_rst_tr])),
            np.stack([r.masks["use_unclamped"] for r in bare_rst_tr]),
            0.24,
        )
    ]
    for g in (0.9, 1.0, 1.1, 1.2, 1.3):
        sr, rr = iv41_cohorts[g]["SET"], iv41_cohorts[g]["RESET"]
        sub = set_sub_idx[g]
        rst_blocks.append(
            (
                str(g),
                rr[0].voltage,
                False,
                fwd_1t_fn(g),
                np.array([read_i_at(sr[i].voltage, sr[i].current, 0.25, "return") for i in sub]),
                np.abs(np.stack([rr[i].current for i in sub])),
                np.stack([rr[i].masks["use_unclamped"] for i in sub]),
                0.76 / 5.0,
            )
        )

    p0 = np.array(
        [
            np.log(65.0),
            v44_params["beta0_per_V"],
            v44_params["beta_fil_per_V"],
            np.log(5.5e-9),
            v44_params["p_vrst_exp"],
            1.585,
            10.9,
            0.90,
            4.20,
            np.log(v44_params["R_th_10mS_K_per_W"]),
            np.log(1.30e-6),
            4.20,
        ],
        dtype=float,
    )
    bounds = [
        (np.log(20.0), np.log(68.0)),
        (6.2, 8.6),
        (0.85, 1.65),
        (np.log(2.0e-9), np.log(2.5e-8)),
        (1.50, 2.20),
        (1.42, 1.72),
        (9.2, 13.5),
        (0.55, 1.15),
        (2.2, 7.5),
        (np.log(5.0e4), np.log(5.5e5)),
        (np.log(4.0e-7), np.log(4.5e-6)),
        (1.0, 14.0),
    ]

    fc_cache = {g: UnifiedCompactV45._prep_1t(fwd_1t_fn(g)) for g in (0.9, 1.0, 1.1, 1.2, 1.3)}
    fc_raw_cache = {g: fwd_1t_fn(g) for g in (0.9, 1.0, 1.1, 1.2, 1.3)}
    rc_cache = {g: UnifiedCompactV45._prep_1t(rev_1t_fn(g)) for g in (0.9, 1.0, 1.1, 1.2, 1.3)}

    def eval_losses(p: np.ndarray) -> tuple[float, float]:
        mdl = UnifiedCompactV45(p)
        mse_s = 0.0
        g_end_map, g_base_map = {}, {}
        for key_n, voltage, bare, gv, i05_raw, compiled, onset_info in set_blocks:
            vrst = 2.5 if bare else 1.5
            lam = float(mdl.prior_lambda(vrst))
            c1t_raw = None if bare else fc_raw_cache[gv]
            c1t_p = None if bare else fc_cache[gv]
            r1t_p = None if bare else rc_cache[gv]
            g0_in = mdl.invert_read_to_g0(0.50, i05_raw, c1t_raw, lam=lam)
            g_base = 0.90 * g0_in
            ap_tr = int(voltage.argmax())
            i_anc = int(np.argmin(np.abs(voltage[: ap_tr + 1] - 0.50)))
            v_fwd = np.r_[voltage[i_anc:], 0.0] if abs(float(voltage[-1])) > 1.0e-9 else voltage[i_anc:]
            cur_f, _, cur_unc_f, g_w, _ = mdl.integrate_waveform(
                v_fwd, g0_in, c1t_p, r1t_p, v_reset_prev=vrst, step=0.045, iterations=15, max_sub=22, g_hrs_floor=g_base
            )
            g_end_map[key_n] = g_w[:, -1]
            g_base_map[key_n] = g_base
            if abs(float(voltage[-1])) > 1.0e-9:
                cur_f, cur_unc_f = cur_f[:, :-1], cur_unc_f[:, :-1]
            g_pre = np.broadcast_to(g0_in[:, None], (len(g0_in), i_anc))
            cur_p, _, cur_unc_p, _ = mdl.solve_circuit(
                voltage[:i_anc][None, :], g_pre, lam, c1t_p, None, 1.0e-3 if bare else None, iterations=15
            )
            cur = np.c_[cur_p, cur_f]
            cur_unc = np.c_[cur_unc_p, cur_unc_f]
            for keep, act, w in compiled:
                mse_s += w * float(np.sum((np.log10(np.maximum(cur[keep], 1.0e-18)) - act) ** 2))
            if onset_info is not None:
                v_out, v_meas, log_i235_m, idx_235, w_on = onset_info
                log_iu = np.maximum.accumulate(np.log10(np.maximum(cur_unc[:, : len(v_out)], 1.0e-18)), axis=1)
                v_pred = np.array([np.interp(-3.0, row, v_out) for row in log_iu])
                mse_s += w_on * float(np.sum(((v_pred - v_meas) / 0.09) ** 2))
                mse_s += 0.35 * w_on * float(np.sum((np.log10(np.maximum(cur[:, idx_235], 1.0e-18)) - log_i235_m) ** 2))

        tot_r = 0.0
        for key_n, r_volt, bare, fc_1t, i_set25, obs, msk, w in rst_blocks:
            g_pred_end = g_end_map[key_n]
            g_base = g_base_map[key_n]
            c1t_p = None if bare else fc_cache[float(key_n)]
            r1t_p = None if bare else rc_cache[float(key_n)]
            pred_auto, _, _ = mdl.simulate_reset(
                r_volt, g_pred_end, r1t_p, fwd_1t_curve=c1t_p, step=0.035, max_sub=22, g_hrs_floor=g_base
            )

            g_at_25 = mdl.invert_read_to_g0(0.25, i_set25, fc_1t, lam=1.0)
            g_meas_end = mdl.relax_from_read_to_zero(g_at_25, 0.25, fwd_1t=c1t_p, rev_1t=r1t_p, step=0.050)
            pred_meas, _, _ = mdl.simulate_reset(
                r_volt, g_meas_end, r1t_p, fwd_1t_curve=c1t_p, step=0.035, max_sub=22, g_hrs_floor=None
            )

            l_auto = float(np.mean(np.log10(np.maximum(pred_auto[msk], 1.0e-18) / np.maximum(obs[msk], 1.0e-18)) ** 2))
            l_meas = float(np.mean(np.log10(np.maximum(pred_meas[msk], 1.0e-18) / np.maximum(obs[msk], 1.0e-18)) ** 2))
            tot_r += w * (0.70 * l_auto + 0.30 * l_meas)
        return mse_s, tot_r

    t_eval0 = time.time()
    s_l0, r_l0 = eval_losses(p0)
    print(f"  Initial v4.5 SET loss = {s_l0:.4f}, RESET loss = {r_l0:.4f} (1 eval = {time.time()-t_eval0:.2f}s)", flush=True)

    # Stage 1: Consolidate sub-quantum necking & RESET kinetics [7, 8, 10, 11]
    idx_s1 = [7, 8, 10, 11]

    def f_s1(x_sub):
        p = p0.copy()
        p[idx_s1] = x_sub
        ls, lr = eval_losses(p)
        return 1.50 * ls + 0.95 * lr

    s1 = minimize(f_s1, p0[idx_s1], method="Powell", bounds=[bounds[i] for i in idx_s1], options={"maxfev": 42, "ftol": 1.2e-3})
    p_mid = p0.copy()
    p_mid[idx_s1] = s1.x
    print(f"  Stage 1 loss = {s1.fun:.4f} (nfev={s1.nfev}); Stage 2 joint SET + RESET...", flush=True)

    # Stage 2: Joint transport + SET + RESET + consolidation [1, 2, 3, 5, 6, 7, 8, 10, 11]
    idx_s2 = [1, 2, 3, 5, 6, 7, 8, 10, 11]

    def f_s2(x_sub):
        p = p_mid.copy()
        p[idx_s2] = x_sub
        ls, lr = eval_losses(p)
        return 1.55 * ls + 0.95 * lr

    s2 = minimize(f_s2, p_mid[idx_s2], method="Powell", bounds=[bounds[i] for i in idx_s2], options={"maxfev": 58, "ftol": 1.2e-3})
    p_after2 = p_mid.copy()
    p_after2[idx_s2] = s2.x
    print(f"  Stage 2 loss = {s2.fun:.4f} (nfev={s2.nfev}); Stage 3 final polish...", flush=True)

    # Stage 3: Final joint polish [5, 6, 7, 8, 10, 11]
    idx_s3 = [5, 6, 7, 8, 10, 11]

    def f_s3(x_sub):
        p = p_after2.copy()
        p[idx_s3] = x_sub
        ls, lr = eval_losses(p)
        return 1.55 * ls + 0.95 * lr

    s3 = minimize(f_s3, p_after2[idx_s3], method="Powell", bounds=[bounds[i] for i in idx_s3], options={"maxfev": 30, "ftol": 1.0e-3})
    p_final = p_after2.copy()
    p_final[idx_s3] = s3.x
    return p_final, float(s3.fun), int(s1.nfev + s2.nfev + s3.nfev)


def run_all(replay_frozen: bool = False):
    t0 = time.time()
    ITER09_DIR.mkdir(parents=True, exist_ok=True)
    idx = json.loads((CACHE_DIR / "index.json").read_text(encoding="utf-8"))
    nmos = StandaloneNMOS.fit_fig2b(REPO_ROOT / "vulcan2d/data/fig2b_transistor_lookup.json")
    rev_lookup = load_reverse_lookup()
    v41_audit = json.loads((AUDIT_V41_DIR / "scores.json").read_text(encoding="utf-8"))
    v41_cross = json.loads((AUDIT_V41_DIR / "cross_cell_scores.json").read_text(encoding="utf-8"))
    v42_res = json.loads(ITER06_JSON.read_text(encoding="utf-8"))
    v43_res = json.loads(ITER07_JSON.read_text(encoding="utf-8"))
    v44_res = json.loads(ITER08_JSON.read_text(encoding="utf-8"))
    mdl43 = UnifiedCompactV43.from_dict(v43_res["parameters"])
    mdl44 = UnifiedCompactV44.from_dict(v44_res["parameters"])

    def fwd_1t(g: float):
        return nmos.monotone_table(g, scale=1.0, offset_v=NMOS_GATE_OFFSET_V, vmax=6.0)

    def rev_1t(g: float):
        vd = np.linspace(0.0, 2.0, 201)
        return vd, np.array([rev_lookup.current(float(v), float(g)) for v in vd])

    prior = json.loads((EVIDENCE_DIR / "single_gap_series_set.json").read_text())["fit"]
    old_cwd = Path.cwd()
    os.chdir(HANDOFF_DATA_ROOT)
    try:
        train_set, test_set, _, _ = joint.load_split(CACHE_DIR, prior["beta_per_V"])
        groups_1m, _ = shared.load_groups()
    finally:
        os.chdir(old_cwd)

    bs, br = groups_1m[("1M", None, "SET")], groups_1m[("1M", None, "RESET")]
    iv41_cohorts = {
        g: iv.load_cohort(idx, CACHE_DIR, round((g - 0.9) * 10) + 5, g)[0]
        for g in (0.9, 1.0, 1.1, 1.2, 1.3, 1.4, 1.5)
    }

    out_json_path = ITER09_DIR / "iteration_2026_11_29_01_results.json"
    if replay_frozen and out_json_path.exists():
        prev_j = json.loads(out_json_path.read_text(encoding="utf-8"))
        mdl = UnifiedCompactV45.from_dict(prev_j["parameters"])
        print("[1/5] Loaded frozen calibrated 12-parameter v4.5 model...", flush=True)
    else:
        print("[1/5] Calibrating 12-parameter quantum-partitioned v4.5 model strictly on training splits...", flush=True)
        x_v45, joint_loss_f, tot_nfev = calibrate_v45(
            train_set, iv41_cohorts, bs[:14], br[:14], fwd_1t, rev_1t, v44_res["parameters"]
        )
        mdl = UnifiedCompactV45(x_v45)
        print(f"  Converged in {time.time() - t0:.1f}s (joint_loss={joint_loss_f:.4f}, nfev={tot_nfev})", flush=True)

    print("[2/5] Auditing zero-bias C^0/C^1 continuity & held-out SET + RESET across all 8 groups...", flush=True)
    sets_out, resets_out, zero_bias_audit = {}, {}, {}
    sim_end_states, sim_base_states = {}, {}
    set_plot_data, rst_plot_data = {}, {}
    merged_set_sq, merged_set_pts = 0.0, 0
    merged_rst_meas_sq, merged_rst_pred_sq, merged_rst_pts = 0.0, 0.0, 0

    for name, (items, circuit) in test_set.items():
        bare = name == "1M"
        gate = None if bare else float(name)
        fc = None if bare else fwd_1t(gate)
        peak = 2.5 if bare else 1.5
        v, obs, mask, anchor = joint.observations(items, circuit)
        raw_r = (
            anchor * 0.50
            if bare
            else np.array([read_i_at(row.voltage, row.current, 0.50, "outward") for _, row, _ in items])
        )
        lam = float(mdl.prior_lambda(peak))
        g0 = mdl.invert_read_to_g0(0.50, raw_r, fc, lam=lam)

        pred, vh, _, g_end0, v1t, _ = mdl.simulate_set(
            v, g0, None if bare else nmos, gate, peak, step=0.0125, iterations=25, v_anchor_outward=0.50
        )
        fine = mdl.simulate_set(
            v, g0, None if bare else nmos, gate, peak, step=0.00625, iterations=25, v_anchor_outward=0.50
        )[0]
        sim_end_states[name] = {row.label: g_e for (_, row, _), g_e in zip(items, g_end0)}
        sim_base_states[name] = {row.label: 0.90 * g_i for (_, row, _), g_i in zip(items, g0)}

        ap = int(v.argmax())
        out = np.arange(v.size) <= ap
        regions = {"all_unclamped": np.ones_like(out), "outward": out, **joint.regions(v, bare)}
        scores_d = {}
        for k, reg_m in regions.items():
            sm = mask & reg_m
            if np.any(sm):
                scores_d[k] = {
                    "points": int(sm.sum()),
                    "v41_audit": v41_audit["SET"][name]["scores"][k]["v41_replayed"],
                    "v42": v42_res["SET"][name]["scores"][k]["v42"],
                    "v43": v43_res["SET"][name]["scores"][k]["v43"],
                    "v44": v44_res["SET"][name]["scores"][k]["v44"],
                    "v45": rmse(pred, obs, sm),
                }
        if not bare:
            merged_set_sq += float(np.sum(np.log10(pred[mask] / obs[mask]) ** 2))
            merged_set_pts += int(mask.sum())

        ret_pred_025 = np.array([read_i_at(v, row, 0.25, "return") for row in pred])
        ret_meas_025 = np.array([read_i_at(v, row, 0.25, "return") for row in obs])
        threshold = 1.0e-3 if bare else fc[1][-1]
        bal = mask & (pred < 0.998 * threshold)

        sets_out[name] = {
            "scans": len(items),
            "scores": scores_d,
            "SET_step_halving_max_decade": {
                "v43": v43_res["SET"][name]["SET_step_halving_max_decade"]["v43"],
                "v44": v44_res["SET"][name]["SET_step_halving_max_decade"]["v44"],
                "v45": float(np.max(np.abs(np.log10(pred[mask] / fine[mask])))),
            },
            "SET_max_voltage_balance_V": float(np.max(np.abs((vh + mdl.rc * pred + v1t - v)[bal]))),
            "SET_return_0p25V_readback": {
                "measured_median_uA": float(np.median(ret_meas_025) * 1e6),
                "v43_prediction_median_uA": v43_res["SET"][name]["SET_return_0p25V_readback"]["v43_prediction_median_uA"],
                "v44_prediction_median_uA": v44_res["SET"][name]["SET_return_0p25V_readback"]["v44_prediction_median_uA"],
                "v45_prediction_median_uA": float(np.median(ret_pred_025) * 1e6),
                "v44_RMSE_decade": v44_res["SET"][name]["SET_return_0p25V_readback"]["v44_RMSE_decade"],
                "v45_RMSE_decade": rmse(ret_pred_025, ret_meas_025, np.ones(len(pred), dtype=bool)),
            },
        }
        if bare:
            m_idx_c = [joint.clamp_indices(v, c, 1.0e-3) for c in obs]
            p_idx_c = [joint.clamp_indices(v, c, 1.0e-3) for c in pred]
            pairs = [(v[x], v[y]) for x, y in zip(m_idx_c, p_idx_c) if y is not None]
            sets_out[name]["clamp_mae_V"] = float(np.mean([abs(x - y) for x, y in pairs]))
        if name in ("1M", "0.9", "1.1", "1.4"):
            raw_uncl = np.stack([row.masks["use_unclamped"] for _, row, _ in items])
            pred44 = mdl44.simulate_set(
                v,
                mdl44.invert_read_to_g0(0.50, raw_r, fc, lam=(peak / 1.5) ** mdl44.p_vrst),
                None if bare else nmos,
                gate,
                peak,
                step=0.0125,
                iterations=25,
                v_anchor_outward=0.50,
            )[0]
            disp_m = (mask | (out & (v >= 2.4))) if bare else (mask | ((~out) & raw_uncl & (v >= 0.10)))
            set_plot_data[name] = (v, obs, disp_m, pred44, pred)

    for name in test_set:
        bare = name == "1M"
        gate = None if bare else float(name)
        fc = None if bare else fwd_1t(gate)
        rc_c = None if bare else rev_1t(gate)
        if bare:
            sr, rr = bs[14:], br[14:]
        else:
            sheet = round((gate - 0.9) * 10) + 5
            sr, rr = iv41_cohorts[gate]["SET"], iv41_cohorts[gate]["RESET"]
            meta = {str(r[4]): r for r in idx["curves"][1:] if r[13] == idx["names"][sheet - 1]}
            assert [suffix(meta[r.label]) for r in sr] == [suffix(meta[r.label]) for r in rr]
            cut = int(0.7 * len(sr)) if gate <= 1.3 else 0
            sr, rr = sr[cut:], rr[cut:]

        rv = rr[0].voltage
        ap_rv = int(np.argmax(np.abs(rv)))
        out_rv = np.arange(len(rv)) <= ap_rv
        robs = np.abs(np.stack([r.current for r in rr]))
        rmask = np.stack([r.masks["use_unclamped"] for r in rr])
        read_025 = np.array([read_i_at(s.voltage, s.current, 0.25, "return") for s in sr])
        entry_meas = mdl.relax_from_read_to_zero(
            mdl.invert_read_to_g0(0.25, read_025, fc, lam=1.0), 0.25, fwd_1t=fc, rev_1t=rc_c, step=0.012
        )

        anchored = mdl.simulate_reset(rv, entry_meas, rc_c, fwd_1t_curve=fc, step=0.012, g_hrs_floor=None)[0]
        refined_r = mdl.simulate_reset(rv, entry_meas, rc_c, fwd_1t_curve=fc, step=0.006, g_hrs_floor=None)[0]
        rst_step_max = float(np.max(np.abs(np.log10(anchored[rmask] / refined_r[rmask]))))

        m_idx = np.asarray([i for i, s in enumerate(sr) if s.label in sim_end_states[name]], dtype=int)
        obs_m, mask_m, anc_m = robs[m_idx], rmask[m_idx], anchored[m_idx]
        entry_pred = np.array([sim_end_states[name][sr[i].label] for i in m_idx])
        base_pred = np.array([sim_base_states[name][sr[i].label] for i in m_idx])
        cascade = mdl.simulate_reset(rv, entry_pred, rc_c, fwd_1t_curve=fc, step=0.012, g_hrs_floor=base_pred)[0]

        g_med0 = np.array([float(np.median(entry_pred))])
        b_med0 = np.array([float(np.median(base_pred))])
        r_p_v45, dec_p = mdl.dlnG_ds(+1.0e-5, g_med0, 1.0, fc, rc_c, g_hrs_floor=b_med0)
        r_m_v45, _ = mdl.dlnG_ds(-1.0e-5, g_med0, 1.0, fc, rc_c, g_hrs_floor=b_med0)
        zero_bias_audit[name] = {
            "v43_slope_jump_ratio": v44_res["zero_bias_continuity_audit"][name]["v43_slope_jump_ratio"],
            "v44_abs_slope_discontinuity_per_V": v44_res["zero_bias_continuity_audit"][name]["v44_abs_slope_discontinuity_per_V"],
            "v45_dlnG_ds_0plus_per_V": float(r_p_v45[0]),
            "v45_dlnG_ds_0minus_per_V": float(r_m_v45[0]),
            "v45_abs_slope_discontinuity_per_V": float(abs(r_p_v45[0] - r_m_v45[0])),
            "v45_mechanisms_at_0V": {k: float(val[0]) for k, val in dec_p.items()},
        }

        if not bare:
            merged_rst_meas_sq += float(np.sum(np.log10(anc_m[mask_m] / obs_m[mask_m]) ** 2))
            merged_rst_pred_sq += float(np.sum(np.log10(cascade[mask_m] / obs_m[mask_m]) ** 2))
            merged_rst_pts += int(mask_m.sum())

        # Also evaluate v4.4 outward/return breakdown on exact same paired test set
        v_s_tmp = sr[0].voltage
        raw_r_tmp = np.array([read_i_at(sr[i].voltage, sr[i].current, 0.50, "outward") for i in m_idx])
        pk_tmp = 2.5 if bare else 1.5
        g0_44 = mdl44.invert_read_to_g0(0.50, raw_r_tmp, fc, lam=(pk_tmp / 1.5) ** mdl44.p_vrst)
        g_end44 = mdl44.simulate_set(
            v_s_tmp, g0_44, None if bare else nmos, gate, pk_tmp, step=0.0125, iterations=25, v_anchor_outward=0.50
        )[3]
        casc44 = mdl44.simulate_reset(rv, g_end44, rc_c, fwd_1t_curve=fc, step=0.012)[0]

        resets_out[name] = {
            "n_paired": int(len(m_idx)),
            "points": int(mask_m.sum()),
            "RESET_step_halving_max_decade": {
                "v43": v43_res["RESET"][name]["RESET_step_halving_max_decade"]["v43"],
                "v44": v44_res["RESET"][name]["RESET_step_halving_max_decade"]["v44"],
                "v45": rst_step_max,
            },
            "measured_SET_return_RMSE": {
                "v41_audit": v41_audit["RESET"][name]["matched_RESET"]["scoring"]["all"]["measured_SET_return"],
                "v42": v42_res["RESET"][name]["measured_SET_return_RMSE"]["v42"],
                "v43": v43_res["RESET"][name]["measured_SET_return_RMSE"]["v43"],
                "v44": v44_res["RESET"][name]["measured_SET_return_RMSE"]["v44"],
                "v45": rmse(anc_m, obs_m, mask_m),
            },
            "predicted_SET_end_RMSE": {
                "v41_audit": v41_audit["RESET"][name]["matched_RESET"]["scoring"]["all"]["predicted_SET_end"],
                "v42": v42_res["RESET"][name]["predicted_SET_end_RMSE"]["v42"],
                "v43": v43_res["RESET"][name]["predicted_SET_end_RMSE"]["v43"],
                "v44": v44_res["RESET"][name]["predicted_SET_end_RMSE"]["v44"],
                "v45": rmse(cascade, obs_m, mask_m),
            },
            "predicted_SET_end_outward_RMSE": {
                "v44": rmse(casc44, obs_m, mask_m & out_rv),
                "v45": rmse(cascade, obs_m, mask_m & out_rv),
            },
            "predicted_SET_end_return_RMSE": {
                "v44": rmse(casc44, obs_m, mask_m & ~out_rv),
                "v45": rmse(cascade, obs_m, mask_m & ~out_rv),
            },
            "entry_G_uS_median": {
                "measured_SET_return": float(np.median(entry_meas[m_idx]) * 1e6),
                "v43_predicted_SET_end": v43_res["RESET"][name]["entry_G_uS_median"]["v43_predicted_SET_end"],
                "v44_predicted_SET_end": v44_res["RESET"][name]["entry_G_uS_median"]["v44_predicted_SET_end"],
                "v45_predicted_SET_end": float(np.median(entry_pred) * 1e6),
            },
        }
        if name in ("1M", "0.9", "1.1", "1.4"):
            rst_plot_data[name] = (rv, obs_m, mask_m, anc_m, casc44, cascade)

    # Step-refinement invariance audit at V = 0 on 1.1 V single cycle (#50)
    s50, r50 = iv41_cohorts[1.1]["SET"][50], iv41_cohorts[1.1]["RESET"][50]
    fc11, rc11 = fwd_1t(1.1), rev_1t(1.1)
    g0_50 = mdl.invert_read_to_g0(0.50, np.array([read_i_at(s50.voltage, s50.current, 0.50, "outward")]), fc11, lam=1.0)
    v_full_loop = np.r_[s50.voltage, r50.voltage[1:]]
    idx_z = len(s50.voltage) - 1
    step_convergence_0v = {}
    for st_chk in (0.020, 0.010, 0.005, 0.002):
        _, _, _, g_lp, _ = mdl.integrate_waveform(v_full_loop, g0_50, fc11, rc11, v_reset_prev=1.5, step=st_chk)
        fd_l = float((np.log(g_lp[0, idx_z]) - np.log(g_lp[0, idx_z - 1])) / 0.01)
        fd_r = float((np.log(g_lp[0, idx_z + 1]) - np.log(g_lp[0, idx_z])) / 0.01)
        step_convergence_0v[f"{st_chk:.3f}V"] = {
            "G_0V_uS": float(g_lp[0, idx_z] * 1e6),
            "FD_dlnG_ds_left_per_V": fd_l,
            "FD_dlnG_ds_right_per_V": fd_r,
            "FD_left_minus_right_per_V": float(fd_l - fd_r),
        }

    # Zero-shot IV41 5.0 V Bridge
    meta5 = {str(r[4]): r for r in idx["curves"][1:] if r[13] == idx["names"][11]}
    with np.load(CACHE_DIR / "s12.npz") as f5:
        tr5 = [f5[k][:, 1:] for k in sorted(f5.files, key=int) if meta5[k][6] == "正"]
    v5, obs5 = tr5[0][:, 0], np.abs(np.stack([t[:, 1] for t in tr5]))
    st5 = np.array([read_i_at(v5, row, 0.50, "outward") for row in obs5])
    g0_5 = mdl.invert_read_to_g0(0.50, st5, fwd_1t(5.0), lam=float(mdl.prior_lambda(3.0)))
    pr5 = mdl.simulate_set(v5, g0_5, nmos, 5.0, 3.0, step=0.015, iterations=25, v_anchor_outward=0.50)[0]
    fn5 = mdl.simulate_set(v5, g0_5, nmos, 5.0, 3.0, step=0.0075, iterations=25, v_anchor_outward=0.50)[0]
    out5 = np.arange(v5.size) <= v5.argmax()
    mo5 = out5 & (v5 > 0.55) & (obs5 < 0.72e-3)
    mr5 = np.broadcast_to(~out5 & (v5 >= 0.15), obs5.shape)
    bridge_5v = {
        "scans": len(tr5),
        "outward_RMSE": {
            "v41_audit": v41_audit["IV41_5V"]["outward"]["v41_replayed"],
            "v42": v42_res["IV41_5V"]["outward_RMSE"]["v42"],
            "v43": v43_res["IV41_5V"]["outward_RMSE"]["v43"],
            "v44": v44_res["IV41_5V"]["outward_RMSE"]["v44"],
            "v45": rmse(pr5, obs5, mo5),
        },
        "return_RMSE": {
            "v41_audit": v41_audit["IV41_5V"]["return"]["v41_replayed"],
            "v42": v42_res["IV41_5V"]["return_RMSE"]["v42"],
            "v43": v43_res["IV41_5V"]["return_RMSE"]["v43"],
            "v44": v44_res["IV41_5V"]["return_RMSE"]["v44"],
            "v45": rmse(pr5, obs5, mr5),
        },
        "step_halving_outward_decade": float(np.max(np.abs(np.log10(pr5[mo5] / fn5[mo5])))),
        "step_halving_return_decade": float(np.max(np.abs(np.log10(pr5[mr5] / fn5[mr5])))),
    }

    print("[3/5] Running zero-shot FULL-LOOP (SET + -1.70 V RESET) cross-cell replay across all 15 array groups...", flush=True)
    fc_1p1, rc_1p1 = fwd_1t(1.1), rev_1t(1.1)
    cross_records = {}
    cross_plot_cache = {}
    for sheet in range(14, 29):
        coh, _ = iv.load_cohort(idx, CACHE_DIR, sheet, 1.1)
        lab = idx["names"][sheet - 1].split("_", 1)[1]
        s_rows, r_rows = coh["SET"], coh["RESET"]
        n_pair = min(len(s_rows), len(r_rows))
        v_s, v_r = s_rows[0].voltage, r_rows[0].voltage
        rev_pk = float(np.max(np.abs(v_r)))

        # Full SET cohort (matching historical v4.1..v4.4 SET mask v_s > 0.55)
        init_all = np.array([read_i_at(r.voltage, r.current, 0.50, "outward") for r in s_rows])
        g0_45_all = mdl.invert_read_to_g0(0.50, init_all, fc_1p1, lam=float(mdl.prior_lambda(rev_pk)))
        ps45_all, _, _, ge45_all, _, _ = mdl.simulate_set(
            v_s, g0_45_all, nmos, 1.1, rev_pk, step=0.0125, iterations=25, v_anchor_outward=0.50
        )
        meas_s_all = np.stack([np.abs(r.current) for r in s_rows])
        msk_s_gt055 = np.stack([r.masks["use_unclamped"] for r in s_rows]) & (v_s > 0.55)
        out_s = np.arange(len(v_s)) <= v_s.argmax()

        # Paired full-loop (SET + RESET) evaluation across v4.3, v4.4, and v4.5
        init_p = init_all[:n_pair]
        meas_s_p = meas_s_all[:n_pair]
        meas_r_p = np.stack([np.abs(r.current) for r in r_rows[:n_pair]])
        msk_s_loop = np.stack([r.masks["use_unclamped"] for r in s_rows[:n_pair]]) & (v_s > 0.05)
        msk_r_loop = np.stack([r.masks["use_unclamped"] for r in r_rows[:n_pair]]) & (np.abs(v_r) > 0.05)
        ap_vr = int(np.argmax(np.abs(v_r)))
        out_vr = np.arange(len(v_r)) <= ap_vr

        g0_43_p = mdl43.invert_read_to_g0(0.50, init_p, fc_1p1, lam=(rev_pk / 1.5) ** mdl43.p_vrst)
        ps43_p, _, _, ge43_p, _ = mdl43.simulate_set(v_s, g0_43_p, nmos, 1.1, rev_pk, step=0.015)
        pr43_p = mdl43.simulate_reset(v_r, ge43_p, rc_1p1, step=0.015)[0]

        g0_44_p = mdl44.invert_read_to_g0(0.50, init_p, fc_1p1, lam=(rev_pk / 1.5) ** mdl44.p_vrst)
        # Evaluate v4.4 both via sequential simulate_set+simulate_reset AND single-call integrate_waveform
        ps44_p, _, _, ge44_p, _, _ = mdl44.simulate_set(v_s, g0_44_p, nmos, 1.1, rev_pk, step=0.015, v_anchor_outward=0.50)
        pr44_p = mdl44.simulate_reset(v_r, ge44_p, rc_1p1, fwd_1t_curve=fc_1p1, step=0.015)[0]

        # Single-call phase-free full-loop integration for v4.5 directly from V = 0 -> +5V -> 0 -> -1.7V -> 0!
        v_loop_c = np.r_[v_s, v_r[1:]]
        cur_lp45, _, _, _, _ = mdl.integrate_waveform(v_loop_c, g0_45_all[:n_pair], fc_1p1, rc_1p1, v_reset_prev=rev_pk, step=0.0125)
        ps45_p = cur_lp45[:, : len(v_s)]
        pr45_p = np.c_[cur_lp45[:, len(v_s) - 1], cur_lp45[:, len(v_s) :]]

        def _loop_rmse(ps_x, pr_x):
            sq_s = float(np.sum(np.log10(np.maximum(ps_x[msk_s_loop], 1e-18) / np.maximum(meas_s_p[msk_s_loop], 1e-18)) ** 2))
            sq_r = float(np.sum(np.log10(np.maximum(pr_x[msk_r_loop], 1e-18) / np.maximum(meas_r_p[msk_r_loop], 1e-18)) ** 2))
            return float(np.sqrt((sq_s + sq_r) / (msk_s_loop.sum() + msk_r_loop.sum())))

        cross_records[lab] = {
            "scans": len(s_rows),
            "paired_loops": n_pair,
            "v_reset_peak_V": -rev_pk,
            "SET_all_rmse": {
                "v41_audit": v41_cross["groups"][lab]["all"]["rmse_decade"],
                "v42": v42_res["cross_cell_15_groups"][lab]["v42_all_rmse"],
                "v43": v43_res["cross_cell_15_groups"][lab]["v43_all_rmse"],
                "v44": v44_res["cross_cell_15_groups"][lab]["v44_all_rmse"],
                "v45": rmse(ps45_all, meas_s_all, msk_s_gt055),
                "v45_outward": rmse(ps45_all, meas_s_all, msk_s_gt055 & out_s),
                "v45_return": rmse(ps45_all, meas_s_all, msk_s_gt055 & ~out_s),
            },
            "RESET_all_rmse": {
                "v43": rmse(pr43_p, meas_r_p, msk_r_loop),
                "v44": rmse(pr44_p, meas_r_p, msk_r_loop),
                "v45": rmse(pr45_p, meas_r_p, msk_r_loop),
                "v44_outward": rmse(pr44_p, meas_r_p, msk_r_loop & out_vr),
                "v45_outward": rmse(pr45_p, meas_r_p, msk_r_loop & out_vr),
                "v44_return": rmse(pr44_p, meas_r_p, msk_r_loop & ~out_vr),
                "v45_return": rmse(pr45_p, meas_r_p, msk_r_loop & ~out_vr),
            },
            "full_loop_rmse": {
                "v43": _loop_rmse(ps43_p, pr43_p),
                "v44": _loop_rmse(ps44_p, pr44_p),
                "v45": _loop_rmse(ps45_p, pr45_p),
            },
        }
        if lab in ("222", "333", "422", "111", "322", "阵列_311"):
            cross_plot_cache[lab] = (v_s, v_r, meas_s_p, meas_r_p, ps44_p, pr44_p, ps45_p, pr45_p)

    print("[4/5] Generating cross-device full-loop I-V & conductance continuity comparison figures...", flush=True)
    # Figure 1: Cross-Device Full-Loop (-1.7 V .. +5.0 V) Comparison (Top row: Fan Xiang's exact 222, 333, 422!)
    fig, axes = plt.subplots(2, 3, figsize=(13.8, 8.2), layout="constrained")
    panel_specs = [
        ("222", "阵列_222", "#1f5a8a"),
        ("333", "阵列_333", "#0f766e"),
        ("422", "阵列_422", "#b45309"),
        ("111", "阵列_111 (组111)", "#4338ca"),
        ("322", "阵列_322 (组322)", "#7e22ce"),
        ("阵列_311", "阵列_311", "#be123c"),
    ]
    for ax, (lab, disp_title, col_hex) in zip(axes.flat, panel_specs):
        vs_p, vr_p, ms_p, mr_p, ps44_x, pr44_x, ps45_x, pr45_x = cross_plot_cache[lab]
        # Exclude exact V=0 endpoints for clean log-|I| plotting
        ks = np.abs(vs_p) > 0.015
        kr = np.abs(vr_p) > 0.015
        ms_med, mr_med = np.median(ms_p, axis=0), np.median(mr_p, axis=0)
        ms_q10, ms_q90 = np.quantile(ms_p, [0.15, 0.85], axis=0)
        mr_q10, mr_q90 = np.quantile(mr_p, [0.15, 0.85], axis=0)
        ap_s, ap_r = int(vs_p.argmax()), int(np.abs(vr_p).argmax())
        for sl_s in (slice(0, ap_s + 1), slice(ap_s, len(vs_p))):
            idx_s = np.arange(len(vs_p))[sl_s]
            idx_s = idx_s[np.abs(vs_p[idx_s]) > 0.015]
            ax.fill_between(vs_p[idx_s], ms_q10[idx_s], ms_q90[idx_s], color=col_hex, alpha=0.11)
            ax.plot(vs_p[idx_s], ms_med[idx_s], color=col_hex, lw=2.0)
            ax.plot(vs_p[idx_s], np.median(ps44_x, axis=0)[idx_s], color=".55", ls=":", lw=1.5)
            ax.plot(vs_p[idx_s], np.median(ps45_x, axis=0)[idx_s], color=col_hex, ls="--", lw=2.0)
        for sl_r in (slice(0, ap_r + 1), slice(ap_r, len(vr_p))):
            idx_r = np.arange(len(vr_p))[sl_r]
            idx_r = idx_r[np.abs(vr_p[idx_r]) > 0.015]
            ax.fill_between(vr_p[idx_r], mr_q10[idx_r], mr_q90[idx_r], color=col_hex, alpha=0.11)
            ax.plot(vr_p[idx_r], mr_med[idx_r], color=col_hex, lw=2.0)
            ax.plot(vr_p[idx_r], np.median(pr44_x, axis=0)[idx_r], color=".55", ls=":", lw=1.5)
            ax.plot(vr_p[idx_r], np.median(pr45_x, axis=0)[idx_r], color=col_hex, ls="--", lw=2.0)

        rec = cross_records[lab]
        ax.set_yscale("log")
        ax.set_ylim(3.0e-12, 1.5e-4)
        ax.set_xlim(-1.85, 5.15)
        ax.set_xlabel("$V_{\\mathrm{app}}$ (V)")
        ax.set_ylabel("$|I|$ (A)")
        ax.set_title(
            f"{disp_title} (Zero-Shot)\n"
            f"Loop RMSE: v4.4 {rec['full_loop_rmse']['v44']:.3f} → v4.5 {rec['full_loop_rmse']['v45']:.3f} dec\n"
            f"(RESET: {rec['RESET_all_rmse']['v44']:.2f} → {rec['RESET_all_rmse']['v45']:.2f} dec)",
            fontsize=9.5,
            weight="bold",
            color=col_hex,
        )
        ax.grid(alpha=0.20)
    legend_h = [
        Line2D([], [], color="#0f766e", lw=2.0, label="Measured median (shaded p15–p85)"),
        Line2D([], [], color=".50", ls=":", lw=1.6, label="v4.4 Simulated (over-erased to 10⁻¹¹ A)"),
        Line2D([], [], color="#0f766e", ls="--", lw=2.0, label="v4.5 Simulated (closed-loop 12p)"),
    ]
    axes[0, 1].legend(handles=legend_h, loc="lower right", frameon=True, framealpha=0.88, fontsize=7.8)
    fig.suptitle(
        "Iteration 2026-11-29-01 (v4.5, 12 Params) | Zero-Shot Cross-Device Full-Loop Generalization (-1.7 V to +5.0 V)",
        weight="bold",
        fontsize=11.5,
    )
    fig.savefig(ITER09_DIR / "01_cross_cell_full_loop_comparison.png", dpi=190)
    plt.close(fig)

    # Also save a clean 1x3 replica matching Fan Xiang's exact 3-panel layout (阵列_222, 阵列_333, 阵列_422)
    fig3, axes3 = plt.subplots(1, 3, figsize=(13.6, 4.3), layout="constrained")
    for ax, (lab, disp_title, col_hex) in zip(axes3, panel_specs[:3]):
        vs_p, vr_p, ms_p, mr_p, ps44_x, pr44_x, ps45_x, pr45_x = cross_plot_cache[lab]
        ms_med, mr_med = np.median(ms_p, axis=0), np.median(mr_p, axis=0)
        ap_s, ap_r = int(vs_p.argmax()), int(np.abs(vr_p).argmax())
        for sl_s in (slice(0, ap_s + 1), slice(ap_s, len(vs_p))):
            idx_s = np.arange(len(vs_p))[sl_s]
            idx_s = idx_s[np.abs(vs_p[idx_s]) > 0.015]
            ax.plot(vs_p[idx_s], ms_med[idx_s], color=col_hex, lw=2.1)
            ax.plot(vs_p[idx_s], np.median(ps44_x, axis=0)[idx_s], color=".62", ls=":", lw=1.45)
            ax.plot(vs_p[idx_s], np.median(ps45_x, axis=0)[idx_s], color=col_hex, ls="--", lw=2.0)
        for sl_r in (slice(0, ap_r + 1), slice(ap_r, len(vr_p))):
            idx_r = np.arange(len(vr_p))[sl_r]
            idx_r = idx_r[np.abs(vr_p[idx_r]) > 0.015]
            ax.plot(vr_p[idx_r], mr_med[idx_r], color=col_hex, lw=2.1)
            ax.plot(vr_p[idx_r], np.median(pr44_x, axis=0)[idx_r], color=".62", ls=":", lw=1.45)
            ax.plot(vr_p[idx_r], np.median(pr45_x, axis=0)[idx_r], color=col_hex, ls="--", lw=2.0)
        rec = cross_records[lab]
        ax.set_yscale("log")
        ax.set_ylim(3.0e-12, 1.2e-4)
        ax.set_xlim(-1.85, 5.15)
        ax.set_xlabel("$V_{\\mathrm{app}}$ (V)")
        ax.set_ylabel("$|I|$ (A)")
        ax.set_title(disp_title, fontsize=11.5, weight="bold", color=col_hex)
        ax.text(
            0.96,
            0.07,
            f"v4.4 RMSE = {rec['full_loop_rmse']['v44']:.3f} dec\nv4.5 RMSE = {rec['full_loop_rmse']['v45']:.3f} dec",
            transform=ax.transAxes,
            ha="right",
            va="bottom",
            fontsize=8.8,
            bbox={"boxstyle": "round,pad=0.28", "facecolor": "white", "edgecolor": ".82", "alpha": 0.9},
        )
        ax.grid(alpha=0.18)
    h3 = [
        Line2D([], [], color=".15", lw=2.1, label="Measured"),
        Line2D([], [], color=".55", ls=":", lw=1.5, label="v4.4 Simulated (before fix)"),
        Line2D([], [], color=".15", ls="--", lw=2.0, label="v4.5 Simulated (after fix)"),
    ]
    axes3[1].legend(handles=h3, loc="lower left", fontsize=8.0, frameon=True, framealpha=0.9)
    fig3.savefig(ITER09_DIR / "00_fanxiang_3panel_direct_comparison.png", dpi=200)
    plt.close(fig3)

    # Figure 2: Internal Conductance G(s) & Zero-Bias First Derivative Continuity (v4.4 vs v4.5)
    fig, axes = plt.subplots(2, 2, figsize=(12.0, 7.6), layout="constrained")
    for col_i, (gv_show, cyc_i) in enumerate([(1.1, 80), (0.9, 80)]):
        s_row = iv41_cohorts[gv_show]["SET"][cyc_i]
        r_row = iv41_cohorts[gv_show]["RESET"][cyc_i]
        fc_g, rc_g = fwd_1t(gv_show), rev_1t(gv_show)
        i05_s = np.array([read_i_at(s_row.voltage, s_row.current, 0.50, "outward")])
        g0_44 = mdl44.invert_read_to_g0(0.50, i05_s, fc_g, lam=1.0)
        g0_45 = mdl.invert_read_to_g0(0.50, i05_s, fc_g, lam=1.0)

        v_concat = np.r_[s_row.voltage, r_row.voltage[1:]]
        s_phys = np.r_[0.0, np.cumsum(np.abs(np.diff(v_concat)))]
        s_norm = s_phys / s_phys[-1]
        _, _, _, g44_w, _ = mdl44.integrate_waveform(v_concat, g0_44, fc_g, rc_g, v_reset_prev=1.5, step=0.004)
        _, _, _, g45_w, _ = mdl.integrate_waveform(v_concat, g0_45, fc_g, rc_g, v_reset_prev=1.5, step=0.004)

        s_ap = float(s_norm[int(s_row.voltage.argmax())])
        s_z = float(s_norm[len(s_row.voltage) - 1])
        s_rap = float(s_norm[len(s_row.voltage) - 1 + int(np.abs(r_row.voltage).argmax())])

        ax_top = axes[0, col_i]
        ax_top.plot(s_norm, g44_w[0], color="#7f8c8d", ls="--", lw=1.8, label="v4.4 (over-relaxed 0 V & over-erased HRS)")
        ax_top.plot(s_norm, g45_w[0], color="#1d4ed8", lw=2.2, label="v4.5 (C² smooth + closed-loop G_base)")
        ax_top.axvline(s_ap, color=".60", ls="--", lw=0.9)
        ax_top.axvline(s_z, color="#dc2626", ls="--", lw=1.2, alpha=0.8)
        ax_top.axvline(s_rap, color=".60", ls=":", lw=0.9)
        ax_top.set_yscale("log")
        ax_top.set(
            ylabel="Internal conductance G (S)",
            title=f"1T1M · Vg = {gv_show:.1f} V | Full-Loop G(s) Closure\n|ΔdlnG/ds| at 0 V = {zero_bias_audit[str(gv_show)]['v45_abs_slope_discontinuity_per_V']:.2e} /V (C² continuous)",
        )
        ax_top.grid(alpha=0.22)

        ax_bot = axes[1, col_i]
        keep_u = np.r_[True, np.diff(s_phys) > 1.0e-9]
        s_u, sn_u = s_phys[keep_u], s_norm[keep_u]
        dlog_44 = np.gradient(np.log10(np.maximum(g44_w[0, keep_u], 1.0e-16)), s_u)
        dlog_45 = np.gradient(np.log10(np.maximum(g45_w[0, keep_u], 1.0e-16)), s_u)
        zoom = (sn_u >= s_z - 0.14) & (sn_u <= s_rap)
        ax_bot.plot(sn_u[zoom], dlog_44[zoom], color="#7f8c8d", ls="--", lw=1.7, label="v4.4 d(log₁₀G)/d|V|")
        ax_bot.plot(sn_u[zoom], dlog_45[zoom], color="#1d4ed8", lw=2.1, label="v4.5 d(log₁₀G)/d|V| (continuous at 0 V)")
        ax_bot.axvline(s_z, color="#dc2626", ls="--", lw=1.2, alpha=0.8, label="V = 0.00 V handoff")
        ax_bot.axhline(0.0, color=".65", lw=0.8)
        ax_bot.set(xlabel="Normalized full-loop path s", ylabel="d(log₁₀ G) / d|V| (dec / V)", title=f"Vg = {gv_show:.1f} V | Derivative Across V = 0 Handoff")
        ax_bot.grid(alpha=0.22)
    axes[0, 0].legend(fontsize=8.0, loc="lower left")
    axes[1, 0].legend(fontsize=8.0, loc="lower left")
    fig.suptitle("Iteration 2026-11-29-01 (v4.5, 12 Params) | Full-Loop Conductance Closure & Zero-Bias C² Smoothness", weight="bold")
    fig.savefig(ITER09_DIR / "02_v45_conductance_continuity.png", dpi=180)
    plt.close(fig)

    # Figure 3: Held-out SET comparison (Measured vs v4.4 vs v4.5)
    fig, axes = plt.subplots(2, 2, figsize=(11.6, 7.6), layout="constrained")
    for ax, key in zip(axes.flat, ["1M", "0.9", "1.1", "1.4"]):
        v, obs, dm, pr44, pr45 = set_plot_data[key]
        ap = int(v.argmax())
        for outward in (True, False):
            br_m = (np.arange(v.size) <= ap) if outward else (np.arange(v.size) > ap)
            cols = np.flatnonzero(br_m & dm.any(axis=0))
            if not len(cols):
                continue
            filt = dm[:, cols]
            ls = "-" if outward else "--"
            lo, med, hi = np.nanquantile(np.where(filt, obs[:, cols], np.nan), [0.1, 0.5, 0.9], axis=0) * 1e6
            if outward:
                ax.fill_between(v[cols], lo, hi, color=".84", alpha=0.55, label="Measured p10–p90")
            ax.plot(v[cols], med, color=".12", ls=ls, lw=1.7, label="Measured out" if outward else "Measured return")
            ax.plot(v[cols], np.nanmedian(np.where(filt, pr44[:, cols], np.nan), axis=0) * 1e6, color="#7f8c8d", ls=ls, lw=1.5, alpha=0.85, label="v4.4 out" if outward else "v4.4 return")
            ax.plot(v[cols], np.nanmedian(np.where(filt, pr45[:, cols], np.nan), axis=0) * 1e6, color="#b8253a", ls=ls, lw=1.9, label="v4.5 out (12p)" if outward else "v4.5 return (12p)")
        if key == "1M":
            t_s = f"Bare 1M SET (held-out)\nRMSE: v4.4 {sets_out['1M']['scores']['outward']['v44']:.2f} → v4.5 {sets_out['1M']['scores']['outward']['v45']:.2f} dec"
        else:
            r44 = sets_out[key]["scores"]["all_unclamped"]["v44"]
            r45 = sets_out[key]["scores"]["all_unclamped"]["v45"]
            i25_m = sets_out[key]["SET_return_0p25V_readback"]["measured_median_uA"]
            i25_p = sets_out[key]["SET_return_0p25V_readback"]["v45_prediction_median_uA"]
            t_s = f"1T1M · {key} V SET | RMSE: v4.4 {r44:.2f} → v4.5 {r45:.2f} dec\nI(+0.25V): meas {i25_m:.2f}, v4.5 {i25_p:.2f} µA"
        ax.set(title=t_s, yscale="log", xlabel="Applied SET voltage (V)", ylabel="Current magnitude (µA)")
        ax.grid(alpha=0.2)
    axes[0, 1].legend(fontsize=7.3, loc="lower right")
    fig.suptitle("Iteration 2026-11-29-01 (v4.5, 12 Params) | Held-Out Full-Loop SET Comparison", weight="bold")
    fig.savefig(ITER09_DIR / "03_v45_heldout_full_set.png", dpi=180)
    plt.close(fig)

    # Figure 4: Held-out Closed-Cycle RESET comparison (Measured vs v4.4 vs v4.5)
    fig, axes = plt.subplots(2, 2, figsize=(11.6, 7.6), layout="constrained")
    for ax, key in zip(axes.flat, ["1M", "0.9", "1.1", "1.4"]):
        rv, robs, rmsk, anc45, casc44, casc45 = rst_plot_data[key]
        rv_abs = np.abs(rv)
        ap = int(rv_abs.argmax())
        for outward in (True, False):
            br_m = (np.arange(rv_abs.size) <= ap) if outward else (np.arange(rv_abs.size) > ap)
            cols = np.flatnonzero(br_m & rmsk.any(axis=0))
            if not len(cols):
                continue
            filt = rmsk[:, cols]
            ls = "-" if outward else "--"
            lo, med, hi = np.nanquantile(np.where(filt, robs[:, cols], np.nan), [0.1, 0.5, 0.9], axis=0) * 1e6
            if outward:
                ax.fill_between(rv_abs[cols], lo, hi, color=".85", alpha=0.65)
            ax.plot(rv_abs[cols], med, color=".12", ls=ls, lw=1.7)
            ax.plot(rv_abs[cols], np.nanmedian(np.where(filt, casc44[:, cols], np.nan), axis=0) * 1e6, color="#7f8c8d", ls=ls, lw=1.5, alpha=0.85)
            ax.plot(rv_abs[cols], np.nanmedian(np.where(filt, anc45[:, cols], np.nan), axis=0) * 1e6, color="#9f3546", ls=ls, lw=1.6)
            ax.plot(rv_abs[cols], np.nanmedian(np.where(filt, casc45[:, cols], np.nan), axis=0) * 1e6, color="#1d4ed8", ls=ls, lw=1.9)
        rm_v = resets_out[key]["measured_SET_return_RMSE"]["v45"]
        rp_v44 = resets_out[key]["predicted_SET_end_RMSE"]["v44"]
        rp_v45 = resets_out[key]["predicted_SET_end_RMSE"]["v45"]
        lbl = "Bare 1M" if key == "1M" else f"1T1M · {key} V"
        ax.set(
            title=f"{lbl} RESET (Closed-Loop 12p)\nAuto SET→RESET: v4.4 {rp_v44:.2f} → v4.5 {rp_v45:.2f} dec (Meas-start {rm_v:.2f})",
            yscale="log",
            xlabel="Applied RESET voltage magnitude (V)",
            ylabel="Current magnitude (µA)",
        )
        ax.grid(alpha=0.2)
    handles = [
        Line2D([], [], color=".12", lw=1.7, label="Measured median"),
        Line2D([], [], color="#7f8c8d", lw=1.5, label="v4.4 Autonomous SET → RESET"),
        Line2D([], [], color="#9f3546", lw=1.6, label="v4.5 Measured SET return → RESET"),
        Line2D([], [], color="#1d4ed8", lw=1.9, label="v4.5 Autonomous SET → RESET"),
        Line2D([], [], color=".35", ls="--", lw=1.4, label="Return sweep"),
    ]
    axes[0, 0].legend(handles=handles, fontsize=7.4)
    fig.suptitle("Iteration 2026-11-29-01 (v4.5, 12 Params) | Held-Out Closed-Cycle RESET Comparison", weight="bold")
    fig.savefig(ITER09_DIR / "04_v45_heldout_closed_cycle_reset.png", dpi=180)
    plt.close(fig)

    v45_cs = [r["SET_all_rmse"]["v45"] for r in cross_records.values()]
    v44_cs = [r["SET_all_rmse"]["v44"] for r in cross_records.values()]
    v43_cr = [r["RESET_all_rmse"]["v43"] for r in cross_records.values()]
    v44_cr = [r["RESET_all_rmse"]["v44"] for r in cross_records.values()]
    v45_cr = [r["RESET_all_rmse"]["v45"] for r in cross_records.values()]
    v43_cl = [r["full_loop_rmse"]["v43"] for r in cross_records.values()]
    v44_cl = [r["full_loop_rmse"]["v44"] for r in cross_records.values()]
    v45_cl = [r["full_loop_rmse"]["v45"] for r in cross_records.values()]

    merged_summary = {
        "seven_gate_1T1M_SET_all_unclamped_decade": {
            "points": merged_set_pts,
            "v41_audit_12p": 0.227068,
            "v42_14p": v42_res["merged_headline_metrics"]["seven_gate_1T1M_SET_all_unclamped_decade"]["v42"],
            "v43_12p": v43_res["merged_headline_metrics"]["seven_gate_1T1M_SET_all_unclamped_decade"]["v43_12p"],
            "v44_12p": v44_res["merged_headline_metrics"]["seven_gate_1T1M_SET_all_unclamped_decade"]["v44_12p"],
            "v45_12p": float(np.sqrt(merged_set_sq / merged_set_pts)),
        },
        "seven_gate_1T1M_RESET_from_measured_SET_return_decade": {
            "points": merged_rst_pts,
            "v41_audit_12p": 1.16316,
            "v42_14p": v42_res["merged_headline_metrics"]["seven_gate_1T1M_RESET_from_measured_SET_return_decade"]["v42"],
            "v43_12p": v43_res["merged_headline_metrics"]["seven_gate_1T1M_RESET_from_measured_SET_return_decade"]["v43_12p"],
            "v44_12p": v44_res["merged_headline_metrics"]["seven_gate_1T1M_RESET_from_measured_SET_return_decade"]["v44_12p"],
            "v45_12p": float(np.sqrt(merged_rst_meas_sq / merged_rst_pts)),
        },
        "seven_gate_1T1M_RESET_from_predicted_SET_end_decade": {
            "points": merged_rst_pts,
            "v41_audit_12p": 1.51506,
            "v42_14p": v42_res["merged_headline_metrics"]["seven_gate_1T1M_RESET_from_predicted_SET_end_decade"]["v42"],
            "v43_12p": v43_res["merged_headline_metrics"]["seven_gate_1T1M_RESET_from_predicted_SET_end_decade"]["v43_12p"],
            "v44_12p": v44_res["merged_headline_metrics"]["seven_gate_1T1M_RESET_from_predicted_SET_end_decade"]["v44_12p"],
            "v45_12p": float(np.sqrt(merged_rst_pred_sq / merged_rst_pts)),
        },
        "cross_cell_15_groups_SET_median_decade": {
            "v41_audit_median": v44_res["merged_headline_metrics"]["cross_cell_15_groups_2156_scans_median_decade"]["v41_audit_median"],
            "v43_median": v44_res["merged_headline_metrics"]["cross_cell_15_groups_2156_scans_median_decade"]["v43_median"],
            "v44_median": float(np.median(v44_cs)),
            "v45_median": float(np.median(v45_cs)),
            "v45_min_max": [float(np.min(v45_cs)), float(np.max(v45_cs))],
        },
        "cross_cell_15_groups_RESET_median_decade": {
            "v43_median": float(np.median(v43_cr)),
            "v44_median": float(np.median(v44_cr)),
            "v45_median": float(np.median(v45_cr)),
            "v45_min_max": [float(np.min(v45_cr)), float(np.max(v45_cr))],
        },
        "cross_cell_15_groups_FULL_LOOP_median_decade": {
            "v43_median": float(np.median(v43_cl)),
            "v44_median": float(np.median(v44_cl)),
            "v45_median": float(np.median(v45_cl)),
            "v45_min_max": [float(np.min(v45_cl)), float(np.max(v45_cl))],
        },
    }

    full_json = {
        "protocol": (
            "12-parameter quantum-partitioned closed-loop unified ODE model (v4.5): partitions conductance at "
            "universal e^2/h (38.74 uS) into deep-trap TAT, sub-quantum point-contact tunneling, and metallic "
            "channels; anchors reversible filament dissolution G_sw = G - G_base onto each cell's pre-SET "
            "post-forming defect background G_base while preserving exact C^2 zero-bias rate continuity. "
            "Calibrated strictly on training splits; evaluated zero-shot across all 15 array full-loop (-1.70 V) cohorts."
        ),
        "parameter_count": 12,
        "parameters": mdl.to_dict(),
        "NMOS_fit": asdict(nmos),
        "merged_headline_metrics": merged_summary,
        "zero_bias_continuity_audit": zero_bias_audit,
        "zero_bias_step_convergence_1p1V": step_convergence_0v,
        "SET": sets_out,
        "RESET": resets_out,
        "IV41_5V": bridge_5v,
        "cross_cell_15_groups": cross_records,
        "provenance_sha256": {
            "iv41_workbook": sha256_file(WORKBOOK_IV41),
            "iv41_cache_index": sha256_file(CACHE_DIR / "index.json"),
            "bare_set_workbook": sha256_file(HANDOFF_DATA_ROOT / "1R数据.xlsx"),
            "bare_reset_workbook": sha256_file(HANDOFF_DATA_ROOT / "裸RRESET.xlsx"),
        },
    }
    out_json_path.write_text(json.dumps(full_json, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print("[5/5] Summary:", flush=True)
    print(json.dumps(merged_summary, indent=2, ensure_ascii=False), flush=True)
    print(f"All complete in {time.time() - t0:.1f}s! Saved to {ITER09_DIR}", flush=True)


if __name__ == "__main__":
    import sys

    run_all(replay_frozen="--replay-frozen" in sys.argv)
