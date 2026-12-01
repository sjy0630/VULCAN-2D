"""End-to-end calibration, metallic/WF polish & Monte Carlo C2C/D2D verification for Iteration 2026-12-01-01 (v4.8).

Validates:
1. Item 1 — Deterministic 12-Parameter Core Polish (`UnifiedCompactV48`):
   - High-current (>104 uA) constriction hot-spot metallic sintering lifts 1.4 V +0.25 V retention & RESET shoulder
     without disturbing 1.1 V or the 15-group array centering;
   - 3D Holm -> 1D Wiedemann-Franz electrode heat-sinking crossover eliminates Bare 1M's premature 0.55 V RESET
     cliff and improves Bare 1M SET & RESET simultaneously.
2. Item 2 — Task-Separated Seeded Monte Carlo Variability Wrapper (`StochasticVariabilityV48`):
   - Calibrates 4 C2C statistical dispersion parameters strictly from IV41 training splits (0.9-1.3 V, first 70%);
   - Zero-shot predicts the full `p15-p85` experimental shadow bands across held-out gates and all 15 unseen
     cross-array devices (`seed=20261201`).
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
from matplotlib.patches import Patch
import numpy as np
from scipy.optimize import minimize

plt.rcParams["font.sans-serif"] = ["PingFang HK", "Heiti TC", "Songti SC", "Arial Unicode MS", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

from analysis import refit_iv41 as iv
from analysis import validate_joint_gap_set as joint
from analysis.et_two_channel_model import StandaloneNMOS
from analysis.unified_compact_v43 import UnifiedCompactV43
from analysis.unified_compact_v44 import NMOS_GATE_OFFSET_V, UnifiedCompactV44
from analysis.unified_compact_v45 import UnifiedCompactV45
from analysis.unified_compact_v46 import UnifiedCompactV46
from analysis.unified_compact_v47 import UnifiedCompactV47
from analysis.unified_compact_v48 import StochasticVariabilityV48, UnifiedCompactV48
from vulcan2d import validate_shared_device as shared
from vulcan2d.transistor import load_reverse_lookup

REPO_ROOT = Path(__file__).resolve().parents[1]
HANDOFF_DATA_ROOT = REPO_ROOT.parent / "VULCAN-2D-handoff-2026-11-24"
CACHE_DIR = REPO_ROOT.parent / "outputs" / "vulcan-handoff" / "iv41_cache"
WORKBOOK_IV41 = Path("/Users/sujiangyu/Desktop/VULCAN-2D/不同栅压_原始曲线数据.xlsx")
AUDIT_V41_DIR = REPO_ROOT.parent / "outputs" / "VULCAN-2D-v4.1-只读测评-2026-11-27"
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
ITER09_JSON = (
    REPO_ROOT
    / "docs"
    / "model-exploration"
    / "iterations"
    / "2026-11-29-01-量子通道拆分与闭环高阻态跨器件RESET修复"
    / "iteration_2026_11_29_01_results.json"
)
ITER10_JSON = (
    REPO_ROOT
    / "docs"
    / "model-exploration"
    / "iterations"
    / "2026-11-29-02-准欧姆胖肚圆弧与双状态自洽闭环模型"
    / "iteration_2026_11_29_02_results.json"
)
ITER11_JSON = (
    REPO_ROOT
    / "docs"
    / "model-exploration"
    / "iterations"
    / "2026-11-29-03-Simmons薄势垒隧穿与跨器件对称居中修复"
    / "iteration_2026_11_29_03_results.json"
)
EVIDENCE_DIR = REPO_ROOT / "docs" / "model-exploration" / "evidence"
ITER12_DIR = (
    REPO_ROOT
    / "docs"
    / "model-exploration"
    / "iterations"
    / "2026-12-01-01-金属桥烧结热标度与蒙特卡洛随机涨落包络"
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


def rmse(pred: np.ndarray, meas: np.ndarray, mask: np.ndarray) -> float | None:
    if not np.any(mask):
        return None
    r = np.maximum(pred[mask], 1.0e-18) / np.maximum(meas[mask], 1.0e-18)
    return float(np.sqrt(np.mean(np.log10(r) ** 2)))


def suffix(meta: list) -> int:
    name = meta[7]
    return int(name.rsplit("@", 1)[1]) if "@" in name else 1


def calibrate_v48(
    train_set: dict,
    iv41_cohorts: dict,
    bare_set_tr: list,
    bare_rst_tr: list,
    fwd_1t_fn,
    rev_1t_fn,
    v47_params: dict[str, float],
) -> tuple[np.ndarray, float, int]:
    """Joint closed-loop calibration strictly on training splits (warm-started from v4.7)."""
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
                w = 1.8 if k in ("pre_switch", "low_outward", "transition_outward") else 1.25
                raw_t.append((mask_gt055 & sub_m, w))
        if not bare and np.any(ret_low_mask):
            raw_t.append((ret_low_mask, 2.1))

        top_w = 0.30 if bare else (0.20 if name == "0.9" else 0.50 / (len(train_set) - 2))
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

    rst_blocks = []
    rv_1m = bare_rst_tr[0].voltage
    ap_1m = int(np.argmax(np.abs(rv_1m)))
    out_1m = np.arange(len(rv_1m)) <= ap_1m
    msk_1m = np.stack([r.masks["use_unclamped"] for r in bare_rst_tr])
    rst_blocks.append(
        (
            "1M",
            rv_1m,
            True,
            None,
            np.array([read_i_at(s.voltage, s.current, 0.25, "return") for s in bare_set_tr]),
            np.abs(np.stack([r.current for r in bare_rst_tr])),
            msk_1m & out_1m,
            msk_1m & ~out_1m,
            0.28,
        )
    )
    for g in (0.9, 1.0, 1.1, 1.2, 1.3):
        sr, rr = iv41_cohorts[g]["SET"], iv41_cohorts[g]["RESET"]
        sub = set_sub_idx[g]
        rv_g = rr[0].voltage
        ap_g = int(np.argmax(np.abs(rv_g)))
        out_g = np.arange(len(rv_g)) <= ap_g
        msk_g = np.stack([rr[i].masks["use_unclamped"] for i in sub])
        rst_blocks.append(
            (
                str(g),
                rv_g,
                False,
                fwd_1t_fn(g),
                np.array([read_i_at(sr[i].voltage, sr[i].current, 0.25, "return") for i in sub]),
                np.abs(np.stack([rr[i].current for i in sub])),
                msk_g & out_g,
                msk_g & ~out_g,
                0.72 / 5.0,
            )
        )

    p0 = UnifiedCompactV48.from_dict(v47_params).raw.copy()
    bounds = [
        (np.log(20.0), np.log(68.0)),
        (6.6, 8.6),
        (0.85, 1.45),
        (np.log(2.5e-9), np.log(1.5e-8)),
        (1.80, 2.65),
        (1.52, 1.76),
        (9.5, 13.5),
        (0.54, 0.88),
        (3.4, 6.4),
        (np.log(3.5e4), np.log(2.2e5)),
        (np.log(3.5e-7), np.log(7.5e-7)),
        (4.5, 12.0),
    ]
    p0 = np.clip(p0, [b[0] for b in bounds], [b[1] for b in bounds])

    fc_cache = {g: UnifiedCompactV48._prep_1t(fwd_1t_fn(g)) for g in (0.9, 1.0, 1.1, 1.2, 1.3)}
    fc_raw_cache = {g: fwd_1t_fn(g) for g in (0.9, 1.0, 1.1, 1.2, 1.3)}
    rc_cache = {g: UnifiedCompactV48._prep_1t(rev_1t_fn(g)) for g in (0.9, 1.0, 1.1, 1.2, 1.3)}

    def eval_losses(p: np.ndarray) -> tuple[float, float]:
        mdl = UnifiedCompactV48(p)
        mse_s = 0.0
        g_end_map, g_base_map, lam_end_map = {}, {}, {}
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
            lam_end_map[key_n] = mdl.last_lambda_wave[:, -1].copy()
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
        for key_n, r_volt, bare, fc_1t, i_set25, obs, msk_o, msk_r, w in rst_blocks:
            g_pred_end = g_end_map[key_n]
            g_base = g_base_map[key_n]
            lam_pred_end = lam_end_map[key_n]
            c1t_p = None if bare else fc_cache[float(key_n)]
            r1t_p = None if bare else rc_cache[float(key_n)]
            pred_auto, _, _ = mdl.simulate_reset(
                r_volt,
                g_pred_end,
                r1t_p,
                fwd_1t_curve=c1t_p,
                step=0.035,
                max_sub=22,
                g_hrs_floor=g_base,
                lam0_entry=lam_pred_end,
            )

            g_at_25 = mdl.invert_read_to_g0(0.25, i_set25, fc_1t, lam=1.0)
            g_meas_end = mdl.relax_from_read_to_zero(g_at_25, 0.25, fwd_1t=c1t_p, rev_1t=r1t_p, step=0.050)
            pred_meas, _, _ = mdl.simulate_reset(
                r_volt, g_meas_end, r1t_p, fwd_1t_curve=c1t_p, step=0.035, max_sub=22, g_hrs_floor=None
            )

            lo_a = float(np.mean(np.log10(np.maximum(pred_auto[msk_o], 1.0e-18) / np.maximum(obs[msk_o], 1.0e-18)) ** 2))
            lr_a = float(np.mean(np.log10(np.maximum(pred_auto[msk_r], 1.0e-18) / np.maximum(obs[msk_r], 1.0e-18)) ** 2))
            l_auto = 0.58 * lo_a + 0.42 * lr_a

            msk_all = msk_o | msk_r
            l_meas = float(np.mean(np.log10(np.maximum(pred_meas[msk_all], 1.0e-18) / np.maximum(obs[msk_all], 1.0e-18)) ** 2))
            tot_r += w * (0.72 * l_auto + 0.28 * l_meas)
        return mse_s, tot_r

    t_eval0 = time.time()
    s_l0, r_l0 = eval_losses(p0)
    j0 = s_l0 + 0.28 * r_l0
    print(f"  Initial v4.8 SET loss = {s_l0:.4f}, RESET loss = {r_l0:.4f}, joint = {j0:.4f} (1 eval = {time.time()-t_eval0:.2f}s)", flush=True)

    idx_s1 = [7, 8, 9, 10, 11]

    def f_s1(x_sub):
        p = p0.copy()
        p[idx_s1] = x_sub
        ls, lr = eval_losses(p)
        return ls + 0.28 * lr

    res1 = minimize(
        f_s1,
        p0[idx_s1],
        method="Powell",
        bounds=[bounds[i] for i in idx_s1],
        options={"maxfev": 48, "ftol": 1.5e-3, "xtol": 2.5e-3},
    )
    p1 = p0.copy()
    if res1.fun < j0:
        p1[idx_s1] = res1.x
    j1 = float(min(res1.fun, j0))
    print(f"  Stage 1 converged (loss={j1:.4f}, nfev={res1.nfev})", flush=True)

    idx_s2 = [1, 2, 4, 5, 6, 7, 8, 9, 10]

    def f_s2(x_sub):
        p = p1.copy()
        p[idx_s2] = x_sub
        ls, lr = eval_losses(p)
        return ls + 0.28 * lr

    res2 = minimize(
        f_s2,
        p1[idx_s2],
        method="Powell",
        bounds=[bounds[i] for i in idx_s2],
        options={"maxfev": 58, "ftol": 1.2e-3, "xtol": 2.5e-3},
    )
    p2 = p1.copy()
    if res2.fun < j1:
        p2[idx_s2] = res2.x
    j2 = float(min(res2.fun, j1))
    print(f"  Stage 2 converged (loss={j2:.4f}, nfev={res2.nfev})", flush=True)

    def f_s3(x_all):
        ls, lr = eval_losses(x_all)
        return ls + 0.28 * lr

    res3 = minimize(
        f_s3,
        p2,
        method="L-BFGS-B",
        bounds=bounds,
        options={"maxiter": 3, "maxfun": 42, "ftol": 2.0e-4, "eps": 3.0e-3},
    )
    p_best = res3.x if res3.fun <= j2 else p2
    best_fun = float(min(res3.fun, j2))
    return p_best, best_fun, int(res1.nfev + res2.nfev + res3.nfev)


def run_all(replay_frozen: bool = False):
    t0 = time.time()
    ITER12_DIR.mkdir(parents=True, exist_ok=True)
    idx = json.loads((CACHE_DIR / "index.json").read_text(encoding="utf-8"))
    nmos = StandaloneNMOS.fit_fig2b(REPO_ROOT / "vulcan2d/data/fig2b_transistor_lookup.json")
    rev_lookup = load_reverse_lookup()

    v41_audit = json.loads((AUDIT_V41_DIR / "scores.json").read_text(encoding="utf-8"))
    v41_cross = json.loads((AUDIT_V41_DIR / "cross_cell_scores.json").read_text(encoding="utf-8"))
    v43_res = json.loads(ITER07_JSON.read_text(encoding="utf-8"))
    v44_res = json.loads(ITER08_JSON.read_text(encoding="utf-8"))
    v45_res = json.loads(ITER09_JSON.read_text(encoding="utf-8"))
    v46_res = json.loads(ITER10_JSON.read_text(encoding="utf-8"))
    v47_res = json.loads(ITER11_JSON.read_text(encoding="utf-8"))
    mdl47 = UnifiedCompactV47.from_dict(v47_res["parameters"])

    def fwd_1t(g: float, offset_v: float = NMOS_GATE_OFFSET_V):
        return nmos.monotone_table(g, scale=1.0, offset_v=offset_v, vmax=6.0)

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

    out_json_path = ITER12_DIR / "iteration_2026_12_01_01_results.json"
    if replay_frozen and out_json_path.exists():
        prev_j = json.loads(out_json_path.read_text(encoding="utf-8"))
        mdl = UnifiedCompactV48.from_dict(prev_j["parameters"])
        print("[1/6] Loaded frozen calibrated 12-parameter v4.8 model...", flush=True)
    else:
        print("[1/6] Calibrating 12-parameter v4.8 deterministic core strictly on training splits...", flush=True)
        x_v48, joint_loss_f, tot_nfev = calibrate_v48(
            train_set, iv41_cohorts, bs[:14], br[:14], fwd_1t, rev_1t, v47_res["parameters"]
        )
        mdl = UnifiedCompactV48(x_v48)
        print(f"  Core converged in {time.time() - t0:.1f}s (joint_loss={joint_loss_f:.4f}, nfev={tot_nfev})", flush=True)

    print("[2/6] Calibrating StochasticVariabilityV48 C2C dispersions strictly from IV41 training splits...", flush=True)
    var_wrapper = StochasticVariabilityV48.calibrate_from_training_splits(mdl, iv41_cohorts)
    print(f"  VariabilityConfig = {var_wrapper.config.to_dict()}", flush=True)

    print("[3/6] Auditing deterministic held-out SET + RESET & Monte Carlo bands across all 8 groups...", flush=True)
    sets_out, resets_out, zero_bias_audit = {}, {}, {}
    sim_end_states, sim_base_states, sim_lam_states = {}, {}, {}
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
        lam_end0 = mdl.last_set_end_lambda.copy()
        fine = mdl.simulate_set(
            v, g0, None if bare else nmos, gate, peak, step=0.00625, iterations=25, v_anchor_outward=0.50
        )[0]
        sim_end_states[name] = {row.label: g_e for (_, row, _), g_e in zip(items, g_end0)}
        sim_base_states[name] = {row.label: 0.90 * g_i for (_, row, _), g_i in zip(items, g0)}
        sim_lam_states[name] = {row.label: l_e for (_, row, _), l_e in zip(items, lam_end0)}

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
                    "v45": v45_res["SET"][name]["scores"][k]["v45"],
                    "v46": v46_res["SET"][name]["scores"][k]["v46"],
                    "v47": v47_res["SET"][name]["scores"][k]["v47"],
                    "v48": rmse(pred, obs, sm),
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
                "v47": v47_res["SET"][name]["SET_step_halving_max_decade"]["v47"],
                "v48": float(np.max(np.abs(np.log10(pred[mask] / fine[mask])))),
            },
            "SET_max_voltage_balance_V": float(np.max(np.abs((vh + mdl.rc * pred + v1t - v)[bal]))),
            "SET_return_0p25V_readback": {
                "measured_median_uA": float(np.median(ret_meas_025) * 1e6),
                "v47_prediction_median_uA": v47_res["SET"][name]["SET_return_0p25V_readback"]["v47_prediction_median_uA"],
                "v48_prediction_median_uA": float(np.median(ret_pred_025) * 1e6),
                "v47_RMSE_decade": v47_res["SET"][name]["SET_return_0p25V_readback"]["v47_RMSE_decade"],
                "v48_RMSE_decade": rmse(ret_pred_025, ret_meas_025, np.ones(len(pred), dtype=bool)),
            },
        }
        if bare:
            m_idx_c = [joint.clamp_indices(v, c, 1.0e-3) for c in obs]
            p_idx_c = [joint.clamp_indices(v, c, 1.0e-3) for c in pred]
            pairs = [(v[x], v[y]) for x, y in zip(m_idx_c, p_idx_c) if y is not None]
            sets_out[name]["clamp_mae_V"] = float(np.mean([abs(x - y) for x, y in pairs]))
        if name in ("1M", "0.9", "1.1", "1.4"):
            raw_uncl = np.stack([row.masks["use_unclamped"] for _, row, _ in items])
            pred47 = mdl47.simulate_set(
                v,
                mdl47.invert_read_to_g0(0.50, raw_r, fc, lam=float(mdl47.prior_lambda(peak))),
                None if bare else nmos,
                gate,
                peak,
                step=0.0125,
                iterations=25,
                v_anchor_outward=0.50,
            )[0]
            disp_m = (mask | (out & (v >= 2.4))) if bare else (mask | ((~out) & raw_uncl & (v >= 0.10)))
            set_plot_data[name] = (v, obs, disp_m, pred47, pred, g0)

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
        lam_pred = np.array([sim_lam_states[name][sr[i].label] for i in m_idx])
        cascade = mdl.simulate_reset(
            rv, entry_pred, rc_c, fwd_1t_curve=fc, step=0.012, g_hrs_floor=base_pred, lam0_entry=lam_pred
        )[0]

        g_med0 = np.array([float(np.median(entry_pred))])
        b_med0 = np.array([float(np.median(base_pred))])
        l_med0 = np.array([float(np.median(lam_pred))])
        r_p_v48, dec_p = mdl.dlnG_ds(+1.0e-5, g_med0, l_med0, fc, rc_c, g_hrs_floor=b_med0)
        r_m_v48, _ = mdl.dlnG_ds(-1.0e-5, g_med0, l_med0, fc, rc_c, g_hrs_floor=b_med0)
        zero_bias_audit[name] = {
            "v47_abs_slope_discontinuity_per_V": v47_res["zero_bias_continuity_audit"][name]["v47_abs_slope_discontinuity_per_V"],
            "v48_dlnG_ds_0plus_per_V": float(r_p_v48[0]),
            "v48_dlnG_ds_0minus_per_V": float(r_m_v48[0]),
            "v48_abs_slope_discontinuity_per_V": float(abs(r_p_v48[0] - r_m_v48[0])),
            "v48_healed_lambda_at_0V": float(l_med0[0]),
            "v48_mechanisms_at_0V": {k: float(val[0]) for k, val in dec_p.items()},
        }

        if not bare:
            merged_rst_meas_sq += float(np.sum(np.log10(anc_m[mask_m] / obs_m[mask_m]) ** 2))
            merged_rst_pred_sq += float(np.sum(np.log10(cascade[mask_m] / obs_m[mask_m]) ** 2))
            merged_rst_pts += int(mask_m.sum())

        v_s_tmp = sr[0].voltage
        raw_r_tmp = np.array([read_i_at(sr[i].voltage, sr[i].current, 0.50, "outward") for i in m_idx])
        pk_tmp = 2.5 if bare else 1.5
        g0_47 = mdl47.invert_read_to_g0(0.50, raw_r_tmp, fc, lam=float(mdl47.prior_lambda(pk_tmp)))
        g_end47 = mdl47.simulate_set(
            v_s_tmp, g0_47, None if bare else nmos, gate, pk_tmp, step=0.0125, iterations=25, v_anchor_outward=0.50
        )[3]
        casc47 = mdl47.simulate_reset(
            rv, g_end47, rc_c, fwd_1t_curve=fc, step=0.012, g_hrs_floor=0.90 * g0_47, lam0_entry=mdl47.last_set_end_lambda
        )[0]

        resets_out[name] = {
            "n_paired": int(len(m_idx)),
            "points": int(mask_m.sum()),
            "RESET_step_halving_max_decade": {
                "v47": v47_res["RESET"][name]["RESET_step_halving_max_decade"]["v47"],
                "v48": rst_step_max,
            },
            "measured_SET_return_RMSE": {
                "v43": v43_res["RESET"][name]["measured_SET_return_RMSE"]["v43"],
                "v45": v45_res["RESET"][name]["measured_SET_return_RMSE"]["v45"],
                "v46": v46_res["RESET"][name]["measured_SET_return_RMSE"]["v46"],
                "v47": v47_res["RESET"][name]["measured_SET_return_RMSE"]["v47"],
                "v48": rmse(anc_m, obs_m, mask_m),
            },
            "predicted_SET_end_RMSE": {
                "v43": v43_res["RESET"][name]["predicted_SET_end_RMSE"]["v43"],
                "v45": v45_res["RESET"][name]["predicted_SET_end_RMSE"]["v45"],
                "v46": v46_res["RESET"][name]["predicted_SET_end_RMSE"]["v46"],
                "v47": v47_res["RESET"][name]["predicted_SET_end_RMSE"]["v47"],
                "v48": rmse(cascade, obs_m, mask_m),
            },
            "predicted_SET_end_outward_RMSE": {
                "v47": v47_res["RESET"][name]["predicted_SET_end_outward_RMSE"]["v47"],
                "v48": rmse(cascade, obs_m, mask_m & out_rv),
            },
            "predicted_SET_end_return_RMSE": {
                "v47": v47_res["RESET"][name]["predicted_SET_end_return_RMSE"]["v47"],
                "v48": rmse(cascade, obs_m, mask_m & ~out_rv),
            },
            "entry_G_uS_median": {
                "measured_SET_return": float(np.median(entry_meas[m_idx]) * 1e6),
                "v47_predicted_SET_end": v47_res["RESET"][name]["entry_G_uS_median"]["v47_predicted_SET_end"],
                "v48_predicted_SET_end": float(np.median(entry_pred) * 1e6),
            },
        }
        if name in ("1M", "0.9", "1.1", "1.4"):
            mc_g = var_wrapper.simulate_ensemble_loop(
                v_s_tmp,
                rv,
                set_plot_data[name][5],
                None if bare else nmos,
                gate,
                rev_1t_fn=rev_1t,
                v_reset_prev=pk_tmp,
                n_mc=64,
                include_d2d=False,
                seed=20261201 + hash(name) % 997,
            )
            rst_plot_data[name] = (rv, obs_m, mask_m, anc_m, casc47, cascade, mc_g)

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
            "v45": v45_res["IV41_5V"]["outward_RMSE"]["v45"],
            "v46": v46_res["IV41_5V"]["outward_RMSE"]["v46"],
            "v47": v47_res["IV41_5V"]["outward_RMSE"]["v47"],
            "v48": rmse(pr5, obs5, mo5),
        },
        "return_RMSE": {
            "v45": v45_res["IV41_5V"]["return_RMSE"]["v45"],
            "v46": v46_res["IV41_5V"]["return_RMSE"]["v46"],
            "v47": v47_res["IV41_5V"]["return_RMSE"]["v47"],
            "v48": rmse(pr5, obs5, mr5),
        },
        "step_halving_outward_decade": float(np.max(np.abs(np.log10(pr5[mo5] / fn5[mo5])))),
        "step_halving_return_decade": float(np.max(np.abs(np.log10(pr5[mr5] / fn5[mr5])))),
    }

    print("[4/6] Running zero-shot deterministic + seeded N=64 Monte Carlo replay across all 15 array groups...", flush=True)
    fc_1p1, rc_1p1 = fwd_1t(1.1), rev_1t(1.1)
    cross_records = {}
    cross_plot_cache = {}
    mc_cov_rst_list, mc_cov_loop_list, mc_bw_err_list = [], [], []

    for idx_sh, sheet in enumerate(range(14, 29)):
        coh, _ = iv.load_cohort(idx, CACHE_DIR, sheet, 1.1)
        lab = idx["names"][sheet - 1].split("_", 1)[1]
        s_rows, r_rows = coh["SET"], coh["RESET"]
        n_pair = min(len(s_rows), len(r_rows))
        v_s, v_r = s_rows[0].voltage, r_rows[0].voltage
        rev_pk = float(np.max(np.abs(v_r)))

        init_all = np.array([read_i_at(r.voltage, r.current, 0.50, "outward") for r in s_rows])
        g0_48_all = mdl.invert_read_to_g0(0.50, init_all, fc_1p1, lam=float(mdl.prior_lambda(rev_pk)))
        ps48_all, _, _, _, _, _ = mdl.simulate_set(
            v_s, g0_48_all, nmos, 1.1, rev_pk, step=0.0125, iterations=25, v_anchor_outward=0.50
        )
        meas_s_all = np.stack([np.abs(r.current) for r in s_rows])
        msk_s_gt055 = np.stack([r.masks["use_unclamped"] for r in s_rows]) & (v_s > 0.55)

        init_p = init_all[:n_pair]
        meas_s_p = meas_s_all[:n_pair]
        meas_r_p = np.stack([np.abs(r.current) for r in r_rows[:n_pair]])
        msk_s_loop = np.stack([r.masks["use_unclamped"] for r in s_rows[:n_pair]]) & (v_s > 0.05)
        msk_r_loop = np.stack([r.masks["use_unclamped"] for r in r_rows[:n_pair]]) & (np.abs(v_r) > 0.05)
        ap_vs = int(v_s.argmax())
        ap_vr = int(np.argmax(np.abs(v_r)))
        out_vr = np.arange(len(v_r)) <= ap_vr

        v_loop_c = np.r_[v_s, v_r[1:]]
        # 1. Strict Zero-Shot Deterministic v4.8
        cur_lp48, _, _, _, _ = mdl.integrate_waveform(
            v_loop_c, g0_48_all[:n_pair], fc_1p1, rc_1p1, v_reset_prev=rev_pk, step=0.0125
        )
        ps48_p = np.abs(cur_lp48[:, : len(v_s)])
        pr48_p = np.abs(np.c_[cur_lp48[:, len(v_s) - 1], cur_lp48[:, len(v_s) :]])

        # 2. Task-Separated 1-Point +5 V 1T Calibrated Deterministic v4.8
        i_apex_med = float(np.median(meas_s_p[:, ap_vs]))
        dv_th_cell = mdl.fit_cell_gate_offset(i_apex_med, nmos, 1.1, v_apex=float(v_s.max()))
        fc_cell = fwd_1t(1.1, offset_v=NMOS_GATE_OFFSET_V + dv_th_cell)
        rc_cell = rev_1t(float(np.clip(1.1 + dv_th_cell, 0.85, 1.55)))
        g0_48_cal = mdl.invert_read_to_g0(0.50, init_p, fc_cell, lam=float(mdl.prior_lambda(rev_pk)))
        cur_lp48_cal, _, _, _, _ = mdl.integrate_waveform(
            v_loop_c, g0_48_cal, fc_cell, rc_cell, v_reset_prev=rev_pk, step=0.0125
        )
        ps48_cal = np.abs(cur_lp48_cal[:, : len(v_s)])
        pr48_cal = np.abs(np.c_[cur_lp48_cal[:, len(v_s) - 1], cur_lp48_cal[:, len(v_s) :]])

        # 3. Task-Separated Zero-Shot Seeded Monte Carlo C2C+D2D Envelope (N=64, seed=20261201+idx_sh)
        mc_cell = var_wrapper.simulate_ensemble_loop(
            v_s,
            v_r,
            g0_48_all[:n_pair],
            nmos,
            1.1,
            rev_1t_fn=rev_1t,
            v_reset_prev=rev_pk,
            n_mc=64,
            include_d2d=True,
            seed=20261201 + idx_sh,
        )
        in_r = (meas_r_p >= mc_cell["rst_p15"][None, :]) & (meas_r_p <= mc_cell["rst_p85"][None, :])
        in_s = (meas_s_p >= mc_cell["set_p15"][None, :] * 0.85) & (meas_s_p <= mc_cell["set_p85"][None, :] * 1.15)
        cov_r = float(np.mean(in_r[msk_r_loop]))
        cov_lp = float((in_s[msk_s_loop].sum() + in_r[msk_r_loop].sum()) / (msk_s_loop.sum() + msk_r_loop.sum()))
        mr_q15, mr_q85 = np.quantile(meas_r_p, [0.15, 0.85], axis=0)
        v_mid_m = np.abs(v_r) >= 0.20
        bw_meas = float(np.median(np.log10(np.maximum(mr_q85[v_mid_m], 1e-18) / np.maximum(mr_q15[v_mid_m], 1e-18))))
        bw_pred = float(np.median(np.log10(np.maximum(mc_cell["rst_p85"][v_mid_m], 1e-18) / np.maximum(mc_cell["rst_p15"][v_mid_m], 1e-18))))
        mc_cov_rst_list.append(cov_r)
        mc_cov_loop_list.append(cov_lp)
        mc_bw_err_list.append(abs(bw_pred - bw_meas))

        def _loop_rmse(ps_x, pr_x):
            sq_s = float(np.sum(np.log10(np.maximum(ps_x[msk_s_loop], 1e-18) / np.maximum(meas_s_p[msk_s_loop], 1e-18)) ** 2))
            sq_r = float(np.sum(np.log10(np.maximum(pr_x[msk_r_loop], 1e-18) / np.maximum(meas_r_p[msk_r_loop], 1e-18)) ** 2))
            return float(np.sqrt((sq_s + sq_r) / (msk_s_loop.sum() + msk_r_loop.sum())))

        prev47 = v47_res["cross_cell_15_groups"][lab]
        cross_records[lab] = {
            "scans": len(s_rows),
            "paired_loops": n_pair,
            "v_reset_peak_V": -rev_pk,
            "cell_I_sat_5V_median_uA": i_apex_med * 1e6,
            "cell_fitted_Delta_Vth_mV": dv_th_cell * 1e3,
            "SET_all_rmse": {
                "v45": prev47["SET_all_rmse"]["v45"],
                "v46_zero_shot": prev47["SET_all_rmse"]["v46_zero_shot"],
                "v47_zero_shot": prev47["SET_all_rmse"]["v47_zero_shot"],
                "v48_zero_shot": rmse(ps48_all, meas_s_all, msk_s_gt055),
                "v48_1t_calibrated_task": rmse(ps48_cal, meas_s_p, msk_s_gt055[:n_pair]),
            },
            "RESET_all_rmse": {
                "oracle_single_curve_floor": prev47["RESET_all_rmse"]["oracle_single_curve_floor"],
                "v45": prev47["RESET_all_rmse"]["v45"],
                "v46_zero_shot": prev47["RESET_all_rmse"]["v46_zero_shot"],
                "v47_zero_shot": prev47["RESET_all_rmse"]["v47_zero_shot"],
                "v47_zero_shot_outward": prev47["RESET_all_rmse"]["v47_zero_shot_outward"],
                "v48_zero_shot": rmse(pr48_p, meas_r_p, msk_r_loop),
                "v48_zero_shot_outward": rmse(pr48_p, meas_r_p, msk_r_loop & out_vr),
                "v48_zero_shot_return": rmse(pr48_p, meas_r_p, msk_r_loop & ~out_vr),
                "v48_1t_calibrated_task": rmse(pr48_cal, meas_r_p, msk_r_loop),
            },
            "full_loop_rmse": {
                "v45": prev47["full_loop_rmse"]["v45"],
                "v46_zero_shot": prev47["full_loop_rmse"]["v46_zero_shot"],
                "v47_zero_shot": prev47["full_loop_rmse"]["v47_zero_shot"],
                "v48_zero_shot": _loop_rmse(ps48_p, pr48_p),
                "v48_1t_calibrated_task": _loop_rmse(ps48_cal, pr48_cal),
            },
            "monte_carlo_p15_p85_envelope_task": {
                "n_mc": 64,
                "seed": 20261201 + idx_sh,
                "RESET_empirical_coverage_pct": cov_r * 100.0,
                "full_loop_empirical_coverage_pct": cov_lp * 100.0,
                "measured_RESET_p15_p85_width_decade": bw_meas,
                "predicted_RESET_p15_p85_width_decade": bw_pred,
            },
        }
        if lab in ("222", "333", "422", "111", "322", "阵列_311"):
            cross_plot_cache[lab] = (v_s, v_r, meas_s_p, meas_r_p, ps48_p, pr48_p, ps48_cal, pr48_cal, mc_cell)

    print("[5/6] Rendering deterministic polish + Monte Carlo variability envelope figures...", flush=True)
    panel_specs = [
        ("222", "阵列_222", "#1f5a8a"),
        ("333", "阵列_333", "#0f766e"),
        ("422", "阵列_422", "#b45309"),
        ("111", "阵列_111 (组111)", "#4338ca"),
        ("322", "阵列_322 (组322)", "#7e22ce"),
        ("阵列_311", "阵列_311", "#be123c"),
    ]

    # Figure 0: Fan Xiang's 1x3 layout with BOTH deterministic v4.8 center & zero-shot Monte Carlo p15-p85 envelope!
    fig3, axes3 = plt.subplots(1, 3, figsize=(13.8, 4.45), layout="constrained")
    for ax, (lab, disp_title, col_hex) in zip(axes3, panel_specs[:3]):
        vs_p, vr_p, ms_p, mr_p, ps48_x, pr48_x, ps48_c, pr48_c, mc_c = cross_plot_cache[lab]
        ms_med, mr_med = np.median(ms_p, axis=0), np.median(mr_p, axis=0)
        ms_q15, ms_q85 = np.quantile(ms_p, [0.15, 0.85], axis=0)
        mr_q15, mr_q85 = np.quantile(mr_p, [0.15, 0.85], axis=0)
        ap_s, ap_r = int(vs_p.argmax()), int(np.abs(vr_p).argmax())
        for sl_s in (slice(0, ap_s + 1), slice(ap_s, len(vs_p))):
            idx_s = np.arange(len(vs_p))[sl_s]
            idx_s = idx_s[np.abs(vs_p[idx_s]) > 0.015]
            ax.fill_between(vs_p[idx_s], ms_q15[idx_s], ms_q85[idx_s], color=col_hex, alpha=0.12)
            ax.fill_between(vs_p[idx_s], mc_c["set_p15"][idx_s], mc_c["set_p85"][idx_s], facecolor="none", edgecolor="#334155", hatch="///", linewidth=0.6, alpha=0.35)
            ax.plot(vs_p[idx_s], ms_med[idx_s], color=col_hex, lw=2.1)
            ax.plot(vs_p[idx_s], np.median(ps48_x, axis=0)[idx_s], color=col_hex, ls="--", lw=2.1)
            ax.plot(vs_p[idx_s], np.median(ps48_c, axis=0)[idx_s], color="#111827", ls="-.", lw=1.35, alpha=0.82)
        for sl_r in (slice(0, ap_r + 1), slice(ap_r, len(vr_p))):
            idx_r = np.arange(len(vr_p))[sl_r]
            idx_r = idx_r[np.abs(vr_p[idx_r]) > 0.015]
            ax.fill_between(vr_p[idx_r], mr_q15[idx_r], mr_q85[idx_r], color=col_hex, alpha=0.12)
            ax.fill_between(vr_p[idx_r], mc_c["rst_p15"][idx_r], mc_c["rst_p85"][idx_r], facecolor="none", edgecolor="#334155", hatch="///", linewidth=0.6, alpha=0.35)
            ax.plot(vr_p[idx_r], mr_med[idx_r], color=col_hex, lw=2.1)
            ax.plot(vr_p[idx_r], np.median(pr48_x, axis=0)[idx_r], color=col_hex, ls="--", lw=2.1)
            ax.plot(vr_p[idx_r], np.median(pr48_c, axis=0)[idx_r], color="#111827", ls="-.", lw=1.35, alpha=0.82)
        rec = cross_records[lab]
        mc_info = rec["monte_carlo_p15_p85_envelope_task"]
        ax.set_yscale("log")
        ax.set_ylim(3.0e-11, 1.5e-4)
        ax.set_xlim(-1.85, 5.15)
        ax.set_xlabel("$V_{\\mathrm{app}}$ (V)")
        ax.set_ylabel("$|I|$ (A)")
        ax.set_title(disp_title, fontsize=11.5, weight="bold", color=col_hex)
        ax.text(
            0.96,
            0.06,
            f"v4.8 零样本 = {rec['full_loop_rmse']['v48_zero_shot']:.3f} (+1T: {rec['full_loop_rmse']['v48_1t_calibrated_task']:.3f})\n"
            f"MC 包络覆盖率 = {mc_info['RESET_empirical_coverage_pct']:.0f}% (宽 {mc_info['predicted_RESET_p15_p85_width_decade']:.2f} dec)",
            transform=ax.transAxes,
            ha="right",
            va="bottom",
            fontsize=8.1,
            bbox={"boxstyle": "round,pad=0.28", "facecolor": "white", "edgecolor": ".82", "alpha": 0.9},
        )
        ax.grid(alpha=0.18)
    h3 = [
        Patch(facecolor="#0f766e", alpha=0.18, label="实测 p15–p85 阴影带"),
        Patch(facecolor="none", edgecolor="#334155", hatch="///", alpha=0.55, label="v4.8 零样本 MC p15–p85 包络"),
        Line2D([], [], color=".15", lw=2.1, label="实测中位曲线"),
        Line2D([], [], color=".15", ls="--", lw=2.1, label="v4.8 确定性中心线"),
        Line2D([], [], color="#111827", ls="-.", lw=1.35, label="v4.8 + 单点1T校准"),
    ]
    axes3[1].legend(handles=h3, loc="lower right", fontsize=7.2, frameon=True, framealpha=0.9)
    fig3.savefig(ITER12_DIR / "00_fanxiang_3panel_stochastic_envelope.png", dpi=200)
    plt.close(fig3)

    # Figure 1: 6-panel showcase overlaying Measured p15-p85 + v4.8 Deterministic + v4.8 Monte Carlo p15-p85 + 6 sample stochastic loops!
    fig, axes = plt.subplots(2, 3, figsize=(14.0, 8.4), layout="constrained")
    for ax, (lab, disp_title, col_hex) in zip(axes.flat, panel_specs):
        vs_p, vr_p, ms_p, mr_p, ps48_x, pr48_x, ps48_c, pr48_c, mc_c = cross_plot_cache[lab]
        ms_med, mr_med = np.median(ms_p, axis=0), np.median(mr_p, axis=0)
        ms_q15, ms_q85 = np.quantile(ms_p, [0.15, 0.85], axis=0)
        mr_q15, mr_q85 = np.quantile(mr_p, [0.15, 0.85], axis=0)
        ap_s, ap_r = int(vs_p.argmax()), int(np.abs(vr_p).argmax())

        for sl_s in (slice(0, ap_s + 1), slice(ap_s, len(vs_p))):
            idx_s = np.arange(len(vs_p))[sl_s]
            idx_s = idx_s[np.abs(vs_p[idx_s]) > 0.015]
            ax.fill_between(vs_p[idx_s], ms_q15[idx_s], ms_q85[idx_s], color=col_hex, alpha=0.14)
            for k_samp in range(0, 30, 6):
                ax.plot(vs_p[idx_s], mc_c["set_samples"][k_samp, idx_s], color="#475569", lw=0.55, alpha=0.22)
            ax.plot(vs_p[idx_s], mc_c["set_p15"][idx_s], color="#334155", ls=":", lw=1.25, alpha=0.85)
            ax.plot(vs_p[idx_s], mc_c["set_p85"][idx_s], color="#334155", ls=":", lw=1.25, alpha=0.85)
            ax.plot(vs_p[idx_s], ms_med[idx_s], color=col_hex, lw=2.05)
            ax.plot(vs_p[idx_s], np.median(ps48_x, axis=0)[idx_s], color=col_hex, ls="--", lw=2.1)
        for sl_r in (slice(0, ap_r + 1), slice(ap_r, len(vr_p))):
            idx_r = np.arange(len(vr_p))[sl_r]
            idx_r = idx_r[np.abs(vr_p[idx_r]) > 0.015]
            ax.fill_between(vr_p[idx_r], mr_q15[idx_r], mr_q85[idx_r], color=col_hex, alpha=0.14)
            for k_samp in range(0, 30, 6):
                ax.plot(vr_p[idx_r], mc_c["rst_samples"][k_samp, idx_r], color="#475569", lw=0.55, alpha=0.22)
            ax.plot(vr_p[idx_r], mc_c["rst_p15"][idx_r], color="#334155", ls=":", lw=1.25, alpha=0.85)
            ax.plot(vr_p[idx_r], mc_c["rst_p85"][idx_r], color="#334155", ls=":", lw=1.25, alpha=0.85)
            ax.plot(vr_p[idx_r], mr_med[idx_r], color=col_hex, lw=2.05)
            ax.plot(vr_p[idx_r], np.median(pr48_x, axis=0)[idx_r], color=col_hex, ls="--", lw=2.1)

        rec = cross_records[lab]
        mc_info = rec["monte_carlo_p15_p85_envelope_task"]
        ax.set_yscale("log")
        ax.set_ylim(3.0e-11, 1.6e-4)
        ax.set_xlim(-1.85, 5.15)
        ax.set_xlabel("$V_{\\mathrm{app}}$ (V)")
        ax.set_ylabel("$|I|$ (A)")
        ax.set_title(
            f"{disp_title} | 确定性全环: {rec['full_loop_rmse']['v48_zero_shot']:.3f} dec (+1T: {rec['full_loop_rmse']['v48_1t_calibrated_task']:.3f})\n"
            f"MC p15–p85 覆盖率: {mc_info['RESET_empirical_coverage_pct']:.0f}% | 带宽: 实测 {mc_info['measured_RESET_p15_p85_width_decade']:.2f} vs 预测 {mc_info['predicted_RESET_p15_p85_width_decade']:.2f} dec",
            fontsize=8.5,
            weight="bold",
            color=col_hex,
        )
        ax.grid(alpha=0.20)
    legend_h = [
        Patch(facecolor="#0f766e", alpha=0.18, label="Measured p15–p85 实验阴影带"),
        Line2D([], [], color="#0f766e", lw=2.05, label="Measured median 实测中位"),
        Line2D([], [], color="#0f766e", ls="--", lw=2.1, label="v4.8 确定性核心 (12p 零样本)"),
        Line2D([], [], color="#334155", ls=":", lw=1.35, label="v4.8 MC 零样本 p15 / p85 包络界"),
        Line2D([], [], color="#475569", lw=0.7, alpha=0.5, label="v4.8 MC 单圈随机采样轨迹"),
    ]
    axes[0, 1].legend(handles=legend_h, loc="lower right", frameon=True, framealpha=0.92, fontsize=7.3)
    fig.suptitle(
        "Iteration 2026-12-01-01 (v4.8) | Zero-Shot Deterministic Center + Seeded Monte Carlo C2C/D2D Envelope (N=64)",
        weight="bold",
        fontsize=11.1,
    )
    fig.savefig(ITER12_DIR / "01_cross_cell_6panel_mc_variability_envelope.png", dpi=195)
    plt.close(fig)

    # Figure 2: Direct Proof of Item 1 Fixes (Left = Bare 1M Wiedemann-Franz RESET fix; Right = 1.4 V Metallic Sintering fix)
    fig, axes = plt.subplots(1, 2, figsize=(12.4, 4.7), layout="constrained")
    rv1, robs1, rmsk1, anc48_1, casc47_1, casc48_1, mc_1m = rst_plot_data["1M"]
    rv1_abs = np.abs(rv1)
    ap1 = int(rv1_abs.argmax())
    c_out1 = np.flatnonzero((np.arange(rv1_abs.size) <= ap1) & rmsk1.any(axis=0))
    q10_1, med_1, q90_1 = np.nanquantile(np.where(rmsk1[:, c_out1], robs1[:, c_out1], np.nan), [0.1, 0.5, 0.9], axis=0) * 1e6
    axes[0].fill_between(rv1_abs[c_out1], q10_1, q90_1, color=".85", alpha=0.65, label="Measured Bare 1M p10–p90")
    axes[0].plot(rv1_abs[c_out1], med_1, color=".12", lw=2.1, label="Measured Bare 1M median")
    axes[0].plot(rv1_abs[c_out1], np.median(casc47_1[:, c_out1], axis=0) * 1e6, color="#dc2626", ls=":", lw=1.8, label=f"v4.7 (0.55V 过早热崩, {resets_out['1M']['predicted_SET_end_RMSE']['v47']:.2f} dec)")
    axes[0].plot(rv1_abs[c_out1], np.median(casc48_1[:, c_out1], axis=0) * 1e6, color="#1d4ed8", lw=2.15, label=f"v4.8 Wiedemann-Franz 标度 ({resets_out['1M']['predicted_SET_end_RMSE']['v48']:.2f} dec)")
    axes[0].set(
        yscale="log",
        xlabel="Applied Bare 1M RESET |V| (V)",
        ylabel="Outward RESET current (µA)",
        title=f"Item 1B Fix: Bare 1M Wiedemann–Franz Thermal Scaling\n(SET RMSE also improved {sets_out['1M']['scores']['outward']['v47']:.2f} → {sets_out['1M']['scores']['outward']['v48']:.2f} dec)",
    )
    axes[0].legend(fontsize=8.0, loc="lower left")
    axes[0].grid(alpha=0.22)

    v14, obs14, dm14, pr47_14, pr48_14, _ = set_plot_data["1.4"]
    ap14 = int(v14.argmax())
    c_ret14 = np.flatnonzero((np.arange(v14.size) > ap14) & dm14.any(axis=0))
    q10_14, med_14, q90_14 = np.nanquantile(np.where(dm14[:, c_ret14], obs14[:, c_ret14], np.nan), [0.1, 0.5, 0.9], axis=0) * 1e6
    axes[1].fill_between(v14[c_ret14], q10_14, q90_14, color=".85", alpha=0.65, label="Measured 1.4 V SET return p10–p90")
    axes[1].plot(v14[c_ret14], med_14, color=".12", lw=2.1, label=f"Measured return (+0.25V = {sets_out['1.4']['SET_return_0p25V_readback']['measured_median_uA']:.1f} µA)")
    axes[1].plot(v14[c_ret14], np.median(pr47_14[:, c_ret14], axis=0) * 1e6, color="#dc2626", ls=":", lw=1.8, label=f"v4.7 (+0.25V = {sets_out['1.4']['SET_return_0p25V_readback']['v47_prediction_median_uA']:.2f} µA, 未金属化)")
    axes[1].plot(v14[c_ret14], np.median(pr48_14[:, c_ret14], axis=0) * 1e6, color="#16a34a", lw=2.15, label=f"v4.8 热点烧结 (+0.25V = {sets_out['1.4']['SET_return_0p25V_readback']['v48_prediction_median_uA']:.2f} µA)")
    axes[1].set(
        yscale="log",
        xlabel="Applied SET return voltage (V)",
        ylabel="SET return current (µA)",
        title=f"Item 1A Fix: 1.4 V High-Current (>104 µA) Metallic Sintering\n(+0.25V Readback RMSE: {sets_out['1.4']['SET_return_0p25V_readback']['v47_RMSE_decade']:.2f} → {sets_out['1.4']['SET_return_0p25V_readback']['v48_RMSE_decade']:.2f} dec)",
    )
    axes[1].legend(fontsize=8.0, loc="lower right")
    axes[1].grid(alpha=0.22)
    fig.savefig(ITER12_DIR / "02_v48_metallic_sintering_and_wf_bare1m_fix.png", dpi=190)
    plt.close(fig)

    # Figure 3: Held-out SET comparison (Measured vs v4.7 vs v4.8 + MC band)
    fig, axes = plt.subplots(2, 2, figsize=(11.6, 7.6), layout="constrained")
    for ax, key in zip(axes.flat, ["1M", "0.9", "1.1", "1.4"]):
        v, obs, dm, pr47, pr48, _ = set_plot_data[key]
        mc_k = rst_plot_data[key][6]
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
                ax.fill_between(v[cols], mc_k["set_p15"][cols] * 1e6, mc_k["set_p85"][cols] * 1e6, facecolor="none", edgecolor="#475569", hatch="///", alpha=0.32, label="v4.8 MC p15–p85")
            ax.plot(v[cols], med, color=".12", ls=ls, lw=1.7, label="Measured out" if outward else "Measured return")
            ax.plot(v[cols], np.nanmedian(np.where(filt, pr47[:, cols], np.nan), axis=0) * 1e6, color="#7f8c8d", ls=ls, lw=1.45, alpha=0.85, label="v4.7" if outward else None)
            ax.plot(v[cols], np.nanmedian(np.where(filt, pr48[:, cols], np.nan), axis=0) * 1e6, color="#b8253a", ls=ls, lw=1.95, label="v4.8 (12p)" if outward else None)
        if key == "1M":
            t_s = f"Bare 1M SET (held-out)\nRMSE: v4.7 {sets_out['1M']['scores']['outward']['v47']:.2f} → v4.8 {sets_out['1M']['scores']['outward']['v48']:.2f} dec"
        else:
            r47 = sets_out[key]["scores"]["all_unclamped"]["v47"]
            r48 = sets_out[key]["scores"]["all_unclamped"]["v48"]
            i25_m = sets_out[key]["SET_return_0p25V_readback"]["measured_median_uA"]
            i25_p = sets_out[key]["SET_return_0p25V_readback"]["v48_prediction_median_uA"]
            t_s = f"1T1M · {key} V SET | RMSE: v4.7 {r47:.2f} → v4.8 {r48:.2f} dec\nI(+0.25V): meas {i25_m:.2f}, v4.8 {i25_p:.2f} µA"
        ax.set(title=t_s, yscale="log", xlabel="Applied SET voltage (V)", ylabel="Current magnitude (µA)")
        ax.grid(alpha=0.2)
    axes[0, 1].legend(fontsize=7.2, loc="lower right")
    fig.suptitle("Iteration 2026-12-01-01 (v4.8) | Held-Out Full-Loop SET + C2C Envelope", weight="bold")
    fig.savefig(ITER12_DIR / "03_v48_heldout_full_set.png", dpi=180)
    plt.close(fig)

    # Figure 4: Held-out Closed-Cycle RESET comparison (Measured vs v4.7 vs v4.8 + MC p15-p85 band)
    fig, axes = plt.subplots(2, 2, figsize=(11.6, 7.6), layout="constrained")
    for ax, key in zip(axes.flat, ["1M", "0.9", "1.1", "1.4"]):
        rv, robs, rmsk, anc48, casc47, casc48, mc_k = rst_plot_data[key]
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
                ax.fill_between(rv_abs[cols], mc_k["rst_p15"][cols] * 1e6, mc_k["rst_p85"][cols] * 1e6, facecolor="none", edgecolor="#1e3a8a", hatch="///", alpha=0.28)
            ax.plot(rv_abs[cols], med, color=".12", ls=ls, lw=1.7)
            ax.plot(rv_abs[cols], np.nanmedian(np.where(filt, casc47[:, cols], np.nan), axis=0) * 1e6, color="#7f8c8d", ls=ls, lw=1.45, alpha=0.85)
            ax.plot(rv_abs[cols], np.nanmedian(np.where(filt, anc48[:, cols], np.nan), axis=0) * 1e6, color="#9f3546", ls=ls, lw=1.55)
            ax.plot(rv_abs[cols], np.nanmedian(np.where(filt, casc48[:, cols], np.nan), axis=0) * 1e6, color="#1d4ed8", ls=ls, lw=1.95)
        rm_v = resets_out[key]["measured_SET_return_RMSE"]["v48"]
        rp_v47 = resets_out[key]["predicted_SET_end_RMSE"]["v47"]
        rp_v48 = resets_out[key]["predicted_SET_end_RMSE"]["v48"]
        lbl = "Bare 1M" if key == "1M" else f"1T1M · {key} V"
        ax.set(
            title=f"{lbl} RESET (v4.8 + MC C2C Band)\nAuto SET→RESET: v4.7 {rp_v47:.2f} → v4.8 {rp_v48:.2f} dec (Meas-start {rm_v:.2f})",
            yscale="log",
            xlabel="Applied RESET voltage magnitude (V)",
            ylabel="Current magnitude (µA)",
        )
        ax.grid(alpha=0.2)
    handles = [
        Patch(facecolor=".85", alpha=0.65, label="Measured p10–p90"),
        Patch(facecolor="none", edgecolor="#1e3a8a", hatch="///", alpha=0.45, label="v4.8 MC C2C p15–p85"),
        Line2D([], [], color=".12", lw=1.7, label="Measured median"),
        Line2D([], [], color="#7f8c8d", lw=1.45, label="v4.7 Autonomous SET → RESET"),
        Line2D([], [], color="#9f3546", lw=1.55, label="v4.8 Measured SET return → RESET"),
        Line2D([], [], color="#1d4ed8", lw=1.95, label="v4.8 Autonomous SET → RESET"),
    ]
    axes[0, 0].legend(handles=handles, fontsize=7.0, loc="lower left")
    fig.suptitle("Iteration 2026-12-01-01 (v4.8) | Held-Out Closed-Cycle RESET + C2C Envelope", weight="bold")
    fig.savefig(ITER12_DIR / "04_v48_heldout_closed_cycle_reset.png", dpi=180)
    plt.close(fig)

    v48_cs = [r["SET_all_rmse"]["v48_zero_shot"] for r in cross_records.values()]
    v48_cr = [r["RESET_all_rmse"]["v48_zero_shot"] for r in cross_records.values()]
    v48_cr_out = [r["RESET_all_rmse"]["v48_zero_shot_outward"] for r in cross_records.values()]
    v48_cl = [r["full_loop_rmse"]["v48_zero_shot"] for r in cross_records.values()]
    v48_cl_1t = [r["full_loop_rmse"]["v48_1t_calibrated_task"] for r in cross_records.values()]

    merged_summary = {
        "seven_gate_1T1M_SET_all_unclamped_decade": {
            "points": merged_set_pts,
            "v45_12p": v45_res["merged_headline_metrics"]["seven_gate_1T1M_SET_all_unclamped_decade"]["v45_12p"],
            "v46_12p": v46_res["merged_headline_metrics"]["seven_gate_1T1M_SET_all_unclamped_decade"]["v46_12p"],
            "v47_12p": v47_res["merged_headline_metrics"]["seven_gate_1T1M_SET_all_unclamped_decade"]["v47_12p"],
            "v48_12p": float(np.sqrt(merged_set_sq / merged_set_pts)),
        },
        "seven_gate_1T1M_RESET_from_measured_SET_return_decade": {
            "points": merged_rst_pts,
            "v45_12p": v45_res["merged_headline_metrics"]["seven_gate_1T1M_RESET_from_measured_SET_return_decade"]["v45_12p"],
            "v46_12p": v46_res["merged_headline_metrics"]["seven_gate_1T1M_RESET_from_measured_SET_return_decade"]["v46_12p"],
            "v47_12p": v47_res["merged_headline_metrics"]["seven_gate_1T1M_RESET_from_measured_SET_return_decade"]["v47_12p"],
            "v48_12p": float(np.sqrt(merged_rst_meas_sq / merged_rst_pts)),
        },
        "seven_gate_1T1M_RESET_from_predicted_SET_end_decade": {
            "points": merged_rst_pts,
            "v45_12p": v45_res["merged_headline_metrics"]["seven_gate_1T1M_RESET_from_predicted_SET_end_decade"]["v45_12p"],
            "v46_12p": v46_res["merged_headline_metrics"]["seven_gate_1T1M_RESET_from_predicted_SET_end_decade"]["v46_12p"],
            "v47_12p": v47_res["merged_headline_metrics"]["seven_gate_1T1M_RESET_from_predicted_SET_end_decade"]["v47_12p"],
            "v48_12p": float(np.sqrt(merged_rst_pred_sq / merged_rst_pts)),
        },
        "bare_1M_heldout_summary": {
            "SET_RMSE_v47": v47_res["SET"]["1M"]["scores"]["outward"]["v47"],
            "SET_RMSE_v48": sets_out["1M"]["scores"]["outward"]["v48"],
            "RESET_auto_RMSE_v47": v47_res["RESET"]["1M"]["predicted_SET_end_RMSE"]["v47"],
            "RESET_auto_RMSE_v48": resets_out["1M"]["predicted_SET_end_RMSE"]["v48"],
        },
        "high_gate_1p4V_metallic_sintering_summary": {
            "measured_0p25V_return_uA": sets_out["1.4"]["SET_return_0p25V_readback"]["measured_median_uA"],
            "v47_0p25V_return_uA": sets_out["1.4"]["SET_return_0p25V_readback"]["v47_prediction_median_uA"],
            "v48_0p25V_return_uA": sets_out["1.4"]["SET_return_0p25V_readback"]["v48_prediction_median_uA"],
            "v47_0p25V_RMSE_decade": sets_out["1.4"]["SET_return_0p25V_readback"]["v47_RMSE_decade"],
            "v48_0p25V_RMSE_decade": sets_out["1.4"]["SET_return_0p25V_readback"]["v48_RMSE_decade"],
            "v47_RESET_auto_RMSE_decade": v47_res["RESET"]["1.4"]["predicted_SET_end_RMSE"]["v47"],
            "v48_RESET_auto_RMSE_decade": resets_out["1.4"]["predicted_SET_end_RMSE"]["v48"],
        },
        "cross_cell_15_groups_SET_median_decade": {
            "v47_zero_shot_median": v47_res["merged_headline_metrics"]["cross_cell_15_groups_SET_median_decade"]["v47_zero_shot_median"],
            "v48_zero_shot_median": float(np.median(v48_cs)),
        },
        "cross_cell_15_groups_RESET_median_decade": {
            "oracle_single_curve_entropy_floor_median": v47_res["merged_headline_metrics"]["cross_cell_15_groups_RESET_median_decade"]["oracle_single_curve_entropy_floor_median"],
            "v47_zero_shot_median": v47_res["merged_headline_metrics"]["cross_cell_15_groups_RESET_median_decade"]["v47_zero_shot_median"],
            "v48_zero_shot_median": float(np.median(v48_cr)),
            "v47_zero_shot_outward_median": v47_res["merged_headline_metrics"]["cross_cell_15_groups_RESET_median_decade"]["v47_zero_shot_outward_median"],
            "v48_zero_shot_outward_median": float(np.median(v48_cr_out)),
        },
        "cross_cell_15_groups_FULL_LOOP_median_decade": {
            "v47_zero_shot_median": v47_res["merged_headline_metrics"]["cross_cell_15_groups_FULL_LOOP_median_decade"]["v47_zero_shot_median"],
            "v48_zero_shot_median": float(np.median(v48_cl)),
            "v48_1t_calibrated_task_median": float(np.median(v48_cl_1t)),
        },
        "cross_cell_15_groups_monte_carlo_envelope_summary": {
            "target_p15_p85_coverage_pct": 70.0,
            "median_RESET_empirical_coverage_pct": float(np.median(mc_cov_rst_list) * 100.0),
            "median_full_loop_empirical_coverage_pct": float(np.median(mc_cov_loop_list) * 100.0),
            "median_RESET_bandwidth_abs_error_decade": float(np.median(mc_bw_err_list)),
        },
    }

    full_json = {
        "protocol": (
            "12-parameter deterministic core UnifiedCompactV48 (metallic hot-spot sintering above 104 uA + "
            "3D Holm -> 1D Wiedemann-Franz thermal crossover) paired with task-separated seeded Monte Carlo "
            "C2C/D2D wrapper StochasticVariabilityV48 (calibrated strictly on IV41 training splits)."
        ),
        "parameter_count": 12,
        "parameters": mdl.to_dict(),
        "variability_config_task_separated": var_wrapper.config.to_dict(),
        "NMOS_fit": asdict(nmos),
        "merged_headline_metrics": merged_summary,
        "zero_bias_continuity_audit": zero_bias_audit,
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
    print("[6/6] Summary:", flush=True)
    print(json.dumps(merged_summary, indent=2, ensure_ascii=False), flush=True)
    print(f"All complete in {time.time() - t0:.1f}s! Saved to {ITER12_DIR}", flush=True)


if __name__ == "__main__":
    import sys

    run_all(replay_frozen="--replay-frozen" in sys.argv)
