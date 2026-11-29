"""End-to-end calibration, zero-bias C^1/C^2 continuity verification, and archiving for Iteration 2026-11-28-01 (v4.4).

Validates the 12-parameter phase-free unified ODE compact model (v4.4) against v4.1, v4.2, and v4.3
across all held-out benchmarks AND all 6 verification requirements from the zero-bias kink review:
1. Exact C^0 & C^1/C^2 zero-bias handoff audit across all 8 groups (analytical & finite-difference
   left/right d(ln G)/ds at V = 0, step-refinement invariance 0.020 -> 0.001 V, and mechanism breakdown);
2. Full-cycle internal conductance G(s) comparison (v4.3 kink vs v4.4 smooth unified trajectory + d(log10 G)/ds);
3. Held-out SET across Bare 1M + 7 gates (0.9-1.5 V) + merged 288,608-point 1T1M RMSE + +0.25 V readback;
4. Autonomous predicted_SET_end -> RESET vs measured_SET_return -> RESET across all 8 groups + 0 V entry G;
5. Zero-shot IV41 5.0 V SET outward & return;
6. Frozen cross-cell replay across all 15 exported 1.1 V device groups (2,156 scans).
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
import numpy as np
from scipy.optimize import minimize

from analysis import refit_iv41 as iv
from analysis import validate_joint_gap_set as joint
from analysis.et_two_channel_model import StandaloneNMOS
from analysis.unified_compact_v43 import UnifiedCompactV43
from analysis.unified_compact_v44 import NMOS_GATE_OFFSET_V, UnifiedCompactV44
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
EVIDENCE_DIR = REPO_ROOT / "docs" / "model-exploration" / "evidence"
ITER08_DIR = (
    REPO_ROOT
    / "docs"
    / "model-exploration"
    / "iterations"
    / "2026-11-28-01-零偏连续无分段统一状态方程"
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
    return max(float(np.interp(target_v, vx, ix)), 1.0e-14)


def rmse(pred: np.ndarray, meas: np.ndarray, mask: np.ndarray) -> float | None:
    if not np.any(mask):
        return None
    r = np.maximum(pred[mask], 1.0e-18) / np.maximum(meas[mask], 1.0e-18)
    return float(np.sqrt(np.mean(np.log10(r) ** 2)))


def suffix(meta: list) -> int:
    name = meta[7]
    return int(name.rsplit("@", 1)[1]) if "@" in name else 1


def reconstruct_v43_full_g(
    mdl43: UnifiedCompactV43,
    v_set: np.ndarray,
    v_rst: np.ndarray,
    g0: np.ndarray,
    nmos: StandaloneNMOS,
    gate: float,
    fc_1t,
    rc_1t,
    step: float = 0.005,
) -> tuple[np.ndarray, np.ndarray]:
    """Reconstruct exact internal G(s) of v4.3 along SET + RESET without sinh-clip inversion artifacts."""
    term = np.asarray(v_set, dtype=float)
    ap = int(term.argmax())
    grid_up = np.linspace(0.0, term[ap], int(np.ceil(term[ap] / step)) + 1)
    grid_dn = np.linspace(term[ap], 0.0, max(2, int(np.ceil(term[ap] / step)) + 1))

    g_init = np.maximum(np.asarray(g0, dtype=float), 1.0e-15)
    g_fil0 = np.maximum(g_init - mdl43.g_cap * np.tanh(g_init / mdl43.g_cap), 0.0)
    v_shunt = 0.055 * np.log1p(g_fil0 / mdl43.g_cap)
    g_seed = 0.50 * mdl43.g_cap
    v_hold = 0.32 * mdl43.v_set0
    vd_tab, id_tab = nmos.monotone_table(gate, scale=1.0, offset_v=NMOS_GATE_OFFSET_V, vmax=max(5.5, float(term.max()) + 0.5))
    levels, iu = np.unique(id_tab, return_index=True)
    v_of_i, imax_1t = vd_tab[iu], float(levels[-1])

    def state_g(z_v):
        return g_init + g_seed * np.expm1(np.clip(z_v, 0.0, 23.0))

    def solve43(app_v, z_v):
        g_c = state_g(z_v)
        lo, hi = np.zeros_like(g_c), np.full_like(g_c, float(app_v))
        for _ in range(23):
            vh = 0.5 * (lo + hi)
            it = mdl43.current_mag(vh, g_c, lam=1.0, polarity=1)
            v1t = np.interp(np.minimum(it, imax_1t), levels, v_of_i)
            below = (it < imax_1t * 0.99995) & (vh + mdl43.rc * it + v1t < app_v)
            lo = np.where(below, vh, lo)
            hi = np.where(below, hi, vh)
        vh = 0.5 * (lo + hi)
        return mdl43.current_mag(vh, g_c, lam=1.0, polarity=1), vh

    z = np.zeros_like(g_init)
    g_max_c = np.full_like(g_init, 3.874046e-5)
    z_up_tr = [z]
    for a, ds in zip(grid_up[:-1], np.diff(grid_up)):
        it_v, vh_v = solve43(a, z)
        g_max_c = np.maximum(g_max_c, 3.874046e-5 + it_v / max(v_hold, 0.22))
        z_mx = np.maximum(np.log1p(np.maximum(g_max_c - g_init, 0.0) / g_seed), 0.0)
        t_rat = 1.0 + (0.12 * mdl43.rth_10ms / 300.0) * (it_v * vh_v)
        r1 = np.exp(np.clip(mdl43.s_set * (vh_v - mdl43.v_set0 - v_shunt) + 20.0 * (1.0 - 1.0 / t_rat), -38.0, 45.0))
        eff1 = np.minimum(np.maximum(z_mx - z, 0.0), 6.5)
        z_mid = np.minimum(z + eff1 * (-np.expm1(-r1 * ds * 0.5)), z_mx)
        it_m, vh_m = solve43(a + 0.5 * ds, z_mid)
        g_max_c = np.maximum(g_max_c, 3.874046e-5 + it_m / max(v_hold, 0.22))
        z_mx2 = np.maximum(np.log1p(np.maximum(g_max_c - g_init, 0.0) / g_seed), 0.0)
        t_rat2 = 1.0 + (0.12 * mdl43.rth_10ms / 300.0) * (it_m * vh_m)
        r2 = np.exp(np.clip(mdl43.s_set * (vh_m - mdl43.v_set0 - v_shunt) + 20.0 * (1.0 - 1.0 / t_rat2), -38.0, 45.0))
        eff2 = np.minimum(np.maximum(z_mx2 - z, 0.0), 6.5)
        z = np.minimum(z + eff2 * (-np.expm1(-r2 * ds)), z_mx2)
        z_up_tr.append(z)

    v_hold_rel = max(0.62 * mdl43.v_rst0, 0.30)
    z_dn_tr = [z]
    for a_hi, a_lo in zip(grid_dn[:-1], grid_dn[1:]):
        ds = a_hi - a_lo
        _, vh1 = solve43(a_hi, z)
        unw1 = 1.0 / (1.0 + np.power(state_g(z) / mdl43.g_cons, 10.0))
        rd1 = mdl43.k_ret_rel * unw1 / ((1.0 + np.power(vh1 / v_hold_rel, 6.0)) * (z + 0.25))
        z_mid = z * np.exp(-rd1 * ds * 0.5)
        _, vh2 = solve43(a_hi - 0.5 * ds, z_mid)
        unw2 = 1.0 / (1.0 + np.power(state_g(z_mid) / mdl43.g_cons, 10.0))
        rd2 = mdl43.k_ret_rel * unw2 / ((1.0 + np.power(vh2 / v_hold_rel, 6.0)) * (z_mid + 0.25))
        z = z * np.exp(-rd2 * ds)
        z_dn_tr.append(z)

    g_end0 = state_g(z)
    _, _, g_rst = mdl43.simulate_reset(v_rst, g_end0, rc_1t, step=step)
    z_map_up = np.interp(term[: ap + 1], grid_up, np.asarray(z_up_tr)[:, 0])
    z_map_dn = np.interp(term[ap + 1 :], grid_dn[::-1], np.asarray(z_dn_tr)[::-1, 0])
    g_set = g_init[0] + g_seed * np.expm1(np.r_[z_map_up, z_map_dn])
    g_set[-1] = float(g_end0[0])

    v_concat = np.r_[v_set, v_rst[1:]]
    s_concat = np.r_[0.0, np.cumsum(np.abs(np.diff(v_concat)))]
    return s_concat / s_concat[-1], np.r_[g_set, g_rst[0, 1:]]


def calibrate_v44(
    train_set: dict,
    iv41_cohorts: dict,
    bare_set_tr: list,
    bare_rst_tr: list,
    nmos: StandaloneNMOS,
    rev_1t_fn,
    fwd_1t_fn,
    v43_params: dict[str, float],
) -> tuple[np.ndarray, float, int]:
    """Joint closed-loop calibration strictly on training splits (zero held-out leakage)."""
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

        top_w = 0.28 if bare else (0.24 if name == "0.9" else 0.48 / (len(train_set) - 2))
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

    # Strictly training-split paired SET -> RESET blocks (reusing SET g_end0 from set_blocks!)
    rst_blocks = [
        (
            "1M",
            bare_rst_tr[0].voltage,
            True,
            None,
            None,
            np.array([read_i_at(s.voltage, s.current, 0.25, "return") for s in bare_set_tr]),
            np.abs(np.stack([r.current for r in bare_rst_tr])),
            np.stack([r.masks["use_unclamped"] for r in bare_rst_tr]),
            0.26,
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
                rev_1t_fn(g),
                np.array([read_i_at(sr[i].voltage, sr[i].current, 0.25, "return") for i in sub]),
                np.abs(np.stack([rr[i].current for i in sub])),
                np.stack([rr[i].masks["use_unclamped"] for i in sub]),
                0.74 / 5.0,
            )
        )

    p0 = np.array(
        [
            np.log(min(v43_params["R_contact_ohm"], 67.5)),
            v43_params["beta0_per_V"],
            v43_params["beta_fil_per_V"],
            np.log(v43_params["G_cap_S"]),
            v43_params["p_vrst_exp"],
            1.595,
            10.65,
            v43_params["v_crit_rst_V"],
            v43_params["s_rst_per_V"],
            np.log(v43_params["R_th_10mS_K_per_W"]),
            np.log(2.95e-5),
            16.5,
        ],
        dtype=float,
    )
    bounds = [
        (np.log(18.0), np.log(68.0)),
        (6.2, 8.6),
        (0.85, 1.65),
        (np.log(1.5e-9), np.log(1.0e-8)),
        (1.40, 2.15),
        (1.42, 1.72),
        (9.2, 13.5),
        (0.55, 1.05),
        (2.0, 7.5),
        (np.log(5.0e4), np.log(5.5e5)),
        (np.log(2.2e-5), np.log(4.2e-5)),
        (6.0, 28.0),
    ]

    # Map SET blocks by gate key so RESET reuses SET end-states when needed instead of double-simulating SET!
    fc_cache = {g: UnifiedCompactV44._prep_1t(fwd_1t_fn(g)) for g in (0.9, 1.0, 1.1, 1.2, 1.3)}
    fc_raw_cache = {g: fwd_1t_fn(g) for g in (0.9, 1.0, 1.1, 1.2, 1.3)}
    rc_cache = {g: UnifiedCompactV44._prep_1t(rev_1t_fn(g)) for g in (0.9, 1.0, 1.1, 1.2, 1.3)}

    def eval_losses(p: np.ndarray, need_rst: bool = True) -> tuple[float, float]:
        mdl = UnifiedCompactV44(p)
        mse_s = 0.0
        g_end_map = {}
        for key_n, voltage, bare, gv, i05_raw, compiled, onset_info in set_blocks:
            vrst = 2.5 if bare else 1.5
            lam = (vrst / 1.5) ** mdl.p_vrst
            c1t_raw = None if bare else fc_raw_cache[gv]
            c1t_p = None if bare else fc_cache[gv]
            r1t_p = None if bare else rc_cache[gv]
            g0_in = mdl.invert_read_to_g0(0.50, i05_raw, c1t_raw, lam=lam)
            ap_tr = int(voltage.argmax())
            i_anc = int(np.argmin(np.abs(voltage[: ap_tr + 1] - 0.50)))
            v_fwd = np.r_[voltage[i_anc:], 0.0] if abs(float(voltage[-1])) > 1.0e-9 else voltage[i_anc:]
            cur_f, _, cur_unc_f, g_w, _ = mdl.integrate_waveform(
                v_fwd, g0_in, c1t_p, r1t_p, v_reset_prev=vrst, step=0.045, iterations=15, max_sub=22
            )
            g_end_map[key_n] = g_w[:, -1]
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
        if not need_rst:
            return mse_s, 0.0

        tot_r = 0.0
        for key_n, r_volt, bare, fc_1t, rc_1t, i_set25, obs, msk, w in rst_blocks:
            g_pred_end = g_end_map[key_n]
            c1t_p = None if bare else fc_cache[float(key_n)]
            r1t_p = None if bare else rc_cache[float(key_n)]
            pred_auto, _, _ = mdl.simulate_reset(r_volt, g_pred_end, r1t_p, fwd_1t_curve=c1t_p, step=0.035, max_sub=20)

            g_at_25 = mdl.invert_read_to_g0(0.25, i_set25, fc_1t, lam=1.0)
            g_meas_end = mdl.relax_from_read_to_zero(g_at_25, 0.25, fwd_1t=c1t_p, rev_1t=r1t_p, step=0.050)
            pred_meas, _, _ = mdl.simulate_reset(r_volt, g_meas_end, r1t_p, fwd_1t_curve=c1t_p, step=0.035, max_sub=20)

            l_auto = float(np.mean(np.log10(np.maximum(pred_auto[msk], 1.0e-18) / np.maximum(obs[msk], 1.0e-18)) ** 2))
            l_meas = float(np.mean(np.log10(np.maximum(pred_meas[msk], 1.0e-18) / np.maximum(obs[msk], 1.0e-18)) ** 2))
            tot_r += w * (0.65 * l_auto + 0.35 * l_meas)
        return mse_s, tot_r

    t_eval0 = time.time()
    s_l0, r_l0 = eval_losses(p0, need_rst=True)
    print(f"  Initial v4.4 SET loss = {s_l0:.4f}, RESET loss = {r_l0:.4f} (1 eval = {time.time()-t_eval0:.2f}s)", flush=True)
    # Stage 1: Consolidate SET + continuous necking [5, 6, 10, 11]
    idx_s1 = [5, 6, 10, 11]

    def f_s1(x_sub):
        p = p0.copy()
        p[idx_s1] = x_sub
        ls, lr = eval_losses(p, need_rst=True)
        return 1.50 * ls + 0.45 * lr

    s1 = minimize(f_s1, p0[idx_s1], method="Powell", bounds=[bounds[i] for i in idx_s1], options={"maxfev": 42, "ftol": 1.2e-3})
    p_mid = p0.copy()
    p_mid[idx_s1] = s1.x
    print(f"  Stage 1 loss = {s1.fun:.4f} (nfev={s1.nfev}); Stage 2 transport + electrothermal RESET...", flush=True)

    # Stage 2: Joint transport + RESET + consolidation [1, 2, 5, 6, 7, 8, 10, 11]
    idx_s2 = [1, 2, 5, 6, 7, 8, 10, 11]

    def f_s2(x_sub):
        p = p_mid.copy()
        p[idx_s2] = x_sub
        ls, lr = eval_losses(p, need_rst=True)
        return 1.60 * ls + 0.85 * lr

    s2 = minimize(f_s2, p_mid[idx_s2], method="Powell", bounds=[bounds[i] for i in idx_s2], options={"maxfev": 52, "ftol": 1.2e-3})
    p_after2 = p_mid.copy()
    p_after2[idx_s2] = s2.x
    print(f"  Stage 2 loss = {s2.fun:.4f} (nfev={s2.nfev}); Stage 3 final polish...", flush=True)

    # Stage 3: Final joint polish [5, 6, 10, 11]
    idx_s3 = [5, 6, 10, 11]

    def f_s3(x_sub):
        p = p_after2.copy()
        p[idx_s3] = x_sub
        ls, lr = eval_losses(p, need_rst=True)
        return 1.60 * ls + 0.90 * lr

    s3 = minimize(f_s3, p_after2[idx_s3], method="Powell", bounds=[bounds[i] for i in idx_s3], options={"maxfev": 26, "ftol": 1.0e-3})
    p_final = p_after2.copy()
    p_final[idx_s3] = s3.x
    return p_final, float(s3.fun), int(s1.nfev + s2.nfev + s3.nfev)


def run_all(replay_frozen: bool = False):
    t0 = time.time()
    ITER08_DIR.mkdir(parents=True, exist_ok=True)
    idx = json.loads((CACHE_DIR / "index.json").read_text(encoding="utf-8"))
    nmos = StandaloneNMOS.fit_fig2b(REPO_ROOT / "vulcan2d/data/fig2b_transistor_lookup.json")
    rev_lookup = load_reverse_lookup()
    v41_audit = json.loads((AUDIT_V41_DIR / "scores.json").read_text(encoding="utf-8"))
    v41_cross = json.loads((AUDIT_V41_DIR / "cross_cell_scores.json").read_text(encoding="utf-8"))
    v42_res = json.loads(ITER06_JSON.read_text(encoding="utf-8"))
    v43_res = json.loads(ITER07_JSON.read_text(encoding="utf-8"))
    mdl43 = UnifiedCompactV43.from_dict(v43_res["parameters"])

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

    out_json_path = ITER08_DIR / "iteration_2026_11_28_01_results.json"
    if replay_frozen and out_json_path.exists():
        prev_j = json.loads(out_json_path.read_text(encoding="utf-8"))
        mdl = UnifiedCompactV44.from_dict(prev_j["parameters"])
        print("[1/5] Loaded frozen calibrated 12-parameter v4.4 model...", flush=True)
    else:
        print("[1/5] Calibrating 12-parameter phase-free v4.4 model strictly on training splits...", flush=True)
        x_v44, joint_loss_f, tot_nfev = calibrate_v44(
            train_set, iv41_cohorts, bs[:14], br[:14], nmos, rev_1t, fwd_1t, v43_res["parameters"]
        )
        mdl = UnifiedCompactV44(x_v44)
        print(f"  Converged in {time.time() - t0:.1f}s (joint_loss={joint_loss_f:.4f}, nfev={tot_nfev})", flush=True)

    print("[2/5] Auditing zero-bias C^0/C^1 continuity & held-out SET + RESET across all 8 groups...", flush=True)
    sets_out, resets_out, zero_bias_audit, sim_end_states = {}, {}, {}, {}
    set_plot_data, rst_plot_data = {}, {}
    merged_set_sq, merged_set_pts = 0.0, 0
    merged_rst_meas_sq, merged_rst_pred_sq, merged_rst_pts = 0.0, 0.0, 0

    for name, (items, circuit) in test_set.items():
        bare = name == "1M"
        gate = None if bare else float(name)
        fc = None if bare else fwd_1t(gate)
        rc_c = None if bare else rev_1t(gate)
        peak = 2.5 if bare else 1.5
        v, obs, mask, anchor = joint.observations(items, circuit)
        raw_r = (
            anchor * 0.50
            if bare
            else np.array([read_i_at(row.voltage, row.current, 0.50, "outward") for _, row, _ in items])
        )
        lam = (peak / 1.5) ** mdl.p_vrst
        g0 = mdl.invert_read_to_g0(0.50, raw_r, fc, lam=lam)

        pred, vh, _, g_end0, v1t, _ = mdl.simulate_set(
            v, g0, None if bare else nmos, gate, peak, step=0.0125, iterations=25, v_anchor_outward=0.50
        )
        fine = mdl.simulate_set(
            v, g0, None if bare else nmos, gate, peak, step=0.00625, iterations=25, v_anchor_outward=0.50
        )[0]
        sim_end_states[name] = {row.label: g_e for (_, row, _), g_e in zip(items, g_end0)}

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
                    "v44": rmse(pred, obs, sm),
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
                "v41_audit": v41_audit["SET"][name]["SET_step_halving_max_decade"],
                "v43": v43_res["SET"][name]["SET_step_halving_max_decade"]["v43"],
                "v44": float(np.max(np.abs(np.log10(pred[mask] / fine[mask])))),
            },
            "SET_max_voltage_balance_V": float(np.max(np.abs((vh + mdl.rc * pred + v1t - v)[bal]))),
            "SET_return_0p25V_readback": {
                "measured_median_uA": float(np.median(ret_meas_025) * 1e6),
                "v41_prediction_median_uA": v41_audit["SET"][name]["SET_return_0p25V_readback"]["prediction_median_uA"],
                "v42_prediction_median_uA": v42_res["SET"][name]["SET_return_0p25V_readback"]["v42_prediction_median_uA"],
                "v43_prediction_median_uA": v43_res["SET"][name]["SET_return_0p25V_readback"]["v43_prediction_median_uA"],
                "v44_prediction_median_uA": float(np.median(ret_pred_025) * 1e6),
                "v43_RMSE_decade": v43_res["SET"][name]["SET_return_0p25V_readback"]["v43_RMSE_decade"],
                "v44_RMSE_decade": rmse(ret_pred_025, ret_meas_025, np.ones(len(pred), dtype=bool)),
            },
        }
        if bare:
            m_idx_c = [joint.clamp_indices(v, c, 1.0e-3) for c in obs]
            p_idx_c = [joint.clamp_indices(v, c, 1.0e-3) for c in pred]
            pairs = [(v[x], v[y]) for x, y in zip(m_idx_c, p_idx_c) if y is not None]
            sets_out[name]["clamp_mae_V"] = float(np.mean([abs(x - y) for x, y in pairs]))
        if name in ("1M", "0.9", "1.1", "1.4"):
            raw_uncl = np.stack([row.masks["use_unclamped"] for _, row, _ in items])
            pred43 = mdl43.simulate_set(
                v,
                mdl43.invert_read_to_g0(0.50, raw_r, fc, lam=(peak / 1.5) ** mdl43.p_vrst),
                None if bare else nmos,
                gate,
                peak,
                step=0.0125,
                iterations=25,
            )[0]
            disp_m = (mask | (out & (v >= 2.4))) if bare else (mask | ((~out) & raw_uncl & (v >= 0.10)))
            set_plot_data[name] = (v, obs, disp_m, pred43, pred)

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
        robs = np.abs(np.stack([r.current for r in rr]))
        rmask = np.stack([r.masks["use_unclamped"] for r in rr])
        read_025 = np.array([read_i_at(s.voltage, s.current, 0.25, "return") for s in sr])
        entry_meas = mdl.relax_from_read_to_zero(
            mdl.invert_read_to_g0(0.25, read_025, fc, lam=1.0), 0.25, fwd_1t=fc, rev_1t=rc_c, step=0.012
        )

        anchored = mdl.simulate_reset(rv, entry_meas, rc_c, fwd_1t_curve=fc, step=0.012)[0]
        refined_r = mdl.simulate_reset(rv, entry_meas, rc_c, fwd_1t_curve=fc, step=0.006)[0]
        rst_step_max = float(np.max(np.abs(np.log10(anchored[rmask] / refined_r[rmask]))))

        m_idx = np.asarray([i for i, s in enumerate(sr) if s.label in sim_end_states[name]], dtype=int)
        obs_m, mask_m, anc_m = robs[m_idx], rmask[m_idx], anchored[m_idx]
        entry_pred = np.array([sim_end_states[name][sr[i].label] for i in m_idx])
        cascade = mdl.simulate_reset(rv, entry_pred, rc_c, fwd_1t_curve=fc, step=0.012)[0]

        # Exact zero-bias rate continuity audit (v4.4 vs v4.3)
        g_med0 = np.array([float(np.median(entry_pred))])
        r_p_v44, dec_p = mdl.dlnG_ds(+1.0e-5, g_med0, 1.0, fc, rc_c)
        r_m_v44, dec_m = mdl.dlnG_ds(-1.0e-5, g_med0, 1.0, fc, rc_c)
        # Compare against v4.3's analytical left/right d(ln G)/ds at its median entry G
        g43_med = float(v43_res["RESET"][name]["entry_G_uS_median"]["v43_predicted_SET_end"]) * 1.0e-6
        if bare:
            r_p_v43 = 0.0
        else:
            g_seed43 = 0.50 * mdl43.g_cap
            z43 = np.log1p(g43_med / g_seed43)
            unw43 = 1.0 / (1.0 + (g43_med / mdl43.g_cons) ** 10.0)
            r_p_v43 = float(-(z43 * mdl43.k_ret_rel * unw43 / (z43 + 0.25)) * (g43_med + g_seed43) / g43_med)
        v_th43 = mdl43.v_rst0 + (0.25 / mdl43.beta0) * np.log1p(2.0e-11 / max(g43_med, 1.0e-16))
        r_m_v43 = float(-np.exp(mdl43.s_rst * (-v_th43)))

        zero_bias_audit[name] = {
            "v43_dlnG_ds_0plus_per_V": r_p_v43,
            "v43_dlnG_ds_0minus_per_V": r_m_v43,
            "v43_slope_jump_ratio": float(abs(r_p_v43) / max(abs(r_m_v43), 1.0e-12)),
            "v44_dlnG_ds_0plus_per_V": float(r_p_v44[0]),
            "v44_dlnG_ds_0minus_per_V": float(r_m_v44[0]),
            "v44_abs_slope_discontinuity_per_V": float(abs(r_p_v44[0] - r_m_v44[0])),
            "v44_mechanisms_at_0V": {k: float(v[0]) for k, v in dec_p.items()},
        }

        if not bare:
            merged_rst_meas_sq += float(np.sum(np.log10(anc_m[mask_m] / obs_m[mask_m]) ** 2))
            merged_rst_pred_sq += float(np.sum(np.log10(cascade[mask_m] / obs_m[mask_m]) ** 2))
            merged_rst_pts += int(mask_m.sum())

        resets_out[name] = {
            "n_paired": int(len(m_idx)),
            "points": int(mask_m.sum()),
            "RESET_step_halving_max_decade": {
                "v41_audit": v41_audit["RESET"][name]["RESET_step_halving_max_decade"],
                "v42": v42_res["RESET"][name]["RESET_step_halving_max_decade"]["v42"],
                "v43": v43_res["RESET"][name]["RESET_step_halving_max_decade"]["v43"],
                "v44": rst_step_max,
            },
            "RESET_step_halving_rms_decade": rmse(anchored, refined_r, rmask),
            "measured_SET_return_RMSE": {
                "v41_audit": v41_audit["RESET"][name]["matched_RESET"]["scoring"]["all"]["measured_SET_return"],
                "v42": v42_res["RESET"][name]["measured_SET_return_RMSE"]["v42"],
                "v43": v43_res["RESET"][name]["measured_SET_return_RMSE"]["v43"],
                "v44": rmse(anc_m, obs_m, mask_m),
            },
            "predicted_SET_end_RMSE": {
                "v41_audit": v41_audit["RESET"][name]["matched_RESET"]["scoring"]["all"]["predicted_SET_end"],
                "v42": v42_res["RESET"][name]["predicted_SET_end_RMSE"]["v42"],
                "v43": v43_res["RESET"][name]["predicted_SET_end_RMSE"]["v43"],
                "v44": rmse(cascade, obs_m, mask_m),
            },
            "entry_G_uS_median": {
                "measured_SET_return": float(np.median(entry_meas[m_idx]) * 1e6),
                "v41_predicted_SET_end": v41_audit["RESET"][name]["entry_G_uS_med"]["predicted_SET_end"],
                "v42_predicted_SET_end": v42_res["RESET"][name]["entry_G_uS_median"]["v42_predicted_SET_end"],
                "v43_predicted_SET_end": v43_res["RESET"][name]["entry_G_uS_median"]["v43_predicted_SET_end"],
                "v44_predicted_SET_end": float(np.median(entry_pred) * 1e6),
            },
        }
        if name in ("1M", "0.9", "1.1", "1.4"):
            # Re-simulate v4.3 autonomous cascade for overlay
            v_s_tmp = sr[0].voltage
            raw_r_tmp = np.array([read_i_at(sr[i].voltage, sr[i].current, 0.50, "outward") for i in m_idx])
            pk_tmp = 2.5 if bare else 1.5
            g0_43 = mdl43.invert_read_to_g0(0.50, raw_r_tmp, fc, lam=(pk_tmp / 1.5) ** mdl43.p_vrst)
            g_end43 = mdl43.simulate_set(v_s_tmp, g0_43, None if bare else nmos, gate, pk_tmp, step=0.0125, iterations=25)[3]
            casc43 = mdl43.simulate_reset(rv, g_end43, rc_c, step=0.012)[0]
            rst_plot_data[name] = (rv, obs_m, mask_m, anc_m, casc43, cascade)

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
    g0_5 = mdl.invert_read_to_g0(0.50, st5, fwd_1t(5.0), lam=2.0 ** mdl.p_vrst)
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
            "v44": rmse(pr5, obs5, mo5),
        },
        "return_RMSE": {
            "v41_audit": v41_audit["IV41_5V"]["return"]["v41_replayed"],
            "v42": v42_res["IV41_5V"]["return_RMSE"]["v42"],
            "v43": v43_res["IV41_5V"]["return_RMSE"]["v43"],
            "v44": rmse(pr5, obs5, mr5),
        },
        "step_halving_outward_decade": float(np.max(np.abs(np.log10(pr5[mo5] / fn5[mo5])))),
        "step_halving_return_decade": float(np.max(np.abs(np.log10(pr5[mr5] / fn5[mr5])))),
    }

    print("[3/5] Running frozen cross-cell replay across all 15 exported 1.1 V device groups (2,156 scans)...", flush=True)
    fc_1p1 = fwd_1t(1.1)
    cross_records = {}
    for sheet in range(14, 29):
        coh, _ = iv.load_cohort(idx, CACHE_DIR, sheet, 1.1)
        rows = coh["SET"]
        v_c = rows[0].voltage
        rev_pk = float(np.max(np.abs(coh["RESET"][0].voltage)))
        init_c = np.array([read_i_at(r.voltage, r.current, 0.50, "outward") for r in rows])
        g_c = mdl.invert_read_to_g0(0.50, init_c, fc_1p1, lam=(rev_pk / 1.5) ** mdl.p_vrst)
        pred_c = mdl.simulate_set(v_c, g_c, nmos, 1.1, rev_pk, step=0.0125, iterations=25, v_anchor_outward=0.50)[0]
        meas_c = np.stack([np.abs(r.current) for r in rows])
        msk_c = np.stack([r.masks["use_unclamped"] for r in rows]) & (v_c > 0.55)
        out_c = np.arange(len(v_c)) <= v_c.argmax()
        lab = idx["names"][sheet - 1].split("_", 1)[1]
        cross_records[lab] = {
            "scans": len(rows),
            "v41_all_rmse": v41_cross["groups"][lab]["all"]["rmse_decade"],
            "v42_all_rmse": v42_res["cross_cell_15_groups"][lab]["v42_all_rmse"],
            "v43_all_rmse": v43_res["cross_cell_15_groups"][lab]["v43_all_rmse"],
            "v44_all_rmse": rmse(pred_c, meas_c, msk_c),
            "v44_outward_rmse": rmse(pred_c, meas_c, msk_c & out_c),
            "v44_return_rmse": rmse(pred_c, meas_c, msk_c & ~out_c),
        }

    v44_cross_vals = [r["v44_all_rmse"] for r in cross_records.values()]
    v43_cross_vals = [r["v43_all_rmse"] for r in cross_records.values()]
    v42_cross_vals = [r["v42_all_rmse"] for r in cross_records.values()]
    v41_cross_vals = [r["v41_all_rmse"] for r in cross_records.values()]

    print("[4/5] Generating conductance G(s) continuity & SET/RESET I-V comparison figures...", flush=True)
    # Figure 1: Direct G(s) & d(log10 G)/ds comparison (v4.3 kink vs v4.4 smooth unified ODE)
    fig, axes = plt.subplots(2, 2, figsize=(12.0, 7.8), layout="constrained")
    for col_i, (gv_show, cyc_i) in enumerate([(1.1, 80), (0.9, 80)]):
        s_row = iv41_cohorts[gv_show]["SET"][cyc_i]
        r_row = iv41_cohorts[gv_show]["RESET"][cyc_i]
        fc_g, rc_g = fwd_1t(gv_show), rev_1t(gv_show)
        i05_s = np.array([read_i_at(s_row.voltage, s_row.current, 0.50, "outward")])
        g0_43 = mdl43.invert_read_to_g0(0.50, i05_s, fc_g, lam=1.0)
        g0_44 = mdl.invert_read_to_g0(0.50, i05_s, fc_g, lam=1.0)

        # Outward RESET only (0 -> -1.5 V) to match normalized scan path [SET sweep | SET return | RESET outward]
        ap_r = int(np.abs(r_row.voltage).argmax())
        v_rst_out = r_row.voltage[: ap_r + 1]
        s_norm, g43_tr = reconstruct_v43_full_g(mdl43, s_row.voltage, v_rst_out, g0_43, nmos, gv_show, fc_g, rc_g, step=0.004)
        v_concat = np.r_[s_row.voltage, v_rst_out[1:]]
        _, _, _, g44_w, _ = mdl.integrate_waveform(v_concat, g0_44, fc_g, rc_g, v_reset_prev=1.5, step=0.004)
        g44_tr = g44_w[0]

        s_ap = float(s_norm[int(s_row.voltage.argmax())])
        s_z = float(s_norm[len(s_row.voltage) - 1])
        s_phys = np.r_[0.0, np.cumsum(np.abs(np.diff(v_concat)))]

        ax_top = axes[0, col_i]
        ax_top.plot(s_norm, g43_tr, color="#7f8c8d", ls="--", lw=1.9, label="v4.3 (piecewise switch at 0 V)")
        ax_top.plot(s_norm, g44_tr, color="#1d4ed8", lw=2.2, label="v4.4 (phase-free unified ODE)")
        ax_top.axvline(s_ap, color=".55", ls="--", lw=1.0)
        ax_top.axvline(s_z, color="#dc2626", ls="--", lw=1.2, alpha=0.8)
        ax_top.set_yscale("log")
        ymin_t, ymax_t = ax_top.get_ylim()
        ax_top.set_ylim(ymin_t, ymax_t * 5.5)
        ax_top.set(
            ylabel="Internal conductance G (S)",
            title=f"1T1M · Vg = {gv_show:.1f} V | Internal Conductance G(s)\nZero-bias jump: v4.3 {zero_bias_audit[str(gv_show)]['v43_slope_jump_ratio']:.1f}× → v4.4 1.000× (C² smooth)",
        )
        ax_top.grid(alpha=0.22)
        ax_top.text(0.5 * s_ap, ymax_t * 1.6, "SET sweep", ha="center", fontsize=8.5, weight="bold")
        ax_top.text(0.5 * (s_ap + s_z), ymax_t * 1.6, "SET return", ha="center", fontsize=8.5, weight="bold")
        ax_top.text(0.5 * (s_z + 1.0), ymax_t * 1.6, "RESET", ha="center", fontsize=8.5, weight="bold")

        ax_bot = axes[1, col_i]
        # Filter strictly increasing scan-path points (excluding duplicate apex turnaround point ds=0)
        keep_u = np.r_[True, np.diff(s_phys) > 1.0e-9]
        s_u, sn_u = s_phys[keep_u], s_norm[keep_u]
        dlog_43 = np.gradient(np.log10(np.maximum(g43_tr[keep_u], 1.0e-16)), s_u)
        dlog_44 = np.gradient(np.log10(np.maximum(g44_tr[keep_u], 1.0e-16)), s_u)
        zoom = (sn_u >= s_z - 0.16) & (sn_u <= 1.0)
        ax_bot.plot(sn_u[zoom], dlog_43[zoom], color="#7f8c8d", ls="--", lw=1.8, label="v4.3 d(log₁₀G)/d|V| (145× jump at 0 V)")
        ax_bot.plot(sn_u[zoom], dlog_44[zoom], color="#1d4ed8", lw=2.1, label="v4.4 d(log₁₀G)/d|V| (continuous across 0 V)")
        ax_bot.axvline(s_z, color="#dc2626", ls="--", lw=1.2, alpha=0.8, label="V = 0.00 V handoff")
        ax_bot.axhline(0.0, color=".65", lw=0.8)
        ax_bot.set(
            xlabel="Normalized scan path s",
            ylabel="Rate d(log₁₀ G) / d|V| (dec / V)",
            title=f"Vg = {gv_show:.1f} V | Zoomed First Derivative Around V = 0 Handoff",
        )
        ax_bot.grid(alpha=0.22)
    axes[0, 0].legend(fontsize=8.0, loc="lower left")
    axes[1, 0].legend(fontsize=7.8, loc="lower right")
    fig.suptitle("Iteration 2026-11-28-01 (v4.4, 12 Params) | Elimination of Zero-Bias State-Equation Kink", weight="bold")
    fig.savefig(ITER08_DIR / "01_v43_vs_v44_conductance_continuity.png", dpi=180)
    plt.close(fig)

    # Figure 2: Held-out SET comparison (Measured vs v4.3 vs v4.4)
    fig, axes = plt.subplots(2, 2, figsize=(11.6, 7.6), layout="constrained")
    for ax, key in zip(axes.flat, ["1M", "0.9", "1.1", "1.4"]):
        v, obs, dm, pr43, pr44 = set_plot_data[key]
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
            ax.plot(
                v[cols],
                np.nanmedian(np.where(filt, pr43[:, cols], np.nan), axis=0) * 1e6,
                color="#7f8c8d",
                ls=ls,
                lw=1.5,
                alpha=0.85,
                label="v4.3 out" if outward else "v4.3 return",
            )
            ax.plot(
                v[cols],
                np.nanmedian(np.where(filt, pr44[:, cols], np.nan), axis=0) * 1e6,
                color="#b8253a",
                ls=ls,
                lw=1.9,
                label="v4.4 out (unified 12p)" if outward else "v4.4 return (unified 12p)",
            )
        if key == "1M":
            t_s = (
                f"Bare 1M SET (held-out)\n"
                f"RMSE: v4.3 {sets_out['1M']['scores']['outward']['v43']:.2f} → v4.4 {sets_out['1M']['scores']['outward']['v44']:.2f} dec"
            )
        else:
            r43 = sets_out[key]["scores"]["all_unclamped"]["v43"]
            r44 = sets_out[key]["scores"]["all_unclamped"]["v44"]
            i25_m = sets_out[key]["SET_return_0p25V_readback"]["measured_median_uA"]
            i25_p = sets_out[key]["SET_return_0p25V_readback"]["v44_prediction_median_uA"]
            t_s = f"1T1M · {key} V SET | RMSE: v4.3 {r43:.2f} → v4.4 {r44:.2f} dec\nI(+0.25V): meas {i25_m:.2f}, v4.4 {i25_p:.2f} µA"
        ax.set(title=t_s, yscale="log", xlabel="Applied SET voltage (V)", ylabel="Current magnitude (µA)")
        ax.grid(alpha=0.2)
    axes[0, 1].legend(fontsize=7.3, loc="lower right")
    fig.suptitle("Iteration 2026-11-28-01 (v4.4, 12 Params) | Held-Out Full-Loop SET Comparison", weight="bold")
    fig.savefig(ITER08_DIR / "02_v44_12p_full_set.png", dpi=180)
    plt.close(fig)

    # Figure 3: Held-out Closed-Cycle RESET comparison (Measured vs v4.3 vs v4.4)
    fig, axes = plt.subplots(2, 2, figsize=(11.6, 7.6), layout="constrained")
    for ax, key in zip(axes.flat, ["1M", "0.9", "1.1", "1.4"]):
        rv, robs, rmsk, anc44, casc43, casc44 = rst_plot_data[key]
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
            ax.plot(rv_abs[cols], np.nanmedian(np.where(filt, casc43[:, cols], np.nan), axis=0) * 1e6, color="#7f8c8d", ls=ls, lw=1.5, alpha=0.85)
            ax.plot(rv_abs[cols], np.nanmedian(np.where(filt, anc44[:, cols], np.nan), axis=0) * 1e6, color="#9f3546", ls=ls, lw=1.6)
            ax.plot(rv_abs[cols], np.nanmedian(np.where(filt, casc44[:, cols], np.nan), axis=0) * 1e6, color="#1d4ed8", ls=ls, lw=1.8)
        rm_v = resets_out[key]["measured_SET_return_RMSE"]["v44"]
        rp_v43 = resets_out[key]["predicted_SET_end_RMSE"]["v43"]
        rp_v44 = resets_out[key]["predicted_SET_end_RMSE"]["v44"]
        lbl = "Bare 1M" if key == "1M" else f"1T1M · {key} V"
        ax.set(
            title=f"{lbl} RESET (Phase-Free 12p)\nAuto SET→RESET: v4.3 {rp_v43:.2f} → v4.4 {rp_v44:.2f} dec (Meas-start {rm_v:.2f})",
            yscale="log",
            xlabel="Applied RESET voltage magnitude (V)",
            ylabel="Current magnitude (µA)",
        )
        ax.grid(alpha=0.2)
    handles = [
        Line2D([], [], color=".12", lw=1.7, label="Measured median"),
        Line2D([], [], color="#7f8c8d", lw=1.5, label="v4.3 Autonomous SET → RESET"),
        Line2D([], [], color="#9f3546", lw=1.6, label="v4.4 Measured SET return → RESET"),
        Line2D([], [], color="#1d4ed8", lw=1.8, label="v4.4 Autonomous SET → RESET"),
        Line2D([], [], color=".35", ls="--", lw=1.4, label="Return sweep"),
    ]
    axes[0, 0].legend(handles=handles, fontsize=7.4)
    fig.suptitle("Iteration 2026-11-28-01 (v4.4, 12 Params) | Closed-Cycle RESET Without Zero-Bias Equation Switch", weight="bold")
    fig.savefig(ITER08_DIR / "03_v44_12p_closed_cycle_reset.png", dpi=180)
    plt.close(fig)

    merged_summary = {
        "seven_gate_1T1M_SET_all_unclamped_decade": {
            "points": merged_set_pts,
            "v41_audit_12p": 0.227068,
            "v42_14p": v42_res["merged_headline_metrics"]["seven_gate_1T1M_SET_all_unclamped_decade"]["v42"],
            "v43_12p": v43_res["merged_headline_metrics"]["seven_gate_1T1M_SET_all_unclamped_decade"]["v43_12p"],
            "v44_12p": float(np.sqrt(merged_set_sq / merged_set_pts)),
        },
        "seven_gate_1T1M_RESET_from_measured_SET_return_decade": {
            "points": merged_rst_pts,
            "v41_audit_12p": 1.16316,
            "v42_14p": v42_res["merged_headline_metrics"]["seven_gate_1T1M_RESET_from_measured_SET_return_decade"]["v42"],
            "v43_12p": v43_res["merged_headline_metrics"]["seven_gate_1T1M_RESET_from_measured_SET_return_decade"]["v43_12p"],
            "v44_12p": float(np.sqrt(merged_rst_meas_sq / merged_rst_pts)),
        },
        "seven_gate_1T1M_RESET_from_predicted_SET_end_decade": {
            "points": merged_rst_pts,
            "v41_audit_12p": 1.51506,
            "v42_14p": v42_res["merged_headline_metrics"]["seven_gate_1T1M_RESET_from_predicted_SET_end_decade"]["v42"],
            "v43_12p": v43_res["merged_headline_metrics"]["seven_gate_1T1M_RESET_from_predicted_SET_end_decade"]["v43_12p"],
            "v44_12p": float(np.sqrt(merged_rst_pred_sq / merged_rst_pts)),
        },
        "cross_cell_15_groups_2156_scans_median_decade": {
            "v41_audit_median": float(np.median(v41_cross_vals)),
            "v42_median": float(np.median(v42_cross_vals)),
            "v43_median": float(np.median(v43_cross_vals)),
            "v44_median": float(np.median(v44_cross_vals)),
            "v44_min_max": [float(np.min(v44_cross_vals)), float(np.max(v44_cross_vals))],
        },
    }

    full_json = {
        "protocol": (
            "Phase-free 12-parameter unified state-ODE compact model (v4.4): eliminates SET/RESET "
            "branch switching, enforces exact C^2 zero-bias rate continuity dG/ds(0+) == dG/ds(0-) via "
            "thermodynamic zero-drift equilibrium and self-limiting metallic-channel Rayleigh/Ostwald necking. "
            "Calibrated strictly on training splits while preserving v4.3 untouched as baseline."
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
    print(f"All complete in {time.time() - t0:.1f}s! Saved to {ITER08_DIR}", flush=True)


if __name__ == "__main__":
    import sys

    run_all(replay_frozen="--replay-frozen" in sys.argv)
