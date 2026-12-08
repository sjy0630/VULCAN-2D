"""End-to-end calibration, B1500A timing audit & full benchmark for Iteration 2026-12-07-01 (v5.0).

Upgrades the v4.9 voltage arc-length ODE to v5.0 time-domain dynamics with 12 shared
material parameters. Per-scan low-voltage SET reads initialize the state on evaluation data.

1. B1500A timing reference (6 CSV records on target ``4-6-3``, outside the material fit):
   - Adjacent timestamps for 202-point records average 4.20 s apart. Time is recorded once
     per sweep at one-second resolution. The replay assumes an effective 20 ms/pt cadence.
   - Maps physical sweep speeds across existing cohorts: ``IV41`` (10 mV/pt -> 0.50 V/s), ``15-cell array``
     (20 mV/pt -> 1.00 V/s), ``Bare 1M RESET`` (25 mV/pt -> 1.25 V/s), and ``Bare 1M SET`` (50 mV/pt -> 2.50 V/s).

2. Controlled Two-Stage Comparison against v4.9:
   - Comparator A (``v50_zero_refit``): Time-domain replay starting from frozen v4.9 parameters ``t``
     (``k_ret_relax_per_s = 0.50 * k_ret_relax_per_V``, ``R_RST_DIFF_MAX_PER_S = 24.5 s^-1``) with zero refitting.
   - Candidate B (``v50``): 12-parameter joint closed-loop calibration strictly on the identical training splits
     (Bare 1M first 14 cycles + IV41 0.9-1.3 V first 70%), plus task-separated ``HierarchicalVariabilityV50``.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict
from datetime import datetime
import glob
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import sys
import time

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl")
if str(Path(__file__).resolve().parents[1]) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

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
from analysis.unified_compact_v44 import NMOS_GATE_OFFSET_V
from analysis.unified_compact_v47 import UnifiedCompactV47
from analysis.unified_compact_v48 import UnifiedCompactV48
from analysis.unified_compact_v49 import UnifiedCompactV49
from analysis.unified_compact_v50 import (
    DT_B1500A_STEP_S,
    R_RST_DIFF_MAX_PER_S,
    V_SWEEP_REF_V_PER_S,
    HierarchicalVariabilityV50,
    UnifiedCompactV50,
)
from vulcan2d import validate_shared_device as shared
from vulcan2d.transistor import load_reverse_lookup

REPO_ROOT = Path(__file__).resolve().parents[1]
CACHE_DIR = REPO_ROOT.parent / "outputs" / "vulcan-handoff" / "iv41_cache"
TIMESTAMP_CSV_DIR = REPO_ROOT.parent.parent / "VULCAN-2D"
RESET_STEP_V = 0.003
AUDIT_V41_DIR = REPO_ROOT.parent / "outputs" / "VULCAN-2D-v4.1-只读测评-2026-11-27"
EVIDENCE_DIR = REPO_ROOT / "docs" / "model-exploration" / "evidence"

ITER07_JSON = (
    REPO_ROOT
    / "docs"
    / "model-exploration"
    / "iterations"
    / "2026-11-27-02-十二参数精简整圈闭环模型"
    / "iteration_2026_11_27_02_results.json"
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
ITER12_JSON = (
    REPO_ROOT
    / "docs"
    / "model-exploration"
    / "iterations"
    / "2026-12-01-01-金属桥烧结热标度与蒙特卡洛随机涨落包络"
    / "iteration_2026_12_01_01_results.json"
)
ITER13_JSON = (
    REPO_ROOT
    / "docs"
    / "model-exploration"
    / "iterations"
    / "2026-12-01-02-扩散限速平滑剥落与双层泊松随机包络"
    / "iteration_2026_12_01_02_results.json"
)
ITER14_DIR = (
    REPO_ROOT
    / "docs"
    / "model-exploration"
    / "iterations"
    / "2026-12-07-01-B1500A实测驻留时间域统一动力学模型"
)


def sha256_file(path: Path) -> str:
    h = sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def parse_b1500a_timing_reference(csv_dir: Path) -> dict:
    """Read record-level timestamps and voltage traces for the timing reference."""
    csv_paths = sorted(glob.glob(str(csv_dir / "*4-6-3*.csv")))
    if len(csv_paths) != 6:
        raise ValueError(f"Expected six 4-6-3 timing CSVs in {csv_dir}, found {len(csv_paths)}")
    rows = []
    for p_str in csv_paths:
        p = Path(p_str)
        lines = p.read_text(encoding="utf-8", errors="replace").splitlines()
        rec_time_str = lines[115].split(",", 2)[2].strip()
        dt_rec = datetime.strptime(rec_time_str, "%m/%d/%Y %H:%M:%S")
        m = re.search(r";\s*([0-9_]+\s+[0-9_]+\s+[AP]M)\]", p.name)
        fn_time_str = m.group(1) if m else ""
        dt_fn = datetime.strptime(fn_time_str, "%m_%d_%Y %I_%M_%S %p")
        vals = [l.split(",")[1:] for l in lines if l.startswith("DataValue,")]
        vs = np.array([float(v[0]) for v in vals], dtype=float)
        igs = np.array([float(v[1]) for v in vals], dtype=float)
        rows.append(
            {
                "dt_obj": dt_rec,
                "filename": p.name,
                "sha256": sha256_file(p),
                "setup_title": lines[1].split(",", 1)[1].strip(),
                "line116_record_time": rec_time_str,
                "filename_time": fn_time_str,
                "line116_equals_filename_second": bool(dt_rec == dt_fn),
                "n_points": int(len(vs)),
                "v_start_V": float(vs[0]),
                "v_peak_V": float(vs[np.argmax(np.abs(vs))]),
                "dv_step_mV": round(float(abs(vs[1] - vs[0])) * 1e3, 3),
                "total_v_span_V": round(float(np.sum(np.abs(np.diff(vs)))), 4),
                "i_abs_max_uA": round(float(np.max(np.abs(igs))) * 1e6, 3),
                "v_trace": vs,
                "i_trace": np.abs(igs),
            }
        )
    rows.sort(key=lambda r: r["dt_obj"])
    deltas = []
    for i, r in enumerate(rows):
        if i == 0:
            r["delta_from_prev_s"] = None
        else:
            d_s = float((r["dt_obj"] - rows[i - 1]["dt_obj"]).total_seconds())
            r["delta_from_prev_s"] = d_s
            deltas.append(d_s)
    clean_records = [{k: v for k, v in r.items() if k not in ("dt_obj", "v_trace", "i_trace")} for r in rows]
    raw_traces = [(r["setup_title"], r["line116_record_time"], r["delta_from_prev_s"], r["v_trace"], r["i_trace"]) for r in rows]
    return {
        "instrument": "Keysight B1500A (SMU4:HR + SMU1:HP, Filter=ON, HR ADC Mode=AUTO Coeff=6, AutoZero=OFF, Hold=0, Delay=0)",
        "reference_target": "4-6-3 (separate device batch; used strictly for instrument timing calibration, zero material fitting)",
        "n_sweeps": len(rows),
        "points_per_sweep": 202,
        "inter_record_deltas_s": deltas,
        "mean_period_per_202pt_sweep_s": round(float(np.mean(deltas)), 4),
        "mode_period_per_202pt_sweep_s": round(float(np.median(deltas)), 4),
        "gross_ms_per_point": round(float(np.mean(deltas)) / 202.0 * 1e3, 3),
        "steady_mode_ms_per_point": round(float(np.median(deltas)) / 202.0 * 1e3, 3),
        "adopted_hardware_dt_step_s": DT_B1500A_STEP_S,
        "adopted_hardware_dt_step_ms": DT_B1500A_STEP_S * 1e3,
        "physical_basis": (
            "Adjacent records average 4.20 s apart at one-second timestamp resolution; no per-point time is exported. "
            "20 ms/point is the assumed effective cadence, giving 4.02 s across 201 modeled intervals."
        ),
        "dataset_sweep_rate_mapping": {
            "reference_4_6_3_SET_12mV": {"dv_mV": 12.0, "n_points": 202, "duration_s": 4.02, "v_sweep_V_per_s": 0.60},
            "reference_4_6_3_RESET_7mV": {"dv_mV": 7.0, "n_points": 202, "duration_s": 4.02, "v_sweep_V_per_s": 0.35},
            "IV41_0p9_to_1p5V_SET_RESET_10mV": {"dv_mV": 10.0, "n_points_set": 1002, "n_points_reset": 302, "v_sweep_V_per_s": 0.50},
            "IV41_5p0V_SET_RESET_10mV": {"dv_mV": 10.0, "n_points_set": 1302, "n_points_reset": 602, "v_sweep_V_per_s": 0.50},
            "Fig2c_and_15_array_cells_20mV": {"dv_mV": 20.0, "n_points_set": 502, "n_points_reset": 172, "v_sweep_V_per_s": 1.00},
            "Bare_1M_SET_50mV": {"dv_mV": 50.0, "n_points": 202, "duration_s": 4.02, "v_sweep_V_per_s": 2.50},
            "Bare_1M_RESET_25mV": {"dv_mV": 25.0, "n_points": 202, "duration_s": 4.02, "v_sweep_V_per_s": 1.25},
        },
        "records": clean_records,
        "_raw_traces": raw_traces,
    }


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


def calibrate_v50(
    train_set: dict,
    iv41_cohorts: dict,
    bare_set_tr: list,
    bare_rst_tr: list,
    fwd_1t_fn,
    rev_1t_fn,
    v49_params: dict[str, float],
) -> tuple[np.ndarray, float, int]:
    """Joint closed-loop time-domain calibration strictly on training splits (warm-started from v4.9)."""
    set_blocks = []
    set_sub_idx = {}
    for name, (items, circuit) in train_set.items():
        bare = name == "1M"
        if not bare:
            sub = np.linspace(0, len(items) - 1, min(10, len(items)), dtype=int)
            items = [items[i] for i in sub]
            # The SET filter can drop rows. RESET still uses the original cohort order.
            set_sub_idx[float(name)] = [cohort_index for cohort_index, _, _ in items]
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
            0.30,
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
                0.70 / 5.0,
            )
        )

    p0 = UnifiedCompactV50.from_dict(v49_params).raw.copy()
    bounds = [
        (np.log(20.0), np.log(72.0)),
        (6.6, 8.6),
        (0.85, 1.45),
        (np.log(2.5e-9), np.log(1.5e-8)),
        (1.80, 2.65),
        (1.50, 1.78),
        (9.5, 13.8),
        (0.48, 0.88),
        (2.9, 6.6),
        (np.log(3.5e4), np.log(2.2e5)),
        (np.log(3.5e-7), np.log(8.2e-7)),
        (2.0, 6.5),
    ]
    p0 = np.clip(p0, [b[0] for b in bounds], [b[1] for b in bounds])

    fc_cache = {g: UnifiedCompactV50._prep_1t(fwd_1t_fn(g)) for g in (0.9, 1.0, 1.1, 1.2, 1.3)}
    fc_raw_cache = {g: fwd_1t_fn(g) for g in (0.9, 1.0, 1.1, 1.2, 1.3)}
    rc_cache = {g: UnifiedCompactV50._prep_1t(rev_1t_fn(g)) for g in (0.9, 1.0, 1.1, 1.2, 1.3)}

    def eval_losses(p: np.ndarray) -> tuple[float, float]:
        mdl = UnifiedCompactV50(p)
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
            v_slice = voltage[i_anc:]
            has_tail = abs(float(v_slice[-1])) > 1.0e-9
            t_fwd = None
            if has_tail:
                t_b = np.arange(len(v_slice), dtype=float) * DT_B1500A_STEP_S
                dv_l = abs(float(v_slice[-1] - v_slice[-2])) if len(v_slice) >= 2 else abs(float(v_slice[-1]))
                dt_tail = (abs(float(v_slice[-1])) / max(dv_l, 1.0e-9)) * DT_B1500A_STEP_S
                t_fwd = np.r_[t_b, t_b[-1] + dt_tail]
                v_fwd = np.r_[v_slice, 0.0]
            else:
                v_fwd = v_slice
            cur_f, _, cur_unc_f, g_w, _ = mdl.integrate_waveform(
                v_fwd,
                g0_in,
                c1t_p,
                r1t_p,
                v_reset_prev=vrst,
                step=0.055,
                iterations=14,
                max_sub=18,
                g_hrs_floor=g_base,
                t_waveform=t_fwd,
            )
            g_end_map[key_n] = g_w[:, -1]
            g_base_map[key_n] = g_base
            lam_end_map[key_n] = mdl.last_lambda_wave[:, -1].copy()
            if has_tail:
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
                step=0.045,
                max_sub=18,
                g_hrs_floor=g_base,
                lam0_entry=lam_pred_end,
            )

            v_sw_ret = 2.50 if bare else V_SWEEP_REF_V_PER_S
            g_at_25 = mdl.invert_read_to_g0(0.25, i_set25, fc_1t, lam=1.0)
            g_meas_end = mdl.relax_from_read_to_zero(
                g_at_25, 0.25, fwd_1t=c1t_p, rev_1t=r1t_p, step=0.050, sweep_rate_v_per_s=v_sw_ret
            )
            pred_meas, _, _ = mdl.simulate_reset(
                r_volt, g_meas_end, r1t_p, fwd_1t_curve=c1t_p, step=0.045, max_sub=18, g_hrs_floor=None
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
    print(f"  Initial v5.0 (zero-refit) SET loss = {s_l0:.4f}, RESET loss = {r_l0:.4f}, joint = {j0:.4f} (1 eval = {time.time()-t_eval0:.2f}s)", flush=True)

    idx_s1 = [5, 7, 8, 9, 10, 11]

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
        options={"maxfev": 42, "ftol": 1.5e-3, "xtol": 2.5e-3},
    )
    p1 = p0.copy()
    if res1.fun < j0:
        p1[idx_s1] = res1.x
    j1 = float(min(res1.fun, j0))
    print(f"  Stage 1 converged (loss={j1:.4f}, nfev={res1.nfev})", flush=True)

    idx_s2 = [1, 4, 5, 6, 7, 8, 11]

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
        options={"maxfev": 56, "ftol": 1.5e-3, "xtol": 2.5e-3},
    )
    p_best = p1.copy()
    if res2.fun < j1:
        p_best[idx_s2] = res2.x
    best_fun = float(min(res2.fun, j1))
    print(f"  Stage 2 converged (loss={best_fun:.4f}, nfev={res2.nfev})", flush=True)
    return p_best, best_fun, int(res1.nfev + res2.nfev + 1)


def run_all(
    replay_frozen: bool = False, timing_csv_dir: Path = TIMESTAMP_CSV_DIR, output_dir: Path = ITER14_DIR
):
    t0 = time.time()
    output_dir.mkdir(parents=True, exist_ok=True)

    print("[0/6] Auditing B1500A hardware timestamp CSVs (target 4-6-3, timing-only reference)...", flush=True)
    timing_audit = parse_b1500a_timing_reference(timing_csv_dir)
    raw_timing_traces = timing_audit.pop("_raw_traces")
    print(
        f"  Extracted {timing_audit['n_sweeps']} B1500A sweeps: mean period = {timing_audit['mean_period_per_202pt_sweep_s']}s, "
        f"median = {timing_audit['mode_period_per_202pt_sweep_s']}s; assumed dt = {DT_B1500A_STEP_S * 1e3:g} ms/pt",
        flush=True,
    )

    idx = json.loads((CACHE_DIR / "index.json").read_text(encoding="utf-8"))
    nmos = StandaloneNMOS.fit_fig2b(REPO_ROOT / "vulcan2d/data/fig2b_transistor_lookup.json")
    rev_lookup = load_reverse_lookup()

    v41_audit = json.loads((AUDIT_V41_DIR / "scores.json").read_text(encoding="utf-8"))
    v43_res = json.loads(ITER07_JSON.read_text(encoding="utf-8"))
    v45_res = json.loads(ITER09_JSON.read_text(encoding="utf-8"))
    v46_res = json.loads(ITER10_JSON.read_text(encoding="utf-8"))
    v47_res = json.loads(ITER11_JSON.read_text(encoding="utf-8"))
    v48_res = json.loads(ITER12_JSON.read_text(encoding="utf-8"))
    v49_res = json.loads(ITER13_JSON.read_text(encoding="utf-8"))

    mdl47 = UnifiedCompactV47.from_dict(v47_res["parameters"])
    mdl48 = UnifiedCompactV48.from_dict(v48_res["parameters"])
    mdl49 = UnifiedCompactV49.from_dict(v49_res["parameters"])
    mdl50_zr = UnifiedCompactV50.from_dict(v49_res["parameters"])  # v4.9 starting parameters in the v5.0 dynamics

    def fwd_1t(g: float, offset_v: float = NMOS_GATE_OFFSET_V):
        return nmos.monotone_table(g, scale=1.0, offset_v=offset_v, vmax=6.0)

    def rev_1t(g: float):
        vd = np.linspace(0.0, 2.0, 201)
        return vd, np.array([rev_lookup.current(float(v), float(g)) for v in vd])

    prior = json.loads((EVIDENCE_DIR / "single_gap_series_set.json").read_text())["fit"]
    train_set, test_set, _, _ = joint.load_split(CACHE_DIR, prior["beta_per_V"])
    groups_1m, _ = shared.load_groups()
    bs, br = groups_1m[("1M", None, "SET")], groups_1m[("1M", None, "RESET")]
    iv41_cohorts = {
        g: iv.load_cohort(idx, CACHE_DIR, round((g - 0.9) * 10) + 5, g)[0]
        for g in (0.9, 1.0, 1.1, 1.2, 1.3, 1.4, 1.5)
    }

    out_json_path = output_dir / "iteration_2026_12_07_01_results.json"
    ckpt_json_path = output_dir / "calibrated_v50_params_checkpoint.json"
    if replay_frozen:
        src_p = ckpt_json_path if ckpt_json_path.exists() else out_json_path
        prev_j = json.loads(src_p.read_text(encoding="utf-8"))
        mdl = UnifiedCompactV50.from_dict(prev_j["parameters"])
        print(f"[1/6] Loaded frozen calibrated 12-parameter v5.0 model from {src_p.name}...", flush=True)
    else:
        print("[1/6] Calibrating 12-parameter v5.0 physical time-domain core strictly on training splits...", flush=True)
        x_v50, joint_loss_f, tot_nfev = calibrate_v50(
            train_set, iv41_cohorts, bs[:14], br[:14], fwd_1t, rev_1t, v49_res["parameters"]
        )
        mdl = UnifiedCompactV50(x_v50)
        ckpt_json_path.write_text(
            json.dumps({"parameters": mdl.to_dict(), "joint_loss": joint_loss_f, "nfev": tot_nfev}, indent=2) + "\n",
            encoding="utf-8",
        )
        print(f"  Core converged in {time.time() - t0:.1f}s (joint_loss={joint_loss_f:.4f}, nfev={tot_nfev})", flush=True)

    print("[2/6] Calibrating HierarchicalVariabilityV50 Poisson C2C dispersions strictly from IV41 training splits...", flush=True)
    var_wrapper = HierarchicalVariabilityV50.calibrate_from_training_splits(mdl, iv41_cohorts, nmos)
    print(f"  HierarchicalVariabilityConfig = {var_wrapper.config.to_dict()}", flush=True)

    print("[3/6] Auditing held-out SET + RESET (v4.9 vs v5.0-zero-refit vs v5.0), step-halving & zero-bias C^2...", flush=True)
    sets_out, resets_out, zero_bias_audit = {}, {}, {}
    sim_end_states, sim_base_states, sim_lam_states = {}, {}, {}
    zr_end_states, zr_base_states, zr_lam_states = {}, {}, {}
    set_plot_data, rst_plot_data = {}, {}
    merged_set_sq, merged_set_zr_sq, merged_set_pts = 0.0, 0.0, 0
    merged_rst_meas_sq, merged_rst_pred_sq, merged_rst_zr_meas_sq, merged_rst_zr_pred_sq, merged_rst_pts = (
        0.0,
        0.0,
        0.0,
        0.0,
        0,
    )
    bare_1m_taper_profile = {}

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

        g0_zr = mdl50_zr.invert_read_to_g0(0.50, raw_r, fc, lam=float(mdl50_zr.prior_lambda(peak)))
        pred_zr, _, _, g_end_zr, _, _ = mdl50_zr.simulate_set(
            v, g0_zr, None if bare else nmos, gate, peak, step=0.0125, iterations=25, v_anchor_outward=0.50
        )
        lam_end_zr = mdl50_zr.last_set_end_lambda.copy()

        sim_end_states[name] = {row.label: g_e for (_, row, _), g_e in zip(items, g_end0)}
        sim_base_states[name] = {row.label: 0.90 * g_i for (_, row, _), g_i in zip(items, g0)}
        sim_lam_states[name] = {row.label: l_e for (_, row, _), l_e in zip(items, lam_end0)}
        zr_end_states[name] = {row.label: g_e for (_, row, _), g_e in zip(items, g_end_zr)}
        zr_base_states[name] = {row.label: 0.90 * g_i for (_, row, _), g_i in zip(items, g0_zr)}
        zr_lam_states[name] = {row.label: l_e for (_, row, _), l_e in zip(items, lam_end_zr)}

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
                    "v47": v47_res["SET"][name]["scores"][k]["v47"],
                    "v48": v48_res["SET"][name]["scores"][k]["v48"],
                    "v49": v49_res["SET"][name]["scores"][k]["v49"],
                    "v50_zero_refit": rmse(pred_zr, obs, sm),
                    "v50": rmse(pred, obs, sm),
                }
        if not bare:
            merged_set_sq += float(np.sum(np.log10(pred[mask] / obs[mask]) ** 2))
            merged_set_zr_sq += float(np.sum(np.log10(pred_zr[mask] / obs[mask]) ** 2))
            merged_set_pts += int(mask.sum())

        ret_pred_025 = np.array([read_i_at(v, row, 0.25, "return") for row in pred])
        ret_meas_025 = np.array([read_i_at(v, row, 0.25, "return") for row in obs])
        threshold = 1.0e-3 if bare else fc[1][-1]
        bal = mask & (pred < 0.998 * threshold)

        sets_out[name] = {
            "scans": len(items),
            "physical_sweep_rate_V_per_s": 2.50 if bare else 0.50,
            "scores": scores_d,
            "SET_step_halving_max_decade": {
                "v49": v49_res["SET"][name]["SET_step_halving_max_decade"]["v49"],
                "v50": float(np.max(np.abs(np.log10(pred[mask] / fine[mask])))),
            },
            "SET_max_voltage_balance_V": float(np.max(np.abs((vh + mdl.rc * pred + v1t - v)[bal]))),
            "SET_return_0p25V_readback": {
                "measured_median_uA": float(np.median(ret_meas_025) * 1e6),
                "v49_prediction_median_uA": v49_res["SET"][name]["SET_return_0p25V_readback"]["v49_prediction_median_uA"],
                "v50_prediction_median_uA": float(np.median(ret_pred_025) * 1e6),
                "v49_RMSE_decade": v49_res["SET"][name]["SET_return_0p25V_readback"]["v49_RMSE_decade"],
                "v50_RMSE_decade": rmse(ret_pred_025, ret_meas_025, np.ones(len(pred), dtype=bool)),
            },
        }
        if bare:
            m_idx_c = [joint.clamp_indices(v, c, 1.0e-3) for c in obs]
            p_idx_c = [joint.clamp_indices(v, c, 1.0e-3) for c in pred]
            pairs = [(v[x], v[y]) for x, y in zip(m_idx_c, p_idx_c) if y is not None]
            sets_out[name]["clamp_mae_V"] = {
                "v49": v49_res["SET"]["1M"]["clamp_mae_V"],
                "v50": float(np.mean([abs(x - y) for x, y in pairs])),
            }
        if name in ("1M", "0.9", "1.1", "1.4"):
            raw_uncl = np.stack([row.masks["use_unclamped"] for _, row, _ in items])
            pred49 = mdl49.simulate_set(
                v,
                mdl49.invert_read_to_g0(0.50, raw_r, fc, lam=float(mdl49.prior_lambda(peak))),
                None if bare else nmos,
                gate,
                peak,
                step=0.0125,
                iterations=25,
                v_anchor_outward=0.50,
            )[0]
            disp_m = (mask | (out & (v >= 2.4))) if bare else (mask | ((~out) & raw_uncl & (v >= 0.10)))
            set_plot_data[name] = (v, obs, disp_m, pred49, pred, g0)

    for cohort_index, name in enumerate(test_set):
        bare = name == "1M"
        gate = None if bare else float(name)
        fc = None if bare else fwd_1t(gate)
        rc_c = None if bare else rev_1t(gate)
        if bare:
            sr, rr = bs[14:], br[14:]
            v_sw_ret = 2.50
        else:
            sheet = round((gate - 0.9) * 10) + 5
            sr, rr = iv41_cohorts[gate]["SET"], iv41_cohorts[gate]["RESET"]
            meta = {str(r[4]): r for r in idx["curves"][1:] if r[13] == idx["names"][sheet - 1]}
            assert [suffix(meta[r.label]) for r in sr] == [suffix(meta[r.label]) for r in rr]
            cut = int(0.7 * len(sr)) if gate <= 1.3 else 0
            sr, rr = sr[cut:], rr[cut:]
            v_sw_ret = 0.50

        rv = rr[0].voltage
        ap_rv = int(np.argmax(np.abs(rv)))
        out_rv = np.arange(len(rv)) <= ap_rv
        robs = np.abs(np.stack([r.current for r in rr]))
        rmask = np.stack([r.masks["use_unclamped"] for r in rr])
        read_025 = np.array([read_i_at(s.voltage, s.current, 0.25, "return") for s in sr])

        entry_meas = mdl.relax_from_read_to_zero(
            mdl.invert_read_to_g0(0.25, read_025, fc, lam=1.0),
            0.25,
            fwd_1t=fc,
            rev_1t=rc_c,
            step=0.012,
            sweep_rate_v_per_s=v_sw_ret,
        )
        anchored = mdl.simulate_reset(rv, entry_meas, rc_c, fwd_1t_curve=fc, step=RESET_STEP_V, g_hrs_floor=None)[0]
        refined_r = mdl.simulate_reset(rv, entry_meas, rc_c, fwd_1t_curve=fc, step=RESET_STEP_V / 2, g_hrs_floor=None)[0]
        rst_step_meas_max = float(np.max(np.abs(np.log10(anchored[rmask] / refined_r[rmask]))))

        entry_meas_zr = mdl50_zr.relax_from_read_to_zero(
            mdl50_zr.invert_read_to_g0(0.25, read_025, fc, lam=1.0),
            0.25,
            fwd_1t=fc,
            rev_1t=rc_c,
            step=0.012,
            sweep_rate_v_per_s=v_sw_ret,
        )
        anchored_zr = mdl50_zr.simulate_reset(rv, entry_meas_zr, rc_c, fwd_1t_curve=fc, step=RESET_STEP_V, g_hrs_floor=None)[0]

        m_idx = np.asarray([i for i, s in enumerate(sr) if s.label in sim_end_states[name]], dtype=int)
        obs_m, mask_m, anc_m, anc_zr_m = robs[m_idx], rmask[m_idx], anchored[m_idx], anchored_zr[m_idx]
        entry_pred = np.array([sim_end_states[name][sr[i].label] for i in m_idx])
        base_pred = np.array([sim_base_states[name][sr[i].label] for i in m_idx])
        lam_pred = np.array([sim_lam_states[name][sr[i].label] for i in m_idx])
        cascade = mdl.simulate_reset(
            rv, entry_pred, rc_c, fwd_1t_curve=fc, step=RESET_STEP_V, g_hrs_floor=base_pred, lam0_entry=lam_pred
        )[0]
        cascade_fine = mdl.simulate_reset(
            rv, entry_pred, rc_c, fwd_1t_curve=fc, step=RESET_STEP_V / 2, g_hrs_floor=base_pred, lam0_entry=lam_pred
        )[0]
        rst_step_auto_max = float(np.max(np.abs(np.log10(cascade[mask_m] / cascade_fine[mask_m]))))

        ep_zr = np.array([zr_end_states[name][sr[i].label] for i in m_idx])
        bp_zr = np.array([zr_base_states[name][sr[i].label] for i in m_idx])
        lp_zr = np.array([zr_lam_states[name][sr[i].label] for i in m_idx])
        cascade_zr = mdl50_zr.simulate_reset(
            rv, ep_zr, rc_c, fwd_1t_curve=fc, step=RESET_STEP_V, g_hrs_floor=bp_zr, lam0_entry=lp_zr
        )[0]

        g_med0 = np.array([float(np.median(entry_pred))])
        b_med0 = np.array([float(np.median(base_pred))])
        l_med0 = np.array([float(np.median(lam_pred))])
        r_p_v50, dec_p = mdl.dlnG_dt(+1.0e-5, g_med0, l_med0, fc, rc_c, g_hrs_floor=b_med0)
        r_m_v50, _ = mdl.dlnG_dt(-1.0e-5, g_med0, l_med0, fc, rc_c, g_hrs_floor=b_med0)
        zero_bias_audit[name] = {
            "v49_abs_slope_discontinuity_per_V": v49_res["zero_bias_continuity_audit"][name]["v49_abs_slope_discontinuity_per_V"],
            "v50_dlnG_dt_0plus_per_s": float(r_p_v50[0]),
            "v50_dlnG_dt_0minus_per_s": float(r_m_v50[0]),
            "v50_abs_rate_discontinuity_per_s": float(abs(r_p_v50[0] - r_m_v50[0])),
            "v50_healed_lambda_at_0V": float(l_med0[0]),
            "v50_mechanisms_at_0V_per_s": {k: float(val[0]) for k, val in dec_p.items()},
        }

        if not bare:
            merged_rst_meas_sq += float(np.sum(np.log10(anc_m[mask_m] / obs_m[mask_m]) ** 2))
            merged_rst_pred_sq += float(np.sum(np.log10(cascade[mask_m] / obs_m[mask_m]) ** 2))
            merged_rst_zr_meas_sq += float(np.sum(np.log10(anc_zr_m[mask_m] / obs_m[mask_m]) ** 2))
            merged_rst_zr_pred_sq += float(np.sum(np.log10(cascade_zr[mask_m] / obs_m[mask_m]) ** 2))
            merged_rst_pts += int(mask_m.sum())

        v_s_tmp = sr[0].voltage
        raw_r_tmp = np.array([read_i_at(sr[i].voltage, sr[i].current, 0.50, "outward") for i in m_idx])
        pk_tmp = 2.5 if bare else 1.5
        g0_49 = mdl49.invert_read_to_g0(0.50, raw_r_tmp, fc, lam=float(mdl49.prior_lambda(pk_tmp)))
        g_end49 = mdl49.simulate_set(
            v_s_tmp, g0_49, None if bare else nmos, gate, pk_tmp, step=0.0125, iterations=25, v_anchor_outward=0.50
        )[3]
        casc49 = mdl49.simulate_reset(
            rv, g_end49, rc_c, fwd_1t_curve=fc, step=0.012, g_hrs_floor=0.90 * g0_49, lam0_entry=mdl49.last_set_end_lambda
        )[0]

        casc48 = None
        if bare:
            g0_48 = mdl48.invert_read_to_g0(0.50, raw_r_tmp, None, lam=float(mdl48.prior_lambda(pk_tmp)))
            g_end48 = mdl48.simulate_set(v_s_tmp, g0_48, None, None, pk_tmp, step=0.0125, iterations=25, v_anchor_outward=0.50)[3]
            casc48 = mdl48.simulate_reset(
                rv, g_end48, None, step=0.012, g_hrs_floor=0.90 * g0_48, lam0_entry=mdl48.last_set_end_lambda
            )[0]
            for vt_chk in (0.4, 0.6, 0.8, 1.0, 1.2, 1.5, 1.8):
                k_vt = int(np.argmin(np.abs(np.abs(rv[: ap_rv + 1]) - vt_chk)))
                bare_1m_taper_profile[f"{vt_chk:.1f}V"] = {
                    "measured_median_uA": float(np.median(obs_m[:, k_vt]) * 1e6),
                    "v48_median_uA": float(np.median(np.abs(casc48[:, k_vt])) * 1e6),
                    "v49_median_uA": float(np.median(np.abs(casc49[:, k_vt])) * 1e6),
                    "v50_zero_refit_median_uA": float(np.median(np.abs(cascade_zr[:, k_vt])) * 1e6),
                    "v50_median_uA": float(np.median(np.abs(cascade[:, k_vt])) * 1e6),
                }

        resets_out[name] = {
            "n_paired": int(len(m_idx)),
            "points": int(mask_m.sum()),
            "physical_sweep_rate_V_per_s": 1.25 if bare else 0.50,
            "RESET_step_halving_max_decade": {
                "v48": v48_res["RESET"][name]["RESET_step_halving_max_decade"]["v48"],
                "v49": max(
                    v49_res["RESET"][name]["RESET_step_halving_max_decade"]["v49"],
                    v49_res["RESET"][name]["RESET_step_halving_max_decade"]["v49_auto_set_to_reset"],
                ),
                "v50_meas_start": rst_step_meas_max,
                "v50_auto_set_to_reset": rst_step_auto_max,
            },
            "measured_SET_return_RMSE": {
                "v47": v47_res["RESET"][name]["measured_SET_return_RMSE"]["v47"],
                "v48": v48_res["RESET"][name]["measured_SET_return_RMSE"]["v48"],
                "v49": v49_res["RESET"][name]["measured_SET_return_RMSE"]["v49"],
                "v50_zero_refit": rmse(anc_zr_m, obs_m, mask_m),
                "v50": rmse(anc_m, obs_m, mask_m),
            },
            "predicted_SET_end_RMSE": {
                "v47": v47_res["RESET"][name]["predicted_SET_end_RMSE"]["v47"],
                "v48": v48_res["RESET"][name]["predicted_SET_end_RMSE"]["v48"],
                "v49": v49_res["RESET"][name]["predicted_SET_end_RMSE"]["v49"],
                "v50_zero_refit": rmse(cascade_zr, obs_m, mask_m),
                "v50": rmse(cascade, obs_m, mask_m),
            },
            "predicted_SET_end_outward_RMSE": {
                "v48": v48_res["RESET"][name]["predicted_SET_end_outward_RMSE"]["v48"],
                "v49": v49_res["RESET"][name]["predicted_SET_end_outward_RMSE"]["v49"],
                "v50_zero_refit": rmse(cascade_zr, obs_m, mask_m & out_rv),
                "v50": rmse(cascade, obs_m, mask_m & out_rv),
            },
            "predicted_SET_end_return_RMSE": {
                "v48": v48_res["RESET"][name]["predicted_SET_end_return_RMSE"]["v48"],
                "v49": v49_res["RESET"][name]["predicted_SET_end_return_RMSE"]["v49"],
                "v50_zero_refit": rmse(cascade_zr, obs_m, mask_m & ~out_rv),
                "v50": rmse(cascade, obs_m, mask_m & ~out_rv),
            },
            "entry_G_uS_median": {
                "measured_SET_return": float(np.median(entry_meas[m_idx]) * 1e6),
                "v49_predicted_SET_end": v49_res["RESET"][name]["entry_G_uS_median"]["v49_predicted_SET_end"],
                "v50_predicted_SET_end": float(np.median(entry_pred) * 1e6),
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
                seed=20261207 + cohort_index,
            )
            rst_plot_data[name] = (rv, obs_m, mask_m, anc_m, casc48, casc49, cascade, mc_g)

    # Zero-shot IV41 5.0 V Bridge (10 mV/pt -> 0.50 V/s)
    meta5 = {str(r[4]): r for r in idx["curves"][1:] if r[13] == idx["names"][11]}
    with np.load(CACHE_DIR / "s12.npz") as f5:
        tr5 = [f5[k][:, 1:] for k in sorted(f5.files, key=int) if meta5[k][6] == "正"]
    v5, obs5 = tr5[0][:, 0], np.abs(np.stack([t[:, 1] for t in tr5]))
    st5 = np.array([read_i_at(v5, row, 0.50, "outward") for row in obs5])
    g0_5 = mdl.invert_read_to_g0(0.50, st5, fwd_1t(5.0), lam=float(mdl.prior_lambda(3.0)))
    pr5 = mdl.simulate_set(v5, g0_5, nmos, 5.0, 3.0, step=0.015, iterations=25, v_anchor_outward=0.50)[0]
    fn5 = mdl.simulate_set(v5, g0_5, nmos, 5.0, 3.0, step=0.0075, iterations=25, v_anchor_outward=0.50)[0]
    g0_5_zr = mdl50_zr.invert_read_to_g0(0.50, st5, fwd_1t(5.0), lam=float(mdl50_zr.prior_lambda(3.0)))
    pr5_zr = mdl50_zr.simulate_set(v5, g0_5_zr, nmos, 5.0, 3.0, step=0.015, iterations=25, v_anchor_outward=0.50)[0]
    out5 = np.arange(v5.size) <= v5.argmax()
    mo5 = out5 & (v5 > 0.55) & (obs5 < 0.72e-3)
    mr5 = np.broadcast_to(~out5 & (v5 >= 0.15), obs5.shape)
    bridge_5v = {
        "scans": len(tr5),
        "physical_sweep_rate_V_per_s": 0.50,
        "outward_RMSE": {
            "v47": v47_res["IV41_5V"]["outward_RMSE"]["v47"],
            "v48": v48_res["IV41_5V"]["outward_RMSE"]["v48"],
            "v49": v49_res["IV41_5V"]["outward_RMSE"]["v49"],
            "v50_zero_refit": rmse(pr5_zr, obs5, mo5),
            "v50": rmse(pr5, obs5, mo5),
        },
        "return_RMSE": {
            "v47": v47_res["IV41_5V"]["return_RMSE"]["v47"],
            "v48": v48_res["IV41_5V"]["return_RMSE"]["v48"],
            "v49": v49_res["IV41_5V"]["return_RMSE"]["v49"],
            "v50_zero_refit": rmse(pr5_zr, obs5, mr5),
            "v50": rmse(pr5, obs5, mr5),
        },
        "step_halving_outward_decade": float(np.max(np.abs(np.log10(pr5[mo5] / fn5[mo5])))),
        "step_halving_return_decade": float(np.max(np.abs(np.log10(pr5[mr5] / fn5[mr5])))),
    }

    print("[4/6] Running zero-shot time-domain (20 mV/pt -> 1.00 V/s) replay across all 15 array groups...", flush=True)
    fc_1p1, rc_1p1 = fwd_1t(1.1), rev_1t(1.1)
    cross_records = {}
    cross_plot_cache = {}
    c2c_cov_rst, c2c_bw_err = [], []
    hier_cov_rst, hier_cov_loop, hier_bw_err = [], [], []

    for idx_sh, sheet in enumerate(range(14, 29)):
        coh, _ = iv.load_cohort(idx, CACHE_DIR, sheet, 1.1)
        lab = idx["names"][sheet - 1].split("_", 1)[1]
        s_rows, r_rows = coh["SET"], coh["RESET"]
        n_pair = min(len(s_rows), len(r_rows))
        v_s, v_r = s_rows[0].voltage, r_rows[0].voltage
        rev_pk = float(np.max(np.abs(v_r)))

        init_all = np.array([read_i_at(r.voltage, r.current, 0.50, "outward") for r in s_rows])
        g0_50_all = mdl.invert_read_to_g0(0.50, init_all, fc_1p1, lam=float(mdl.prior_lambda(rev_pk)))
        ps50_all, _, _, _, _, _ = mdl.simulate_set(
            v_s, g0_50_all, nmos, 1.1, rev_pk, step=0.0125, iterations=25, v_anchor_outward=0.50
        )
        g0_zr_all = mdl50_zr.invert_read_to_g0(0.50, init_all, fc_1p1, lam=float(mdl50_zr.prior_lambda(rev_pk)))
        pszr_all, _, _, _, _, _ = mdl50_zr.simulate_set(
            v_s, g0_zr_all, nmos, 1.1, rev_pk, step=0.0125, iterations=25, v_anchor_outward=0.50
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
        cur_lp50, _, _, _, _ = mdl.integrate_waveform(
            v_loop_c, g0_50_all[:n_pair], fc_1p1, rc_1p1, v_reset_prev=rev_pk, step=0.0125
        )
        ps50_p = np.abs(cur_lp50[:, : len(v_s)])
        pr50_p = np.abs(np.c_[cur_lp50[:, len(v_s) - 1], cur_lp50[:, len(v_s) :]])

        cur_lpzr, _, _, _, _ = mdl50_zr.integrate_waveform(
            v_loop_c, g0_zr_all[:n_pair], fc_1p1, rc_1p1, v_reset_prev=rev_pk, step=0.0125
        )
        pszr_p = np.abs(cur_lpzr[:, : len(v_s)])
        przr_p = np.abs(np.c_[cur_lpzr[:, len(v_s) - 1], cur_lpzr[:, len(v_s) :]])

        i_apex_med = float(np.median(meas_s_p[:, ap_vs]))
        dv_th_cell = mdl.fit_cell_gate_offset(i_apex_med, nmos, 1.1, v_apex=float(v_s.max()))
        fc_cell = fwd_1t(1.1, offset_v=NMOS_GATE_OFFSET_V + dv_th_cell)
        rc_cell = rev_1t(float(np.clip(1.1 + dv_th_cell, 0.85, 1.55)))
        g0_50_cal = mdl.invert_read_to_g0(0.50, init_p, fc_cell, lam=float(mdl.prior_lambda(rev_pk)))
        cur_lp50_cal, _, _, _, _ = mdl.integrate_waveform(
            v_loop_c, g0_50_cal, fc_cell, rc_cell, v_reset_prev=rev_pk, step=0.0125
        )
        ps50_cal = np.abs(cur_lp50_cal[:, : len(v_s)])
        pr50_cal = np.abs(np.c_[cur_lp50_cal[:, len(v_s) - 1], cur_lp50_cal[:, len(v_s) :]])

        mc_c2c = var_wrapper.simulate_ensemble_loop(
            v_s,
            v_r,
            g0_50_all[:n_pair],
            nmos,
            1.1,
            rev_1t_fn=rev_1t,
            v_reset_prev=rev_pk,
            n_mc=64,
            include_d2d=False,
            seed=20261207 + idx_sh,
        )
        mc_hier = var_wrapper.simulate_ensemble_loop(
            v_s,
            v_r,
            g0_50_all[:n_pair],
            nmos,
            1.1,
            rev_1t_fn=rev_1t,
            v_reset_prev=rev_pk,
            n_mc=64,
            include_d2d=True,
            seed=20261307 + idx_sh,
        )

        mr_q15, mr_q85 = np.quantile(meas_r_p, [0.15, 0.85], axis=0)
        v_mid_m = np.abs(v_r) >= 0.20
        bw_meas = float(np.median(np.log10(np.maximum(mr_q85[v_mid_m], 1e-18) / np.maximum(mr_q15[v_mid_m], 1e-18))))
        bw_c2c = float(np.median(np.log10(np.maximum(mc_c2c["rst_p85"][v_mid_m], 1e-18) / np.maximum(mc_c2c["rst_p15"][v_mid_m], 1e-18))))
        bw_hier = float(np.median(np.log10(np.maximum(mc_hier["rst_p85"][v_mid_m], 1e-18) / np.maximum(mc_hier["rst_p15"][v_mid_m], 1e-18))))

        in_r_c2c = (meas_r_p >= mc_c2c["rst_p15"][None, :]) & (meas_r_p <= mc_c2c["rst_p85"][None, :])
        cov_r_c2c = float(np.mean(in_r_c2c[msk_r_loop]))

        in_r_h = (meas_r_p >= mc_hier["rst_p15"][None, :]) & (meas_r_p <= mc_hier["rst_p85"][None, :])
        in_s_h = (meas_s_p >= mc_hier["set_p15"][None, :] * 0.85) & (meas_s_p <= mc_hier["set_p85"][None, :] * 1.15)
        cov_r_h = float(np.mean(in_r_h[msk_r_loop]))
        cov_lp_h = float((in_s_h[msk_s_loop].sum() + in_r_h[msk_r_loop].sum()) / (msk_s_loop.sum() + msk_r_loop.sum()))

        c2c_cov_rst.append(cov_r_c2c)
        c2c_bw_err.append(abs(bw_c2c - bw_meas))
        hier_cov_rst.append(cov_r_h)
        hier_cov_loop.append(cov_lp_h)
        hier_bw_err.append(abs(bw_hier - bw_meas))

        def _loop_rmse(ps_x, pr_x):
            sq_s = float(np.sum(np.log10(np.maximum(ps_x[msk_s_loop], 1e-18) / np.maximum(meas_s_p[msk_s_loop], 1e-18)) ** 2))
            sq_r = float(np.sum(np.log10(np.maximum(pr_x[msk_r_loop], 1e-18) / np.maximum(meas_r_p[msk_r_loop], 1e-18)) ** 2))
            return float(np.sqrt((sq_s + sq_r) / (msk_s_loop.sum() + msk_r_loop.sum())))

        prev49 = v49_res["cross_cell_15_groups"][lab]
        cross_records[lab] = {
            "scans": len(s_rows),
            "paired_loops": n_pair,
            "physical_sweep_rate_V_per_s": 1.00,
            "v_reset_peak_V": -rev_pk,
            "cell_I_sat_5V_median_uA": i_apex_med * 1e6,
            "cell_fitted_Delta_Vth_mV": dv_th_cell * 1e3,
            "SET_all_rmse": {
                "v48_zero_shot": prev49["SET_all_rmse"]["v48_zero_shot"],
                "v49_zero_shot": prev49["SET_all_rmse"]["v49_zero_shot"],
                "v50_zero_refit": rmse(pszr_all, meas_s_all, msk_s_gt055),
                "v50_zero_shot": rmse(ps50_all, meas_s_all, msk_s_gt055),
                "v50_1t_calibrated_task": rmse(ps50_cal, meas_s_p, msk_s_gt055[:n_pair]),
            },
            "RESET_all_rmse": {
                "oracle_single_curve_floor": prev49["RESET_all_rmse"]["oracle_single_curve_floor"],
                "v48_zero_shot": prev49["RESET_all_rmse"]["v48_zero_shot"],
                "v49_zero_shot": prev49["RESET_all_rmse"]["v49_zero_shot"],
                "v49_zero_shot_outward": prev49["RESET_all_rmse"]["v49_zero_shot_outward"],
                "v50_zero_refit": rmse(przr_p, meas_r_p, msk_r_loop),
                "v50_zero_shot": rmse(pr50_p, meas_r_p, msk_r_loop),
                "v50_zero_shot_outward": rmse(pr50_p, meas_r_p, msk_r_loop & out_vr),
                "v50_zero_shot_return": rmse(pr50_p, meas_r_p, msk_r_loop & ~out_vr),
                "v50_1t_calibrated_task": rmse(pr50_cal, meas_r_p, msk_r_loop),
            },
            "full_loop_rmse": {
                "v48_zero_shot": prev49["full_loop_rmse"]["v48_zero_shot"],
                "v49_zero_shot": prev49["full_loop_rmse"]["v49_zero_shot"],
                "v50_zero_refit": _loop_rmse(pszr_p, przr_p),
                "v50_zero_shot": _loop_rmse(ps50_p, pr50_p),
                "v50_1t_calibrated_task": _loop_rmse(ps50_cal, pr50_cal),
            },
            "hierarchical_variability_task": {
                "n_mc": 64,
                "poisson_c2c_factor": mc_c2c["poisson_c2c_factor"],
                "defect_pinning_factor": mc_c2c["defect_pinning_factor"],
                "effective_c2c_factor": mc_c2c["effective_c2c_factor"],
                "measured_RESET_p15_p85_width_decade": bw_meas,
                "v49_single_cell_poisson_c2c_width_decade": prev49["hierarchical_variability_task"]["v49_single_cell_poisson_c2c_width_decade"],
                "v50_single_cell_poisson_c2c_width_decade": bw_c2c,
                "v50_zero_shot_d2d_c2c_width_decade": bw_hier,
                "v50_single_cell_c2c_coverage_pct": cov_r_c2c * 100.0,
                "v50_zero_shot_d2d_c2c_RESET_coverage_pct": cov_r_h * 100.0,
                "v50_zero_shot_d2d_c2c_full_loop_coverage_pct": cov_lp_h * 100.0,
            },
        }
        if lab in ("222", "333", "422", "111", "322", "阵列_311"):
            g0_49_p = mdl49.invert_read_to_g0(0.50, init_p, fc_1p1, lam=float(mdl49.prior_lambda(rev_pk)))
            cur_lp49_p = mdl49.integrate_waveform(v_loop_c, g0_49_p, fc_1p1, rc_1p1, v_reset_prev=rev_pk, step=0.0125)[0]
            ps49_p = np.abs(cur_lp49_p[:, : len(v_s)])
            pr49_p = np.abs(np.c_[cur_lp49_p[:, len(v_s) - 1], cur_lp49_p[:, len(v_s) :]])
            cross_plot_cache[lab] = (v_s, v_r, meas_s_p, meas_r_p, ps49_p, pr49_p, ps50_p, pr50_p, ps50_cal, pr50_cal, mc_c2c, mc_hier)

    # Sweep-rate & pulse-hold physical predictions unlocked by v5.0 (Vg = 1.1 V, starting from deep post-RESET HRS)
    v_sweep_demo = np.r_[
        np.linspace(0.0, 5.0, 501),
        np.linspace(4.99, 0.0, 500),
        np.linspace(-0.01, -1.5, 150),
        np.linspace(-1.49, 0.0, 149),
    ]
    g0_demo = np.array([2.5e-9])
    fc_11_demo, rc_11_demo = fwd_1t(1.1), rev_1t(1.1)
    sweep_rate_predictions = {}
    sweep_rate_curves = {}
    for rate_vs in (0.10, 0.50, 1.00, 2.50):
        c_sr, _, _, g_sr, _ = mdl.integrate_waveform(
            v_sweep_demo, g0_demo, fc_11_demo, rc_11_demo, v_reset_prev=1.7, step=0.0125, sweep_rate_v_per_s=rate_vs
        )
        v_out_sr = v_sweep_demo[:501]
        i_out_sr = np.abs(c_sr[0, :501])
        v_on_5ua = float(np.interp(np.log10(5.0e-6), np.maximum.accumulate(np.log10(np.maximum(i_out_sr, 1e-15))), v_out_sr))
        sweep_rate_predictions[f"{rate_vs:.2f}_V_per_s"] = {
            "total_cycle_duration_s": round(float(mdl.last_time_wave[-1]), 3),
            "V_SET_at_5uA_V": round(v_on_5ua, 4),
            "G_LRS_at_0V_after_SET_uS": round(float(g_sr[0, 1000]) * 1e6, 4),
            "G_HRS_at_0V_after_RESET_nS": round(float(g_sr[0, -1]) * 1e9, 4),
        }
        sweep_rate_curves[rate_vs] = (np.abs(c_sr[0]), g_sr[0])

    print("[5/6] Rendering B1500A timing provenance, v4.9 vs v5.0 comparison & sweep-rate figures...", flush=True)

    # Figure 0: 3-Panel B1500A Timing Provenance + Cross-Cohort RESET Upgrade + Sweep-Rate Predictions
    fig0, axes0 = plt.subplots(1, 3, figsize=(15.2, 4.85), layout="constrained")
    t_cursor = 0.0
    for idx_tr, (stitle, rtime_str, dprev, v_tr, _) in enumerate(raw_timing_traces):
        t_seg = t_cursor + np.arange(len(v_tr)) * DT_B1500A_STEP_S
        is_set_tr = stitle.lower().startswith("set")
        col_tr = "#dc2626" if is_set_tr else "#1d4ed8"
        axes0[0].plot(
            t_seg,
            v_tr,
            color=col_tr,
            lw=1.95,
            label=("B1500A set1 (202点, ΔV=+12mV)" if idx_tr == 0 else ("B1500A reset1 (202点, ΔV=-7mV)" if idx_tr == 1 else None)),
        )
        axes0[0].axvline(t_seg[-1], color=".65", ls=":", lw=0.9)
        axes0[0].text(
            0.5 * (t_seg[0] + t_seg[-1]),
            1.28 if is_set_tr else -0.83,
            f"{stitle}({idx_tr//2+1})\n{rtime_str.split()[1]}",
            ha="center",
            va="center",
            fontsize=7.1,
            color=col_tr,
            weight="bold",
        )
        next_delta = raw_timing_traces[idx_tr + 1][2] if idx_tr + 1 < len(raw_timing_traces) else None
        t_cursor += float(next_delta) if next_delta is not None else 4.02
    axes0[0].axhline(0.0, color=".35", lw=0.8)
    axes0[0].set_ylim(-0.98, 1.44)
    axes0[0].set_xlabel("重建时间轴 t (s)，按相邻记录时间定位")
    axes0[0].set_ylabel("外加扫描电压 V (V)")
    axes0[0].set_title("① B1500A 带时间戳参考测试 (靶点 4-6-3)\n采用 Δt = 20 ms/点，单条扫描重建为 4.02 s", fontsize=9.8, weight="bold")
    axes0[0].legend(fontsize=7.6, loc="lower right")
    axes0[0].grid(alpha=0.22)

    metric_names = [
        "7档留出\n闭环RESET",
        "7档留出\n实测交接RESET",
        "裸1M留出\n闭环RESET",
        "裸1M留出\n实测交接RESET",
        "15器件零样本\nRESET中位",
        "15器件零样本\nFull-Loop中位",
    ]
    v49_vals = [
        v49_res["merged_headline_metrics"]["seven_gate_1T1M_RESET_from_predicted_SET_end_decade"]["v49_12p"],
        v49_res["merged_headline_metrics"]["seven_gate_1T1M_RESET_from_measured_SET_return_decade"]["v49_12p"],
        v49_res["RESET"]["1M"]["predicted_SET_end_RMSE"]["v49"],
        v49_res["RESET"]["1M"]["measured_SET_return_RMSE"]["v49"],
        v49_res["merged_headline_metrics"]["cross_cell_15_groups_RESET_median_decade"]["v49_zero_shot_median"],
        v49_res["merged_headline_metrics"]["cross_cell_15_groups_FULL_LOOP_median_decade"]["v49_zero_shot_median"],
    ]
    v50_zr_vals = [
        float(np.sqrt(merged_rst_zr_pred_sq / merged_rst_pts)),
        float(np.sqrt(merged_rst_zr_meas_sq / merged_rst_pts)),
        resets_out["1M"]["predicted_SET_end_RMSE"]["v50_zero_refit"],
        resets_out["1M"]["measured_SET_return_RMSE"]["v50_zero_refit"],
        float(np.median([r["RESET_all_rmse"]["v50_zero_refit"] for r in cross_records.values()])),
        float(np.median([r["full_loop_rmse"]["v50_zero_refit"] for r in cross_records.values()])),
    ]
    v50_vals = [
        float(np.sqrt(merged_rst_pred_sq / merged_rst_pts)),
        float(np.sqrt(merged_rst_meas_sq / merged_rst_pts)),
        resets_out["1M"]["predicted_SET_end_RMSE"]["v50"],
        resets_out["1M"]["measured_SET_return_RMSE"]["v50"],
        float(np.median([r["RESET_all_rmse"]["v50_zero_shot"] for r in cross_records.values()])),
        float(np.median([r["full_loop_rmse"]["v50_zero_shot"] for r in cross_records.values()])),
    ]
    xb = np.arange(len(metric_names))
    wb = 0.26
    axes0[1].bar(xb - wb, v49_vals, width=wb, color="#94a3b8", label="v4.9 (电压弧长 ds, 假定等扫速)")
    axes0[1].bar(xb, v50_zr_vals, width=wb, color="#38bdf8", label="v5.0 沿用 v4.9 参数（换算单位）")
    axes0[1].bar(xb + wb, v50_vals, width=wb, color="#0f766e", label="v5.0 训练集重标定 (12参数时间域)")
    for i_b, val_b in enumerate(v50_vals):
        axes0[1].text(xb[i_b] + wb, val_b + 0.02, f"{val_b:.3f}", ha="center", va="bottom", fontsize=6.9, weight="bold", color="#0f766e")
    axes0[1].set_xticks(xb, metric_names, fontsize=7.6)
    axes0[1].set_ylim(0.0, 1.58)
    axes0[1].set_ylabel("对数电流 RMSE (decade, 越低越好)")
    axes0[1].set_title("② RESET 与整圈误差对照\n七档 IV41、裸 1M 和 15 组阵列", fontsize=9.8, weight="bold")
    axes0[1].legend(fontsize=7.3, loc="upper right")
    axes0[1].grid(axis="y", alpha=0.22)

    rate_colors = {0.10: "#0284c7", 0.50: "#0f766e", 1.00: "#d97706", 2.50: "#dc2626"}
    for rate_vs, col_r in rate_colors.items():
        i_sr, _ = sweep_rate_curves[rate_vs]
        pr_info = sweep_rate_predictions[f"{rate_vs:.2f}_V_per_s"]
        von_r = pr_info["V_SET_at_5uA_V"]
        glrs_r = pr_info["G_LRS_at_0V_after_SET_uS"]
        axes0[2].plot(
            v_sweep_demo[1:501],
            i_sr[1:501] * 1e6,
            color=col_r,
            lw=1.85,
            label=f"{rate_vs:.2f} V/s (V_SET={von_r:.4f}V, G_0V={glrs_r:.2f}µS)",
        )
        axes0[2].plot(v_sweep_demo[501:999], i_sr[501:999] * 1e6, color=col_r, ls=":", lw=1.35, alpha=0.82)
        axes0[2].plot(v_sweep_demo[1001:1151], i_sr[1001:1151] * 1e6, color=col_r, ls="--", lw=1.8)
    axes0[2].set_yscale("log")
    axes0[2].set_xlim(-1.58, 5.10)
    axes0[2].set_ylim(3.0e-5, 1.5e2)
    axes0[2].set_xlabel("外加端口电压 V_app (V) [实线 SET去 / 点线 SET回 / 虚线 RESET去]")
    axes0[2].set_ylabel("预测电流 |I| (µA)")
    axes0[2].set_title("③ v5.0 扫速模拟 (1T1M · Vg=1.1 V)\n比较开通阈值和 SET 后零偏电导", fontsize=9.6, weight="bold")
    axes0[2].legend(fontsize=7.0, loc="lower right")
    axes0[2].grid(alpha=0.22)
    fig0.savefig(output_dir / "00_b1500a_timing_and_sweep_rate_physics.png", dpi=200)
    plt.close(fig0)

    # Figure 1: Fan Xiang 3-Panel Cross-Device Full-Loop Comparison (Measured vs v4.9 vs v5.0 + Poisson MC)
    panel_specs = [
        ("222", "阵列_222", "#1f5a8a"),
        ("333", "阵列_333", "#0f766e"),
        ("422", "阵列_422", "#b45309"),
        ("111", "阵列_111 (组111)", "#4338ca"),
        ("322", "阵列_322 (组322)", "#7e22ce"),
        ("阵列_311", "阵列_311", "#be123c"),
    ]
    fig3, axes3 = plt.subplots(1, 3, figsize=(14.0, 4.8), layout="constrained")
    for ax, (lab, disp_title, col_hex) in zip(axes3, panel_specs[:3]):
        vs_p, vr_p, ms_p, mr_p, ps49_x, pr49_x, ps50_x, pr50_x, _, _, _, mc_h = cross_plot_cache[lab]
        ms_med, mr_med = np.median(ms_p, axis=0), np.median(mr_p, axis=0)
        ms_q15, ms_q85 = np.quantile(ms_p, [0.15, 0.85], axis=0)
        mr_q15, mr_q85 = np.quantile(mr_p, [0.15, 0.85], axis=0)
        ap_s, ap_r = int(vs_p.argmax()), int(np.abs(vr_p).argmax())
        for sl_s in (slice(0, ap_s + 1), slice(ap_s, len(vs_p))):
            idx_s = np.arange(len(vs_p))[sl_s]
            idx_s = idx_s[np.abs(vs_p[idx_s]) > 0.015]
            ax.fill_between(vs_p[idx_s], ms_q15[idx_s], ms_q85[idx_s], color=col_hex, alpha=0.14)
            ax.fill_between(vs_p[idx_s], mc_h["set_p15"][idx_s], mc_h["set_p85"][idx_s], facecolor="none", edgecolor="#334155", hatch="///", linewidth=0.6, alpha=0.32)
            ax.plot(vs_p[idx_s], ms_med[idx_s], color=col_hex, lw=2.05)
            ax.plot(vs_p[idx_s], np.median(ps49_x, axis=0)[idx_s], color="#94a3b8", ls=":", lw=1.6)
            ax.plot(vs_p[idx_s], np.median(ps50_x, axis=0)[idx_s], color="#dc2626", ls="--", lw=2.05)
        for sl_r in (slice(0, ap_r + 1), slice(ap_r, len(vr_p))):
            idx_r = np.arange(len(vr_p))[sl_r]
            idx_r = idx_r[np.abs(vr_p[idx_r]) > 0.015]
            ax.fill_between(vr_p[idx_r], mr_q15[idx_r], mr_q85[idx_r], color=col_hex, alpha=0.14)
            ax.fill_between(vr_p[idx_r], mc_h["rst_p15"][idx_r], mc_h["rst_p85"][idx_r], facecolor="none", edgecolor="#334155", hatch="///", linewidth=0.6, alpha=0.32)
            ax.plot(vr_p[idx_r], mr_med[idx_r], color=col_hex, lw=2.05)
            ax.plot(vr_p[idx_r], np.median(pr49_x, axis=0)[idx_r], color="#94a3b8", ls=":", lw=1.6)
            ax.plot(vr_p[idx_r], np.median(pr50_x, axis=0)[idx_r], color="#dc2626", ls="--", lw=2.05)
        rec = cross_records[lab]
        hv = rec["hierarchical_variability_task"]
        ax.set_yscale("log")
        ax.set_ylim(3.0e-11, 1.5e-4)
        ax.set_xlim(-1.85, 5.15)
        ax.set_xlabel("$V_{\\mathrm{app}}$ (V)")
        ax.set_ylabel("$|I|$ (A)")
        ax.set_title(disp_title, fontsize=11.5, weight="bold", color=col_hex)
        ax.text(
            0.96,
            0.06,
            f"全环: v4.9 {rec['full_loop_rmse']['v49_zero_shot']:.3f} → v5.0 {rec['full_loop_rmse']['v50_zero_shot']:.3f} dec\n"
            f"RESET: v4.9 {rec['RESET_all_rmse']['v49_zero_shot']:.3f} → v5.0 {rec['RESET_all_rmse']['v50_zero_shot']:.3f} | 覆盖 {hv['v50_zero_shot_d2d_c2c_full_loop_coverage_pct']:.0f}%",
            transform=ax.transAxes,
            ha="right",
            va="bottom",
            fontsize=7.8,
            bbox={"boxstyle": "round,pad=0.28", "facecolor": "white", "edgecolor": ".82", "alpha": 0.9},
        )
        ax.grid(alpha=0.18)
    h3 = [
        Patch(facecolor="#0f766e", alpha=0.18, label="实测 p15–p85 阴影带"),
        Patch(facecolor="none", edgecolor="#334155", hatch="///", alpha=0.55, label="v5.0 双层泊松 MC 包络"),
        Line2D([], [], color=".15", lw=2.05, label="实测中位曲线"),
        Line2D([], [], color="#94a3b8", ls=":", lw=1.6, label="v4.9 基准 (电压弧长 ds)"),
        Line2D([], [], color="#dc2626", ls="--", lw=2.05, label="v5.0 时间域 (1.00 V/s 零样本)"),
    ]
    fig3.legend(handles=h3, loc="outside upper center", ncol=5, fontsize=8.0, frameon=True, framealpha=0.95)
    fig3.savefig(output_dir / "01_cross_cell_3panel_v49_vs_v50.png", dpi=200)
    plt.close(fig3)

    # Figure 2: Held-out SET comparison (Measured vs v4.9 vs v5.0 + Poisson C2C band)
    fig, axes = plt.subplots(2, 2, figsize=(11.6, 7.6), layout="constrained")
    for ax, key in zip(axes.flat, ["1M", "0.9", "1.1", "1.4"]):
        v, obs, dm, pr49, pr50, _ = set_plot_data[key]
        mc_k = rst_plot_data[key][7]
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
                ax.fill_between(v[cols], mc_k["set_p15"][cols] * 1e6, mc_k["set_p85"][cols] * 1e6, facecolor="none", edgecolor="#475569", hatch="///", alpha=0.30, label="v5.0 Poisson C2C p15–p85")
            ax.plot(v[cols], med, color=".12", ls=ls, lw=1.7, label="Measured out" if outward else "Measured return")
            ax.plot(v[cols], np.nanmedian(np.where(filt, pr49[:, cols], np.nan), axis=0) * 1e6, color="#64748b", ls=":" if outward else "--", lw=1.55, alpha=0.9, label="v4.9 (ds)" if outward else None)
            ax.plot(v[cols], np.nanmedian(np.where(filt, pr50[:, cols], np.nan), axis=0) * 1e6, color="#1d4ed8", ls=ls, lw=1.95, label="v5.0 (dt)" if outward else None)
        if key == "1M":
            t_s = (
                f"Bare 1M SET (2.50 V/s, held-out)\n"
                f"Outward RMSE: v4.9 {sets_out['1M']['scores']['outward']['v49']:.3f} → v5.0 {sets_out['1M']['scores']['outward']['v50']:.3f} dec"
            )
        else:
            r49 = sets_out[key]["scores"]["all_unclamped"]["v49"]
            r50 = sets_out[key]["scores"]["all_unclamped"]["v50"]
            i25_m = sets_out[key]["SET_return_0p25V_readback"]["measured_median_uA"]
            i25_p = sets_out[key]["SET_return_0p25V_readback"]["v50_prediction_median_uA"]
            t_s = f"1T1M · {key} V SET (0.50 V/s) | v4.9 {r49:.3f} → v5.0 {r50:.3f} dec\nI(+0.25V): meas {i25_m:.2f}, v5.0 {i25_p:.2f} µA"
        ax.set(yscale="log", xlabel="Applied SET voltage (V)", ylabel="Current magnitude (µA)")
        ax.set_title(t_s, fontsize=9.6, weight="bold")
        ax.grid(alpha=0.2)
    axes[0, 1].legend(fontsize=7.2, loc="lower right")
    fig.suptitle("Iteration 2026-12-07-01 (v5.0) | Held-out SET sweeps (assumed 20 ms/pt)", weight="bold")
    fig.savefig(output_dir / "02_v50_heldout_full_set.png", dpi=185)
    plt.close(fig)

    # Figure 3: Held-out Closed-Cycle RESET comparison (Measured vs v4.9 vs v5.0 + Poisson C2C p15-p85 band)
    fig, axes = plt.subplots(2, 2, figsize=(11.6, 7.6), layout="constrained")
    for ax, key in zip(axes.flat, ["1M", "0.9", "1.1", "1.4"]):
        rv, robs, rmsk, anc50, _, casc49, casc50, mc_k = rst_plot_data[key]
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
            ax.plot(rv_abs[cols], np.nanmedian(np.where(filt, casc49[:, cols], np.nan), axis=0) * 1e6, color="#64748b", ls=":" if outward else "--", lw=1.6, alpha=0.88)
            ax.plot(rv_abs[cols], np.nanmedian(np.where(filt, anc50[:, cols], np.nan), axis=0) * 1e6, color="#0f766e", ls=ls, lw=1.55)
            ax.plot(rv_abs[cols], np.nanmedian(np.where(filt, casc50[:, cols], np.nan), axis=0) * 1e6, color="#1d4ed8", ls=ls, lw=2.05)
        rm_v = resets_out[key]["measured_SET_return_RMSE"]["v50"]
        rp_v49 = resets_out[key]["predicted_SET_end_RMSE"]["v49"]
        rp_v50 = resets_out[key]["predicted_SET_end_RMSE"]["v50"]
        sh_k = max(
            resets_out[key]["RESET_step_halving_max_decade"]["v50_meas_start"],
            resets_out[key]["RESET_step_halving_max_decade"]["v50_auto_set_to_reset"],
        )
        lbl = "Bare 1M (1.25 V/s)" if key == "1M" else f"1T1M · {key} V (0.50 V/s)"
        ax.set(
            yscale="log",
            xlabel="Applied RESET voltage magnitude (V)",
            ylabel="Current magnitude (µA)",
        )
        ax.set_title(
            f"{lbl} RESET | Auto SET→RESET: v4.9 {rp_v49:.3f} → v5.0 {rp_v50:.3f} dec\nMeas-start: {rm_v:.3f} dec | Step-halving max: {sh_k:.5f} dec",
            fontsize=9.4,
            weight="bold",
        )
        ax.grid(alpha=0.2)
    handles = [
        Patch(facecolor=".85", alpha=0.65, label="Measured p10–p90"),
        Patch(facecolor="none", edgecolor="#1e3a8a", hatch="///", alpha=0.45, label="v5.0 Poisson C2C p15–p85"),
        Line2D([], [], color=".12", lw=1.7, label="Measured median"),
        Line2D([], [], color="#64748b", ls=":", lw=1.6, label="v4.9 SET-end → RESET"),
        Line2D([], [], color="#0f766e", lw=1.55, label="v5.0 Readback → RESET"),
        Line2D([], [], color="#1d4ed8", lw=2.05, label="v5.0 SET-end → RESET"),
    ]
    axes[0, 0].legend(handles=handles, fontsize=7.0, loc="lower left")
    fig.suptitle("Iteration 2026-12-07-01 (v5.0) | Held-out RESET with SET-end or readback initialization", weight="bold")
    fig.savefig(output_dir / "03_v50_heldout_closed_cycle_reset.png", dpi=185)
    plt.close(fig)

    v50_cs = [r["SET_all_rmse"]["v50_zero_shot"] for r in cross_records.values()]
    v50_cs_zr = [r["SET_all_rmse"]["v50_zero_refit"] for r in cross_records.values()]
    v50_cr = [r["RESET_all_rmse"]["v50_zero_shot"] for r in cross_records.values()]
    v50_cr_zr = [r["RESET_all_rmse"]["v50_zero_refit"] for r in cross_records.values()]
    v50_cr_out = [r["RESET_all_rmse"]["v50_zero_shot_outward"] for r in cross_records.values()]
    v50_cl = [r["full_loop_rmse"]["v50_zero_shot"] for r in cross_records.values()]
    v50_cl_zr = [r["full_loop_rmse"]["v50_zero_refit"] for r in cross_records.values()]
    v50_cl_1t = [r["full_loop_rmse"]["v50_1t_calibrated_task"] for r in cross_records.values()]

    max_sh_v50 = max(
        max(
            resets_out[k]["RESET_step_halving_max_decade"]["v50_meas_start"],
            resets_out[k]["RESET_step_halving_max_decade"]["v50_auto_set_to_reset"],
        )
        for k in resets_out
    )

    merged_summary = {
        "seven_gate_1T1M_SET_all_unclamped_decade": {
            "points": merged_set_pts,
            "v47_12p": v47_res["merged_headline_metrics"]["seven_gate_1T1M_SET_all_unclamped_decade"]["v47_12p"],
            "v48_12p": v48_res["merged_headline_metrics"]["seven_gate_1T1M_SET_all_unclamped_decade"]["v48_12p"],
            "v49_12p": v49_res["merged_headline_metrics"]["seven_gate_1T1M_SET_all_unclamped_decade"]["v49_12p"],
            "v50_zero_refit_12p": float(np.sqrt(merged_set_zr_sq / merged_set_pts)),
            "v50_12p": float(np.sqrt(merged_set_sq / merged_set_pts)),
        },
        "seven_gate_1T1M_RESET_from_measured_SET_return_decade": {
            "points": merged_rst_pts,
            "v47_12p": v47_res["merged_headline_metrics"]["seven_gate_1T1M_RESET_from_measured_SET_return_decade"]["v47_12p"],
            "v48_12p": v48_res["merged_headline_metrics"]["seven_gate_1T1M_RESET_from_measured_SET_return_decade"]["v48_12p"],
            "v49_12p": v49_res["merged_headline_metrics"]["seven_gate_1T1M_RESET_from_measured_SET_return_decade"]["v49_12p"],
            "v50_zero_refit_12p": float(np.sqrt(merged_rst_zr_meas_sq / merged_rst_pts)),
            "v50_12p": float(np.sqrt(merged_rst_meas_sq / merged_rst_pts)),
        },
        "seven_gate_1T1M_RESET_from_predicted_SET_end_decade": {
            "points": merged_rst_pts,
            "v47_12p": v47_res["merged_headline_metrics"]["seven_gate_1T1M_RESET_from_predicted_SET_end_decade"]["v47_12p"],
            "v48_12p": v48_res["merged_headline_metrics"]["seven_gate_1T1M_RESET_from_predicted_SET_end_decade"]["v48_12p"],
            "v49_12p": v49_res["merged_headline_metrics"]["seven_gate_1T1M_RESET_from_predicted_SET_end_decade"]["v49_12p"],
            "v50_zero_refit_12p": float(np.sqrt(merged_rst_zr_pred_sq / merged_rst_pts)),
            "v50_12p": float(np.sqrt(merged_rst_pred_sq / merged_rst_pts)),
        },
        "bare_1M_summary": {
            "SET_outward_RMSE_v49": v49_res["SET"]["1M"]["scores"]["outward"]["v49"],
            "SET_outward_RMSE_v50_zero_refit": sets_out["1M"]["scores"]["outward"]["v50_zero_refit"],
            "SET_outward_RMSE_v50": sets_out["1M"]["scores"]["outward"]["v50"],
            "RESET_auto_RMSE_v49": v49_res["RESET"]["1M"]["predicted_SET_end_RMSE"]["v49"],
            "RESET_auto_RMSE_v50_zero_refit": resets_out["1M"]["predicted_SET_end_RMSE"]["v50_zero_refit"],
            "RESET_auto_RMSE_v50": resets_out["1M"]["predicted_SET_end_RMSE"]["v50"],
            "RESET_meas_start_RMSE_v49": v49_res["RESET"]["1M"]["measured_SET_return_RMSE"]["v49"],
            "RESET_meas_start_RMSE_v50_zero_refit": resets_out["1M"]["measured_SET_return_RMSE"]["v50_zero_refit"],
            "RESET_meas_start_RMSE_v50": resets_out["1M"]["measured_SET_return_RMSE"]["v50"],
            "outward_current_taper_profile_uA": bare_1m_taper_profile,
        },
        "step_halving_convergence_summary": {
            "worst_cohort_RESET_step_halving_v49_decade": v49_res["merged_headline_metrics"]["fix2_step_halving_convergence_summary"]["worst_cohort_RESET_step_halving_v49_decade"],
            "worst_cohort_RESET_step_halving_v50_decade": max_sh_v50,
            "v50_coarse_step_V": RESET_STEP_V,
            "v50_fine_step_V": RESET_STEP_V / 2,
        },
        "hierarchical_poisson_mc_summary": {
            "v49_single_cell_poisson_c2c_bandwidth_abs_error_median_decade": v49_res["merged_headline_metrics"]["fix3_hierarchical_poisson_mc_summary"]["v49_single_cell_poisson_c2c_bandwidth_abs_error_median_decade"],
            "v50_single_cell_poisson_c2c_bandwidth_abs_error_median_decade": float(np.median(c2c_bw_err)),
            "v50_zero_shot_d2d_c2c_bandwidth_abs_error_median_decade": float(np.median(hier_bw_err)),
            "v50_single_cell_c2c_coverage_median_pct": float(np.median(c2c_cov_rst) * 100.0),
            "v50_zero_shot_d2d_c2c_RESET_coverage_median_pct": float(np.median(hier_cov_rst) * 100.0),
            "v50_zero_shot_d2d_c2c_full_loop_coverage_median_pct": float(np.median(hier_cov_loop) * 100.0),
        },
        "cross_cell_15_groups_SET_median_decade": {
            "v48_zero_shot_median": v48_res["merged_headline_metrics"]["cross_cell_15_groups_SET_median_decade"]["v48_zero_shot_median"],
            "v49_zero_shot_median": v49_res["merged_headline_metrics"]["cross_cell_15_groups_SET_median_decade"]["v49_zero_shot_median"],
            "v50_zero_refit_median": float(np.median(v50_cs_zr)),
            "v50_zero_shot_median": float(np.median(v50_cs)),
        },
        "cross_cell_15_groups_RESET_median_decade": {
            "oracle_single_curve_entropy_floor_median": v49_res["merged_headline_metrics"]["cross_cell_15_groups_RESET_median_decade"]["oracle_single_curve_entropy_floor_median"],
            "v48_zero_shot_median": v48_res["merged_headline_metrics"]["cross_cell_15_groups_RESET_median_decade"]["v48_zero_shot_median"],
            "v49_zero_shot_median": v49_res["merged_headline_metrics"]["cross_cell_15_groups_RESET_median_decade"]["v49_zero_shot_median"],
            "v50_zero_refit_median": float(np.median(v50_cr_zr)),
            "v50_zero_shot_median": float(np.median(v50_cr)),
            "v49_zero_shot_outward_median": v49_res["merged_headline_metrics"]["cross_cell_15_groups_RESET_median_decade"]["v49_zero_shot_outward_median"],
            "v50_zero_shot_outward_median": float(np.median(v50_cr_out)),
        },
        "cross_cell_15_groups_FULL_LOOP_median_decade": {
            "v48_zero_shot_median": v48_res["merged_headline_metrics"]["cross_cell_15_groups_FULL_LOOP_median_decade"]["v48_zero_shot_median"],
            "v49_zero_shot_median": v49_res["merged_headline_metrics"]["cross_cell_15_groups_FULL_LOOP_median_decade"]["v49_zero_shot_median"],
            "v50_zero_refit_median": float(np.median(v50_cl_zr)),
            "v50_zero_shot_median": float(np.median(v50_cl)),
            "v50_1t_calibrated_task_median": float(np.median(v50_cl_1t)),
        },
        "sweep_rate_predictions_1T1M_1p1V": sweep_rate_predictions,
    }

    full_json = {
        "protocol": (
            "12-parameter B1500A-clocked physical time-domain unified compact model UnifiedCompactV50 "
            f"(assumed effective cadence {DT_B1500A_STEP_S} s/point, informed by six record timestamps on target 4-6-3; "
            f"physical Mott-Gurney ionic diffusion ceiling R_RST_DIFF_MAX_PER_S = {R_RST_DIFF_MAX_PER_S} s^-1) "
            "paired with two-level HierarchicalVariabilityV50. Reference target 4-6-3 used strictly for instrument timing "
            "provenance; 12 material parameters calibrated strictly on Bare 1M first 14 cycles + IV41 0.9-1.3 V first 70%."
        ),
        "parameter_count": 12,
        "parameters": mdl.to_dict(),
        "zero_refit_converted_v49_parameters": mdl50_zr.to_dict(),
        "variability_config_task_separated": var_wrapper.config.to_dict(),
        "b1500a_timing_reference": timing_audit,
        "NMOS_fit": asdict(nmos),
        "merged_headline_metrics": merged_summary,
        "zero_bias_continuity_audit": zero_bias_audit,
        "SET": sets_out,
        "RESET": resets_out,
        "IV41_5V": bridge_5v,
        "cross_cell_15_groups": cross_records,
        "provenance_sha256": {
            "iv41_workbook_cached_sha256": (CACHE_DIR / "origin_sha256.txt").read_text(encoding="utf-8").strip(),
            "iv41_cache_index": sha256_file(CACHE_DIR / "index.json"),
            "bare_set_workbook": sha256_file(REPO_ROOT / "1R数据.xlsx"),
            "bare_reset_workbook": sha256_file(REPO_ROOT / "裸RRESET.xlsx"),
            "b1500a_timing_csvs": {r["filename"]: r["sha256"] for r in timing_audit["records"]},
        },
    }
    out_json_path.write_text(json.dumps(full_json, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print("[6/6] Summary:", flush=True)
    print(json.dumps(merged_summary, indent=2, ensure_ascii=False), flush=True)
    print(f"All complete in {time.time() - t0:.1f}s! Saved to {output_dir}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replay", action="store_true", help="Use the frozen checkpoint without refitting")
    parser.add_argument("--timing-csv-dir", type=Path, default=TIMESTAMP_CSV_DIR)
    parser.add_argument("--output-dir", type=Path, default=ITER14_DIR)
    args = parser.parse_args()
    run_all(replay_frozen=args.replay, timing_csv_dir=args.timing_csv_dir, output_dir=args.output_dir)
