"""Calibrate the 12-parameter de-patched UnifiedCompactV60 on the standard 5-gate training split.

Strictly follows the declared zero-leakage protocol (identical to v4.4 / v5.0 and PPT Page 8):
  - Training ONLY: Bare 1M [:14] + IV41 0.9, 1.0, 1.1, 1.2, 1.3 V first 70% ([:70]).
  - Strictly BLIND / HELD-OUT: Bare 1M [14:], IV41 0.9-1.3 V [70:], unseen 1.4 V (101 pairs),
    unseen 1.5 V (101 pairs), unseen Fig. 2c 1.1 V (50 pairs, 1.00 V/s), and ALL 15 array
    devices (2,152 pairs).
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

import numpy as np
from scipy.optimize import minimize

from analysis import refit_iv41 as iv
from analysis import validate_joint_gap_set as joint
from analysis.et_two_channel_model import StandaloneNMOS
from analysis.unified_compact_v44 import NMOS_GATE_OFFSET_V
from analysis.unified_compact_v50 import DT_B1500A_STEP_S
from analysis.unified_compact_v60 import HierarchicalVariabilityV60, UnifiedCompactV60
from vulcan2d import validate_shared_device as shared
from vulcan2d.transistor import load_reverse_lookup

ITER15_DIR = REPO_ROOT / "docs/model-exploration/iterations/2026-12-09-01-去补丁化统一第一性原理紧凑模型v6.0"
ITER15_JSON = ITER15_DIR / "iteration_2026_12_09_01_results.json"

# Physical interior bounds matching UnifiedCompactV60 (12 shared material parameters)
BOUNDS_RAW = [
    (20.0, 160.0),      # R_contact_ohm
    (4.5, 11.5),        # beta0_per_V
    (0.65, 2.2),        # beta_fil_per_V
    (1.2e-9, 2.2e-8),   # G_cap_S
    (1.2, 3.6),         # p_vrst_exp
    (1.15, 2.15),       # v_crit_set_V
    (6.0, 26.0),        # s_set_per_V
    (0.35, 1.05),       # v_crit_rst_V
    (2.2, 9.0),         # s_rst_per_V
    (1.2e5, 4.5e6),     # R_th0_K_per_W
    (1.5e-7, 6.0e-5),   # G_consolidate_S
    (0.6, 25.0),        # k_ret_relax_per_s
]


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


def rmse_log(pred: np.ndarray, meas: np.ndarray, mask: np.ndarray) -> float:
    r = np.maximum(np.abs(pred[mask]), 1.0e-18) / np.maximum(np.abs(meas[mask]), 1.0e-18)
    return float(np.sqrt(np.mean(np.log10(r) ** 2)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workbook", type=str, required=True)
    ap.add_argument("--cache-dir", type=Path, default=Path("/tmp/vulcan_iv41_cache"))
    ap.add_argument("--out-json", type=Path, default=Path("/tmp/v60_5gate_fit.json"))
    args = ap.parse_args()

    t0 = time.time()
    print("[1/3] Loading strictly training-only splits: Bare 1M [:14] + IV41 0.9-1.3 V [:70]...", flush=True)
    idx_wb = iv.origin_cache(Path(args.workbook), args.cache_dir)
    groups, circuits = shared.load_groups()
    prior_beta = json.loads((REPO_ROOT / "docs/model-exploration/evidence/single_gap_series_set.json").read_text())["fit"]["beta_per_V"]

    nmos = StandaloneNMOS.fit_fig2b(REPO_ROOT / "vulcan2d/data/fig2b_transistor_lookup.json")
    rev_lookup = load_reverse_lookup()
    vd = np.linspace(0.0, 2.0, 201)
    fwd_1t = lambda g: nmos.monotone_table(g, scale=1.0, offset_v=NMOS_GATE_OFFSET_V, vmax=6.0)
    rev_1t = lambda g: (vd, np.array([rev_lookup.current(float(v), float(g)) for v in vd]))

    # Build 6x-subsampled exact-time waveforms for fast optimization (~0.4s per full 6-cohort eval!)
    def subsample_idx(v_arr: np.ndarray, stride: int) -> np.ndarray:
        ap = int(np.argmax(np.abs(v_arr)))
        idx_a = np.unique(np.r_[0, np.arange(0, ap + 1, stride), ap])
        idx_b = np.unique(np.r_[ap, np.arange(ap, len(v_arr), stride), len(v_arr) - 1])
        return np.r_[idx_a, idx_b[1:]]

    # Bare 1M training [:14]
    bs_tr, br_tr = groups[("1M", None, "SET")][:14], groups[("1M", None, "RESET")][:14]
    items_1m, _ = joint.bare_items(bs_tr, prior_beta)
    vs_1m, obs_s_1m, msk_s_1m, ig_1m = joint.observations(items_1m, circuits[("1M", None, "SET")])
    rv_1m = br_tr[0].voltage
    obs_r_1m = np.abs(np.stack([r.current for r in br_tr]))
    med_s_1m = np.median(obs_s_1m, axis=0)
    med_r_1m = np.median(obs_r_1m, axis=0)
    ig_1m_med = np.array([float(np.median(ig_1m))])

    s_idx_1m = subsample_idx(vs_1m, 4)
    r_idx_1m = subsample_idx(rv_1m, 4)
    vs_1m_s, rv_1m_s = vs_1m[s_idx_1m], rv_1m[r_idx_1m]
    v_loop_1m = np.r_[vs_1m_s, -np.abs(rv_1m_s[1:])]
    t_loop_1m = np.r_[s_idx_1m, (len(vs_1m) - 1) + r_idx_1m[1:]] * DT_B1500A_STEP_S
    ms_1m_s = np.all(msk_s_1m, axis=0)[s_idx_1m]
    med_s_1m_s = med_s_1m[s_idx_1m]
    med_r_1m_s = med_r_1m[r_idx_1m]
    apr_1m_s = int(np.argmax(np.abs(rv_1m_s)))
    out_r_1m_s = np.arange(len(rv_1m_s)) <= apr_1m_s

    # IV41 5 training gates: 0.9, 1.0, 1.1, 1.2, 1.3 V (first 70% ONLY!)
    train_gates = (0.9, 1.0, 1.1, 1.2, 1.3)
    gate_data = {}
    for g in train_gates:
        sh = round((g - 0.9) * 10) + 5
        coh, _ = iv.load_cohort(idx_wb, args.cache_dir, sh, g)
        sr, rr = coh["SET"], coh["RESET"]
        nm = min(len(sr), len(rr))
        cut = int(0.7 * nm)
        sr, rr = sr[:cut], rr[:cut]
        vs, vr = sr[0].voltage, rr[0].voltage
        obs_s = np.abs(np.stack([s.current for s in sr]))
        obs_r = np.abs(np.stack([r.current for r in rr]))
        ms_u = np.all(np.stack([s.masks["use_unclamped"] for s in sr]), axis=0) & (vs > 0.55)
        mr_u = np.all(np.stack([r.masks["use_unclamped"] for r in rr]), axis=0) & (np.abs(vr) > 0.05)
        med_s, med_r = np.median(obs_s, axis=0), np.median(obs_r, axis=0)
        i05_med = float(np.median([read_i_at(s.voltage, s.current, 0.50, "outward") for s in sr]))
        i_rb_med = float(np.median([read_i_at(s.voltage, s.current, 0.25, "return") for s in sr]))

        si = subsample_idx(vs, 8)
        ri = subsample_idx(vr, 4)
        vs_s, vr_s = vs[si], vr[ri]
        v_loop = np.r_[vs_s, -np.abs(vr_s[1:])]
        t_loop = np.r_[si, (len(vs) - 1) + ri[1:]] * DT_B1500A_STEP_S
        apr_s = int(np.argmax(np.abs(vr_s)))
        gate_data[g] = {
            "vs_s": vs_s,
            "vr_s": vr_s,
            "v_loop": v_loop,
            "t_loop": t_loop,
            "n_s": len(vs_s),
            "fc": fwd_1t(g),
            "rc": rev_1t(g),
            "med_s": med_s[si],
            "med_r": med_r[ri],
            "ms_u": ms_u[si],
            "mr_u": mr_u[ri],
            "out_r": np.arange(len(vr_s)) <= apr_s,
            "i05_med": np.array([i05_med]),
            "i_rb_med": i_rb_med,
        }

    # Log-transform bounds for log positions
    lo = np.array([np.log(b[0]) if i in UnifiedCompactV60.LOG_POSITIONS else b[0] for i, b in enumerate(BOUNDS_RAW)])
    hi = np.array([np.log(b[1]) if i in UnifiedCompactV60.LOG_POSITIONS else b[1] for i, b in enumerate(BOUNDS_RAW)])

    def to_raw_vec(u: np.ndarray) -> np.ndarray:
        return lo + np.clip(u, 0.01, 0.99) * (hi - lo)

    def from_model(m: UnifiedCompactV60) -> np.ndarray:
        return np.clip((m.raw - lo) / (hi - lo), 0.02, 0.98)

    # Start from current v6.0 checkpoint
    res_prev = json.loads(ITER15_JSON.read_text(encoding="utf-8"))
    m_init = UnifiedCompactV60.from_dict(res_prev["parameters"])
    u0 = from_model(m_init)

    eval_count = [0]
    best = [1e9, u0.copy()]

    def loss_fn(u: np.ndarray) -> float:
        eval_count[0] += 1
        p = to_raw_vec(u)
        m = UnifiedCompactV60(p)
        try:
            # 1) Bare 1M training median trajectory (single concatenated integrate_waveform call!)
            g0_b = m.invert_read_to_g0(0.50, ig_1m_med * 0.50, None, lam=float(m.prior_lambda(2.5)))
            cur_b, _, _, _, _ = m.integrate_waveform(
                v_loop_1m, g0_b, None, None, v_reset_prev=2.5, step=0.10, iterations=14, max_sub=2, t_waveform=t_loop_1m
            )
            ns_b = len(vs_1m_s)
            ps_b = np.abs(cur_b[0, :ns_b])
            pr_b = np.abs(np.r_[cur_b[0, ns_b - 1], cur_b[0, ns_b:]])
            l_1m_set = rmse_log(ps_b, med_s_1m_s, ms_1m_s)
            l_1m_rst_out = rmse_log(pr_b, med_r_1m_s, (np.abs(rv_1m_s) > 0.05) & out_r_1m_s)
            l_1m_rst_ret = rmse_log(pr_b, med_r_1m_s, (np.abs(rv_1m_s) > 0.05) & (~out_r_1m_s))
            i_b_08 = read_i_at(rv_1m_s, pr_b, 0.80, "outward")
            i_m_08 = read_i_at(rv_1m_s, med_r_1m_s, 0.80, "outward")
            i_b_24 = read_i_at(rv_1m_s, pr_b, 2.40, "outward")
            i_m_24 = read_i_at(rv_1m_s, med_r_1m_s, 2.40, "outward")
            l_1m_anchors = abs(np.log10(max(i_b_08, 1e-12) / max(i_m_08, 1e-12))) + abs(np.log10(max(i_b_24, 1e-12) / max(i_m_24, 1e-12)))

            # 2) All 5 IV41 training gates (0.9..1.3 V)
            set_losses, rst_out_losses, rst_ret_losses, rb_losses = [], [], [], []
            for g in train_gates:
                gd = gate_data[g]
                g0 = m.invert_read_to_g0(0.50, gd["i05_med"], gd["fc"], lam=float(m.prior_lambda(1.5)))
                cur, _, _, _, _ = m.integrate_waveform(
                    gd["v_loop"], g0, gd["fc"], gd["rc"], v_reset_prev=1.5, step=0.10, iterations=14, max_sub=2, t_waveform=gd["t_loop"]
                )
                ns = gd["n_s"]
                ps = np.abs(cur[0, :ns])
                pr = np.abs(np.r_[cur[0, ns - 1], cur[0, ns:]])
                set_losses.append(rmse_log(ps, gd["med_s"], gd["ms_u"]))
                rst_out_losses.append(rmse_log(pr, gd["med_r"], gd["mr_u"] & gd["out_r"]))
                rst_ret_losses.append(rmse_log(pr, gd["med_r"], gd["mr_u"] & (~gd["out_r"])))
                i_rb_p = read_i_at(gd["vs_s"], ps, 0.25, "return")
                rb_losses.append(abs(np.log10(max(i_rb_p, 1e-14) / max(gd["i_rb_med"], 1e-14))))

            # Gentle interior barrier keeping all 12 parameters away from box edges
            edge_pen = float(np.sum(np.maximum(0.0, 0.08 - u) ** 2 + np.maximum(0.0, u - 0.92) ** 2)) * 8.0

            val = (
                2.6 * float(np.mean(set_losses))
                + 1.35 * float(np.mean(rst_out_losses))
                + 1.25 * float(np.mean(rst_ret_losses))
                + 1.35 * float(np.mean(rb_losses))
                + 0.70 * l_1m_set
                + 0.75 * l_1m_rst_out
                + 0.70 * l_1m_rst_ret
                + 0.30 * l_1m_anchors
                + edge_pen
            )
            if not np.isfinite(val):
                return 1e6
            if val < best[0] - 1e-4:
                best[0] = val
                best[1] = np.clip(u.copy(), 0.01, 0.99)
                print(
                    f"  eval {eval_count[0]:4d} ({time.time()-t0:5.1f}s) | loss={val:.4f} | 5g SET={np.mean(set_losses):.3f}, "
                    f"RST_out={np.mean(rst_out_losses):.3f}, RST_ret={np.mean(rst_ret_losses):.3f}, "
                    f"RB_err={np.mean(rb_losses):.3f} | 1M SET={l_1m_set:.3f}, RST={0.5*(l_1m_rst_out+l_1m_rst_ret):.3f}",
                    flush=True,
                )
            return val
        except Exception:
            return 1e6

    print("[2/3] Running fast bounded Powell + Nelder-Mead optimization on 12 shared parameters...", flush=True)
    init_loss = loss_fn(u0)
    print(f"  Initial (2-gate v6.0) training loss = {init_loss:.4f}", flush=True)

    # Focused two-stage search (~60-90s total)
    u_alt = u0.copy()
    u_alt[10] = 0.62  # G_cons ~ 6 uS
    u_alt[11] = 0.65  # k_ret_rel ~ 7 /s
    u_alt[7] = 0.55   # v_crit_rst ~ 0.73 V
    for tag, start_u, maxfev in [("powell_from_v60", u0, 260), ("powell_higher_Gcons", u_alt, 260)]:
        print(f"  -> Stage {tag}...", flush=True)
        minimize(loss_fn, start_u, method="Powell", bounds=[(0.02, 0.98)] * 12, options={"maxfev": maxfev, "ftol": 5e-4, "xtol": 5e-3})
    print("  -> Final polish (Nelder-Mead)...", flush=True)
    minimize(loss_fn, best[1], method="Nelder-Mead", options={"maxfev": 180, "xatol": 2e-3, "fatol": 5e-4})

    m_best = UnifiedCompactV60(to_raw_vec(best[1]))
    print(f"\n[3/3] Calibration finished in {time.time() - t0:.1f}s ({eval_count[0]} evals). Best loss: {init_loss:.4f} -> {best[0]:.4f}", flush=True)
    print("Fitted 12 parameters (interior % of physical bounds):", flush=True)
    for name, val, frac in zip(UnifiedCompactV60.PARAM_NAMES, m_best.to_dict().values(), best[1]):
        print(f"  {name:20s} = {val:12.6g}  ({frac*100:5.1f}%)", flush=True)

    # Print exact training readback & quick blind check on 1.4/1.5 V & Fig.2c 1.1V
    out_payload = {
        "protocol": "5-gate standard calibration: Bare 1M [:14] + IV41 0.9, 1.0, 1.1, 1.2, 1.3 V [:70] ONLY.",
        "parameters": m_best.to_dict(),
        "bound_fractions": {k: float(f) for k, f in zip(UnifiedCompactV60.PARAM_NAMES, best[1])},
        "train_loss_initial": float(init_loss),
        "train_loss_final": float(best[0]),
    }
    args.out_json.write_text(json.dumps(out_payload, indent=2), encoding="utf-8")
    print(f"Saved -> {args.out_json}", flush=True)


if __name__ == "__main__":
    main()
