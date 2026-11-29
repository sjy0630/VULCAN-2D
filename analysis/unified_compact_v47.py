"""Iteration 2026-11-29-03 (v4.7): 12-Parameter Simmons Point-Contact & Zero-Bias Conserved Two-State Model.

Resolves the branch-centering bias observed in v4.6 ("右半边 SET 低压回程微拱偏高 + 左半边 RESET 胖肚整体偏低"):
1. Physical Root Cause in v4.6:
   - De-embedding V_1T(I) from IV41 (1.1 V) and all 15 array cohorts shows that consolidated 1.1 V bridges
     do NOT suffer a 14x conductance collapse across 0 V: measured |I(+0.25 V)| = 0.60 uA and |I(-0.25 V)| =
     0.50 uA (+0.50 V: 2.54 uA vs -0.50 V: 2.67 uA) lie on ONE symmetric nonlinear point-contact I-V curve.
   - Because v4.6 treated 1-10 uS bridges as near-linear Ohmic I ~ G*V, +0.2..+1.2 V SET return bulged ~2x too
     high, forcing zero-bias capillary necking to slash G by 14x across 0 V (7.3 uS -> 0.52 uS) and starving
     the entire negative RESET outward arch by ~6x relative to the 15-cell median (0.85 uA vs 5.16 uA at -1 V).
2. Simmons (1963) Cubic Thin-Barrier Point-Contact Conduction (Still 12 Shared Material Parameters):
   - Sub-quantum point contacts (G <= G_SUBQ_MAX = 10 uS) obey John G. Simmons' classic thin-barrier formula
     (J. Appl. Phys. 34, 1793, Eq. 27) with smooth ballistic saturation:
         I_subq(V_h, G, lambda) = g_subq * V_h * (1 + V_h^2 / (V_Sim^2 + 0.018 * V_h^2)),
         V_Sim = (1.95 * lambda_eff) / beta_0.
   - Preserves exact zero-bias linear slope dI/dV_h|_{0} = G, C^inf odd symmetry across 0 V, strict monotonicity
     d|I|/dG > 0, and strict semilog concavity d^2(log|I|)/d|V|^2 < 0 (plump rounded arch, never skinny triangle),
     while naturally bending SET return down as V -> 0 WITHOUT slashing G across 0 V for consolidated (>= 1.1 V)
     filaments.
"""
from __future__ import annotations

import numpy as np

from analysis.et_two_channel_model import StandaloneNMOS
from analysis.unified_compact_v44 import NMOS_GATE_OFFSET_V, build_coarse_path

ETA_CONSTRICTION = 2.0 / 3.0
G_QUANTUM_HALF_S = 3.874046e-5  # Universal half-quantum conductance e^2/h (38.74 uS)
G_SUBQ_MAX_S = 1.0e-5           # Sub-quantum Simmons point-contact ceiling (10.0 uS)
G_BRIDGE_S = 7.5e-7             # Zero-bias Simmons bridging scale shared by thermal_r & lambda healing (0.75 uS)
G_MC_REF_S = 1.6e-6             # Mott-Cabrera progressive shell-thinning reference conductance (1.6 uS)
G_NECK_BREAK_S = 8.0e-8         # Sub-quantum single-atom neck snap scale (0.08 uS)
K_LAM_WIDEN_PER_V = 24.0        # Reverse high-field barrier-widening rate (/V)
K_LAM_HEAL_PER_V = 5.5          # Bridged-LRS barrier-healing rate (/V)
U_MIN_LOG_G = float(np.log(1.0e-15))
U_MAX_LOG_G = float(np.log(2.0e-2))


def smooth_vrst_scale(v_abs: float | np.ndarray, p_vrst: float) -> float | np.ndarray:
    """C^inf smooth equilibrium depletion factor above 1.65 V."""
    v_eff = 1.65 + np.logaddexp(0.0, 12.0 * (np.asarray(v_abs, dtype=float) - 1.68)) / 12.0
    return np.power(v_eff / 1.65, p_vrst)


class UnifiedCompactV47:
    """12-parameter Simmons point-contact, coupled two-state (G, lambda), C^2 continuous compact model."""

    PARAM_NAMES = (
        "R_contact_ohm",
        "beta0_per_V",
        "beta_fil_per_V",
        "G_cap_S",
        "p_vrst_exp",
        "v_crit_set_V",
        "s_set_per_V",
        "v_crit_rst_V",
        "s_rst_per_V",
        "R_th_10mS_K_per_W",
        "G_consolidate_S",
        "k_ret_relax_per_V",
    )
    LOG_POSITIONS = (0, 3, 9, 10)

    def __init__(self, params: np.ndarray):
        assert len(params) == 12, f"Expected 12 parameters, got {len(params)}"
        self.raw = np.asarray(params, dtype=float)
        self.rc = float(np.exp(self.raw[0]))
        self.beta0 = float(self.raw[1])
        self.beta_fil = float(self.raw[2])
        self.g_cap = float(np.exp(self.raw[3]))
        self.p_vrst = float(self.raw[4])
        self.v_set0 = float(self.raw[5])
        self.s_set = float(self.raw[6])
        self.v_rst0 = float(self.raw[7])
        self.s_rst = float(self.raw[8])
        self.rth_10ms = float(np.exp(self.raw[9]))
        self.g_cons = float(np.exp(self.raw[10]))
        self.k_ret_rel = float(self.raw[11])
        self.alpha_mc = 1.05 / max(self.beta0, 1.0)

    @classmethod
    def from_dict(cls, d: dict[str, float]) -> "UnifiedCompactV47":
        arr = np.array([float(d[k]) for k in cls.PARAM_NAMES], dtype=float)
        for idx in cls.LOG_POSITIONS:
            arr[idx] = np.log(arr[idx])
        return cls(arr)

    def to_dict(self) -> dict[str, float]:
        vals = [
            self.rc,
            self.beta0,
            self.beta_fil,
            self.g_cap,
            self.p_vrst,
            self.v_set0,
            self.s_set,
            self.v_rst0,
            self.s_rst,
            self.rth_10ms,
            self.g_cons,
            self.k_ret_rel,
        ]
        return dict(zip(self.PARAM_NAMES, map(float, vals)))

    def prior_lambda(self, v_reset_prev: float | np.ndarray) -> float | np.ndarray:
        """Equilibrium barrier width factor corresponding to peak reverse RESET voltage."""
        return smooth_vrst_scale(v_reset_prev, self.p_vrst)

    def effective_lambda(self, g0_state: np.ndarray, lam_state: float | np.ndarray) -> np.ndarray:
        """Instantaneous barrier factor (relaxes smoothly to 1 once G bridges G_BRIDGE_S = 0.75 uS)."""
        g = np.maximum(g0_state, 1.0e-16)
        sw = np.square(g / (g + G_BRIDGE_S))
        return np.maximum(lam_state * (1.0 - sw) + 1.0 * sw, 1.0)

    def _channels(self, g: np.ndarray, lam_state: float | np.ndarray):
        lam_eff = self.effective_lambda(g, lam_state)
        g_deep = self.g_cap * np.tanh(g / self.g_cap)
        g_rem = np.maximum(g - g_deep, 0.0)
        g_subq = G_SUBQ_MAX_S * np.tanh(g_rem / G_SUBQ_MAX_S)
        g_met = np.maximum(g_rem - g_subq, 0.0)

        b_pos = (self.beta0 + (0.62 / lam_eff) * np.log1p(np.minimum(self.g_cap / g, 40.0))) / lam_eff
        b_neg = (0.66 * self.beta0) / lam_eff
        v_sim = (1.95 * lam_eff) / max(self.beta0, 1.0)
        return g_deep, g_subq, g_met, b_pos, b_neg, v_sim, lam_eff

    def current_signed(
        self,
        vh_signed: np.ndarray,
        g0_state: np.ndarray,
        lam_0: float | np.ndarray = 1.0,
    ) -> np.ndarray:
        """Smooth C^inf signed I(V_h, G, lam) across V_h = 0 with exact dI/dV_h|_{0}=G and d|I|/dG > 0."""
        vh_s = np.asarray(vh_signed, dtype=float)
        vh_abs = np.abs(vh_s)
        sgn = np.where(vh_s >= 0.0, 1.0, -1.0)
        g = np.maximum(g0_state, 1.0e-16)
        if vh_s.ndim == 2 and g.ndim == 1:
            g = g[:, None]
        lam_in = np.asarray(lam_0, dtype=float)
        if vh_s.ndim == 2 and lam_in.ndim == 1:
            lam_in = lam_in[:, None] if lam_in.size == g.shape[0] else lam_in[None, :]
        g_deep, g_subq, g_met, b_pos, b_neg, v_sim, _ = self._channels(g, lam_in)

        w_pos = 0.5 * (1.0 + np.tanh(vh_s / 0.08))
        b_deep = w_pos * b_pos + (1.0 - w_pos) * b_neg

        sh_d = np.sinh(np.clip(b_deep * vh_abs, 0.0, 38.0)) / np.maximum(b_deep, 1.0e-9)
        v2 = np.square(vh_abs)
        sim_sq = vh_abs * (1.0 + v2 / (np.square(v_sim) + 0.018 * v2))
        sh_m = np.sinh(np.clip(self.beta_fil * vh_abs, 0.0, 35.0)) / max(self.beta_fil, 1.0e-9)
        return sgn * (g_deep * sh_d + g_subq * sim_sq + g_met * sh_m)

    def current_mag(
        self,
        vh_abs: np.ndarray,
        g0_state: np.ndarray,
        lam: float | np.ndarray = 1.0,
        polarity: int | None = None,
    ) -> np.ndarray:
        vh_in = np.asarray(vh_abs, dtype=float)
        if polarity is not None:
            vh_in = (1.0 if polarity >= 0 else -1.0) * np.abs(vh_in)
        return np.abs(self.current_signed(vh_in, g0_state, lam_0=lam))

    def thermal_r(self, g0_state: np.ndarray) -> np.ndarray:
        """Shared Holm/Maxwell constriction thermal resistance R_th(G) across Bare 1M & 1T1M."""
        g = np.maximum(g0_state, 1.0e-16)
        act = np.square(g / (g + G_BRIDGE_S))
        return self.rth_10ms * act * np.power(1.0e-2 / np.maximum(g, 1.2e-6), ETA_CONSTRICTION)

    @staticmethod
    def _prep_1t(curve: tuple[np.ndarray, np.ndarray] | None):
        if curve is None or len(curve) == 3:
            return curve
        vd, id_c = curve
        lev, iu = np.unique(id_c, return_index=True)
        v_u = vd[iu]
        if len(lev) > 320:
            idx_keep = np.unique(
                np.r_[
                    0,
                    np.geomspace(1, len(lev) - 1, 220).astype(int),
                    np.linspace(0, len(lev) - 1, 120).astype(int),
                    len(lev) - 1,
                ]
            )
            lev, v_u = lev[idx_keep], v_u[idx_keep]
        return lev, v_u, float(lev[-1])

    def fit_cell_gate_offset(
        self,
        i_apex_meas_a: float,
        nmos: StandaloneNMOS,
        nominal_gate_v: float,
        v_apex: float = 5.0,
        base_offset_v: float = NMOS_GATE_OFFSET_V,
    ) -> float:
        """Task-separated helper: extract per-cell NMOS threshold shift Delta_Vth from single +5 V I_max."""
        g_typ = np.array([1.2e-6])
        lo, hi = -0.35, +0.45
        for _ in range(24):
            mid = 0.5 * (lo + hi)
            fc_try = self._prep_1t(nmos.monotone_table(nominal_gate_v, scale=1.0, offset_v=base_offset_v + mid, vmax=6.0))
            i_est, _, _, _ = self.solve_circuit(v_apex, g_typ, 1.0, fc_try, None, iterations=18)
            if float(i_est[0]) < i_apex_meas_a:
                lo = mid
            else:
                hi = mid
        return 0.5 * (lo + hi)

    def solve_circuit(
        self,
        v_app_signed: float | np.ndarray,
        g_state: np.ndarray,
        lam_0: float | np.ndarray = 1.0,
        f_prep=None,
        r_prep=None,
        compliance_a: float | None = None,
        iterations: int = 22,
    ):
        """Unified bipolar Kirchhoff solver for both Bare 1M and 1T1M across all signed V_app."""
        v_s = np.asarray(v_app_signed, dtype=float)
        v_abs = np.abs(v_s)
        sgn = np.where(v_s >= 0.0, 1.0, -1.0)
        g = np.maximum(g_state, 1.0e-16)
        lo = np.zeros_like(g + v_abs)
        hi = np.broadcast_to(v_abs, lo.shape).copy()
        bare = f_prep is None and r_prep is None

        if not bare:
            f_lev, f_v, f_imax = (f_prep if f_prep is not None else r_prep)
            r_lev, r_v, r_imax = (r_prep if r_prep is not None else f_prep)

        g_2d = g[:, None] if (v_s.ndim == 2 and g.ndim == 1) else g
        lam_2d = lam_0[:, None] if (v_s.ndim == 2 and np.ndim(lam_0) == 1 and np.size(lam_0) == g.shape[0]) else lam_0
        g_deep, g_subq, g_met, b_pos, b_neg, v_sim, _ = self._channels(g_2d, lam_2d)
        bf_safe = max(self.beta_fil, 1.0e-9)
        vsim2 = np.square(v_sim)

        all_pos = bool(np.all(v_s >= 0.0))
        all_neg = bool(np.all(v_s <= 0.0))

        def _fast_i_mag(vh_m):
            w_p = 0.5 * (1.0 + np.tanh((sgn * vh_m) / 0.08))
            bd = w_p * b_pos + (1.0 - w_p) * b_neg
            sh_d = np.sinh(np.clip(bd * vh_m, 0.0, 38.0)) / np.maximum(bd, 1.0e-9)
            v2 = np.square(vh_m)
            sim_sq = vh_m * (1.0 + v2 / (vsim2 + 0.018 * v2))
            sh_m = np.sinh(np.clip(self.beta_fil * vh_m, 0.0, 35.0)) / bf_safe
            return g_deep * sh_d + g_subq * sim_sq + g_met * sh_m

        for _ in range(iterations):
            vh_mag = 0.5 * (lo + hi)
            it = _fast_i_mag(vh_mag)
            if bare:
                below = vh_mag + self.rc * it < v_abs
                if compliance_a is not None:
                    below = below & (it < compliance_a if all_pos else np.where(v_s >= 0.0, it < compliance_a, True))
            elif all_pos:
                v1t = np.interp(np.minimum(it, f_imax), f_lev, f_v)
                below = (it < f_imax * 0.99995) & (vh_mag + self.rc * it + v1t < v_abs)
            elif all_neg:
                v1t = np.interp(np.minimum(it, r_imax), r_lev, r_v)
                below = (it < r_imax * 0.9999) & (vh_mag + self.rc * it + v1t < v_abs)
            else:
                v1t = np.where(
                    v_s >= 0.0,
                    np.interp(np.minimum(it, f_imax), f_lev, f_v),
                    np.interp(np.minimum(it, r_imax), r_lev, r_v),
                )
                imax = np.where(v_s >= 0.0, f_imax * 0.99995, r_imax * 0.9999)
                below = (it < imax) & (vh_mag + self.rc * it + v1t < v_abs)
            lo = np.where(below, vh_mag, lo)
            hi = np.where(below, hi, vh_mag)

        vh_mag = 0.5 * (lo + hi)
        vh_signed = sgn * vh_mag
        it_unc = _fast_i_mag(vh_mag)
        it_cl = np.where(v_s >= 0.0, np.minimum(it_unc, compliance_a), it_unc) if compliance_a is not None else it_unc
        if bare:
            v1t_out = np.zeros_like(vh_mag)
        else:
            v1t_out = np.where(
                v_s >= 0.0,
                np.interp(np.minimum(it_cl, f_imax), f_lev, f_v),
                np.interp(np.minimum(it_cl, r_imax), r_lev, r_v),
            )
        return it_cl, vh_signed, it_unc, v1t_out

    def _default_g_base(self, g_state: np.ndarray, bare: bool) -> np.ndarray:
        return np.full_like(g_state, 4.0e-10 if bare else 0.85 * self.g_cap)

    def rate_decomposition(
        self,
        v_app_signed: float,
        u_state: np.ndarray,
        g_base: np.ndarray,
        lam_state: np.ndarray | float,
        f_prep,
        r_prep,
        comp: float | None,
        c_exc: float,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Single phase-free master law returning (k_plus, u_ceil, r_grow, rm_neck, rm_rst, f_sw)."""
        g = np.exp(np.clip(u_state, U_MIN_LOG_G, U_MAX_LOG_G))
        it_v, vh_s, _, _ = self.solve_circuit(v_app_signed, g, lam_state, f_prep, r_prep, comp, iterations=20)
        vh_abs = np.abs(vh_s)
        bare = f_prep is None and r_prep is None
        lam_eff = self.effective_lambda(g, lam_state)

        g_deep = self.g_cap * np.tanh(g / self.g_cap)
        g_fil = np.maximum(g - g_deep, 0.0)
        g_sw = np.maximum(g - g_base, 0.0)
        f_sw = g_sw / g

        # 1. Forward Ti+ Drift-Thermal Growth R_grow (C^1-zero at V_h = 0, zero for V_h <= 0)
        eta_pos = np.tanh(np.square(np.maximum(vh_s / 0.05, 0.0)))
        v_hold_set = max(0.32 * self.v_set0, 0.22)
        g_ceil = np.full_like(g, 1.5e-2) if bare else (G_QUANTUM_HALF_S + it_v / v_hold_set)
        u_ceil = np.log(g_ceil)
        g_seed = 0.50 * self.g_cap
        room = np.maximum(np.log(g_ceil + g_seed) - np.log(g + g_seed), 0.0)
        eff_room = np.minimum(room, 6.5)

        if c_exc > 0.0 and v_app_signed > 0.0:
            cap_gate = eff_room / (eff_room + 0.25)
            lam_ref = np.maximum(lam_state, 1.0)
            nuc = 1.0 / (1.0 + np.exp(-((v_app_signed / lam_ref) - 0.663 * self.v_set0) / 0.020))
            p_set = it_v * vh_abs + 5.5e-2 * c_exc * (v_app_signed**2) * nuc * cap_gate
            rth_set = self.thermal_r(np.maximum(g, 3.0e-4 * c_exc * nuc))
            v_drive = np.maximum(vh_s, v_app_signed * nuc * cap_gate)
            fb = 3.20 * c_exc * nuc * cap_gate
        else:
            p_set = it_v * vh_abs
            rth_set = 0.16 * self.rth_10ms
            v_drive = vh_s
            fb = 0.0
        t_rat_set = 1.0 + (rth_set / 300.0) * p_set
        v_shunt = 0.012 * np.log1p(g_fil / self.g_cap)
        e_set = (v_drive / lam_eff) - self.v_set0 - v_shunt + fb
        r_up_z = eta_pos * np.exp(
            np.clip(self.s_set * e_set + 20.0 * (1.0 - 1.0 / t_rat_set), -38.0, 35.0)
        )
        r_grow = ((g + g_seed) / g) * r_up_z * eff_room
        k_plus = np.where(room > 1.0e-12, r_up_z * (eff_room / np.maximum(room, 1.0e-12)), 0.0)

        # 2. Polarity-Blind Sub-Consolidated Necking (relaxes fragile <0.6 uS chains while conserving >=1.1 V!)
        f_fil = g_fil / g
        v_hold_rel = 0.22
        stiff_g6 = 1.0 / (1.0 + np.power(g / np.maximum(self.g_cons, 1.0e-9), 6.0))
        low_v_env = 1.0 / (1.0 + np.power(vh_abs / v_hold_rel, 6.0))
        rm_neck = self.k_ret_rel * np.square(f_fil) * stiff_g6 * low_v_env

        # 3. Progressive Mott-Cabrera Self-Limiting Shell Dissolution
        eta_neg = np.tanh(np.square(np.maximum(-vh_s / 0.05, 0.0)))
        rth_rst = self.thermal_r(g)
        t_rat_rst = 1.0 + (rth_rst / 300.0) * (it_v * vh_abs)
        v_th_g = self.v_rst0 + self.alpha_mc * np.log1p(G_MC_REF_S / (g_sw + G_NECK_BREAK_S))
        rm_rst = eta_neg * np.exp(
            np.clip(self.s_rst * ((-vh_s) - v_th_g) + 18.0 * (1.0 - 1.0 / t_rat_rst), -30.0, 9.5)
        )
        return k_plus, u_ceil, r_grow, rm_neck, rm_rst, f_sw

    def dlnG_ds(
        self,
        v_app_signed: float,
        g_state: np.ndarray,
        lam_0: float | np.ndarray = 1.0,
        fwd_1t: tuple[np.ndarray, np.ndarray] | None = None,
        rev_1t: tuple[np.ndarray, np.ndarray] | None = None,
        compliance_a: float | None = None,
        c_par_pf: float | None = None,
        g_hrs_floor: np.ndarray | float | None = None,
    ) -> tuple[np.ndarray, dict[str, np.ndarray]]:
        """Evaluate total d(ln G)/ds and its 3 physical mechanisms (grow, neck, rst) at any signed V_app."""
        f_prep, r_prep = self._prep_1t(fwd_1t), self._prep_1t(rev_1t)
        bare = f_prep is None and r_prep is None
        comp = (1.0e-3 if bare else None) if compliance_a is None else compliance_a
        c_pf = (300.0 if bare else 50.0) if c_par_pf is None else float(c_par_pf)
        c_exc = max(c_pf - 50.0, 0.0) / 250.0
        g_arr = np.maximum(np.asarray(g_state, dtype=float), 1.0e-15)
        g_base = (
            self._default_g_base(g_arr, bare)
            if g_hrs_floor is None
            else np.broadcast_to(np.maximum(np.asarray(g_hrs_floor, dtype=float), 1.0e-15), g_arr.shape)
        )
        u = np.log(g_arr)
        _, _, r_grow, rm_neck, rm_rst, f_sw = self.rate_decomposition(
            v_app_signed, u, g_base, lam_0, f_prep, r_prep, comp, c_exc
        )
        r_neck = rm_neck * f_sw
        r_rst = rm_rst * f_sw
        tot = r_grow - r_neck - r_rst
        return tot, {"grow": r_grow, "neck": -r_neck, "rst": -r_rst}

    def _exp_step(
        self,
        u: np.ndarray,
        g_base: np.ndarray,
        kp: np.ndarray,
        uc: np.ndarray,
        rm_sw: np.ndarray,
        h: float,
    ) -> np.ndarray:
        """Exact A/L-stable step integrating nucleation in w=ln(G+G_seed) & filament dissolution onto G_base."""
        g_seed = 0.50 * self.g_cap
        g_cur = np.exp(np.clip(u, U_MIN_LOG_G, U_MAX_LOG_G))
        w_cur = np.log(g_cur + g_seed)
        w_ceil = np.log(np.exp(uc) + g_seed)
        w_after_grow = w_cur + np.maximum(w_ceil - w_cur, 0.0) * (-np.expm1(-kp * h))
        g_after_grow = np.maximum(np.exp(w_after_grow) - g_seed, 1.0e-15)

        g_sw = np.maximum(g_after_grow - g_base, 0.0)
        decay_fac = np.exp(-np.minimum(rm_sw * h, 60.0))
        g_next = np.where(g_after_grow > g_base, g_base + g_sw * decay_fac, g_after_grow)
        return np.clip(np.log(np.maximum(g_next, 1.0e-15)), U_MIN_LOG_G, U_MAX_LOG_G)

    def _lam_step(self, lam: np.ndarray, v_mid: float, u_state: np.ndarray, h: float) -> np.ndarray:
        """Exact A-stable step for second continuous state variable lambda(s): widens in RESET, heals in LRS."""
        g = np.exp(np.clip(u_state, U_MIN_LOG_G, U_MAX_LOG_G))
        eta_neg_v = float(np.tanh(max(-v_mid / 0.05, 0.0) ** 2))
        if v_mid < 0.0:
            lam_eq = float(self.prior_lambda(-v_mid))
            k_w = K_LAM_WIDEN_PER_V * eta_neg_v
            lam_w = np.where(lam_eq > lam, lam + (lam_eq - lam) * (-np.expm1(-k_w * h)), lam)
        else:
            lam_w = lam
        bridge_frac = np.square(g / (g + G_BRIDGE_S))
        k_h = K_LAM_HEAL_PER_V * bridge_frac * (1.0 - eta_neg_v)
        return np.maximum(1.0 + (lam_w - 1.0) * np.exp(-k_h * h), 1.0)

    def integrate_waveform(
        self,
        v_waveform: np.ndarray,
        g0_init: np.ndarray,
        fwd_1t: tuple[np.ndarray, np.ndarray] | None = None,
        rev_1t: tuple[np.ndarray, np.ndarray] | None = None,
        v_reset_prev: float = 1.5,
        step: float = 0.015,
        compliance_a: float | None = None,
        c_par_pf: float | None = None,
        iterations: int = 24,
        max_sub: int = 80,
        g_hrs_floor: np.ndarray | float | None = None,
        lam0_init: np.ndarray | float | None = None,
    ):
        """Universal phase-free coupled 2-state (G, lambda) integrator for ANY signed voltage waveform."""
        vw = np.asarray(v_waveform, dtype=float)
        f_prep, r_prep = self._prep_1t(fwd_1t), self._prep_1t(rev_1t)
        bare = f_prep is None and r_prep is None
        comp = (1.0e-3 if bare else None) if compliance_a is None else compliance_a
        c_pf = (300.0 if bare else 50.0) if c_par_pf is None else float(c_par_pf)
        c_exc = max(c_pf - 50.0, 0.0) / 250.0

        g_init_arr = np.maximum(np.asarray(g0_init, dtype=float), 1.0e-15)
        if g_hrs_floor is None:
            if vw[0] >= 0.0 and float(np.max(vw)) > 0.50:
                g_base = 0.90 * g_init_arr
            else:
                g_base = self._default_g_base(g_init_arr, bare)
        else:
            g_base = np.broadcast_to(np.maximum(np.asarray(g_hrs_floor, dtype=float), 1.0e-15), g_init_arr.shape).copy()

        v_grid, s_grid, s_wave = build_coarse_path(vw, step)
        u = np.log(g_init_arr)
        if lam0_init is None:
            lam_init_val = float(self.prior_lambda(v_reset_prev))
            lam_cur = 1.0 + (lam_init_val - 1.0) / (1.0 + np.square(g_init_arr / G_BRIDGE_S))
        else:
            lam_cur = np.broadcast_to(np.maximum(np.asarray(lam0_init, dtype=float), 1.0), g_init_arr.shape).copy()

        u_tr = np.empty((len(u), len(v_grid)), dtype=float)
        lam_tr = np.empty((len(u), len(v_grid)), dtype=float)
        u_tr[:, 0] = u
        lam_tr[:, 0] = lam_cur

        for j in range(len(v_grid) - 1):
            v0, v1 = float(v_grid[j]), float(v_grid[j + 1])
            ds = float(s_grid[j + 1] - s_grid[j])
            kp0, uc0, rg0, rn0, rr0, fsw0 = self.rate_decomposition(v0, u, g_base, lam_cur, f_prep, r_prep, comp, c_exc)
            rm0 = rn0 + rr0
            du0 = rg0 - rm0 * fsw0
            adv0 = float(np.max(np.abs(du0))) * ds
            need_cap_probe = c_exc > 0.0 and 2.15 < v0 < 3.40 and v1 > v0 and bool(np.any(u < uc0 - 0.05))
            if adv0 > 0.025 or need_cap_probe:
                u_eu = self._exp_step(u, g_base, kp0, uc0, rm0, ds)
                lam_eu = self._lam_step(lam_cur, 0.5 * (v0 + v1), u_eu, ds)
                _, _, rg1, rn1, rr1, fsw1 = self.rate_decomposition(v1, u_eu, g_base, lam_eu, f_prep, r_prep, comp, c_exc)
                du1 = rg1 - (rn1 + rr1) * fsw1
                if v0 < -0.35 and abs(v1) > abs(v0):
                    u_gm = 0.5 * (u + u_eu)
                    lam_gm = 0.5 * (lam_cur + lam_eu)
                    _, _, rgm, rnm, rrm, fswm = self.rate_decomposition(
                        0.5 * (v0 + v1), u_gm, g_base, lam_gm, f_prep, r_prep, comp, c_exc
                    )
                    dum = rgm - (rnm + rrm) * fswm
                    max_adv = max(
                        adv0,
                        float(np.max(np.abs(du1))) * ds,
                        float(np.max(np.abs(dum))) * ds,
                        float(np.max(np.abs(u_eu - u))),
                    )
                else:
                    max_adv = max(adv0, float(np.max(np.abs(du1))) * ds, float(np.max(np.abs(u_eu - u))))
            else:
                max_adv = adv0
            tol_sub = 0.035 if (v0 < -0.25 and abs(v1) > abs(v0)) else 0.075
            n_sub = min(max(1, int(np.ceil(max_adv / tol_sub))), max_sub)
            sub_ds = ds / n_sub
            for s_idx in range(n_sub):
                va = v0 + (v1 - v0) * (s_idx / n_sub)
                vb = v0 + (v1 - v0) * ((s_idx + 1.0) / n_sub)
                if s_idx == 0:
                    kpa, uca, rma = kp0, uc0, rm0
                else:
                    kpa, uca, _, rna, rra, _ = self.rate_decomposition(
                        va, u, g_base, lam_cur, f_prep, r_prep, comp, c_exc
                    )
                    rma = rna + rra
                u_pred = self._exp_step(u, g_base, kpa, uca, rma, sub_ds)
                lam_pred = self._lam_step(lam_cur, 0.5 * (va + vb), 0.5 * (u + u_pred), sub_ds)
                kpb, ucb, _, rnb, rrb, _ = self.rate_decomposition(
                    vb, u_pred, g_base, lam_pred, f_prep, r_prep, comp, c_exc
                )
                rmb = rnb + rrb
                u_next = self._exp_step(u, g_base, 0.5 * (kpa + kpb), np.maximum(uca, ucb), 0.5 * (rma + rmb), sub_ds)
                lam_cur = self._lam_step(lam_cur, 0.5 * (va + vb), 0.5 * (u + u_next), sub_ds)
                u = u_next
            u_tr[:, j + 1] = u
            lam_tr[:, j + 1] = lam_cur

        u_wave = np.array([np.interp(s_wave, s_grid, row) for row in u_tr])
        lam_wave = np.array([np.interp(s_wave, s_grid, row) for row in lam_tr])
        g_wave = np.exp(u_wave)
        cur, vh_s, cur_unc, v1t = self.solve_circuit(
            vw[None, :], g_wave, lam_wave, f_prep, r_prep, comp, iterations=iterations
        )
        self.last_lambda_wave = lam_wave
        return cur, vh_s, cur_unc, g_wave, v1t

    def invert_read_to_g0(
        self,
        v_read_abs: float,
        i_read_abs: np.ndarray,
        circuit_1t: tuple[np.ndarray, np.ndarray] | None = None,
        lam: float = 1.0,
        polarity: int = 1,
    ) -> np.ndarray:
        """Exact bisection inverse recovering internal state G from any low-bias (V_read, I_read)."""
        i_obs = np.maximum(np.asarray(i_read_abs, dtype=float), 1.0e-14)
        v_drop = self.rc * i_obs
        if circuit_1t is not None:
            vd_tab, id_tab = circuit_1t
            levels, iu = np.unique(id_tab, return_index=True)
            v_drop = v_drop + np.interp(np.minimum(i_obs, levels[-1]), levels, vd_tab[iu])
        vh = np.maximum(v_read_abs - v_drop, min(0.25 * max(v_read_abs, 1.0e-4), 0.025))
        vh_s = vh if polarity >= 0 else -vh

        lo = np.full_like(i_obs, 1.0e-15)
        hi = np.maximum(i_obs / np.maximum(vh, 1.0e-5) * 2.5, 1.0e-3)
        for _ in range(30):
            mid = np.sqrt(lo * hi)
            im = np.abs(self.current_signed(vh_s, mid, lam_0=lam))
            lo = np.where(im < i_obs, mid, lo)
            hi = np.where(im < i_obs, hi, mid)
        return np.sqrt(lo * hi)

    def relax_from_read_to_zero(
        self,
        g_at_vread: np.ndarray,
        v_read_abs: float = 0.25,
        fwd_1t: tuple[np.ndarray, np.ndarray] | None = None,
        rev_1t: tuple[np.ndarray, np.ndarray] | None = None,
        step: float = 0.015,
        g_hrs_floor: np.ndarray | float | None = None,
    ) -> np.ndarray:
        """Integrate the exact same unified ODE from +v_read_abs down to 0.00 V."""
        if v_read_abs <= 0.0:
            return np.maximum(np.asarray(g_at_vread, dtype=float), 1.0e-15)
        v_seg = np.linspace(float(v_read_abs), 0.0, max(3, int(np.ceil(v_read_abs / step)) + 1))
        _, _, _, g_seg, _ = self.integrate_waveform(
            v_seg, g_at_vread, fwd_1t=fwd_1t, rev_1t=rev_1t, step=step, g_hrs_floor=g_hrs_floor
        )
        return g_seg[:, -1]

    def simulate_set(
        self,
        terminal: np.ndarray,
        g0_init: np.ndarray,
        nmos: StandaloneNMOS | None,
        gate_v: float | None,
        v_reset_prev: float,
        step: float = 0.015,
        compliance_a: float | None = None,
        c_par_pf: float | None = None,
        iterations: int = 24,
        max_sub: int = 80,
        v_anchor_outward: float = 0.0,
        gate_offset_v: float = NMOS_GATE_OFFSET_V,
    ):
        """Thin wrapper calling the universal phase-free integrator over a positive SET sweep."""
        term = np.asarray(terminal, dtype=float)
        bare = gate_v is None
        fc = (
            None
            if bare
            else nmos.monotone_table(gate_v, scale=1.0, offset_v=gate_offset_v, vmax=max(5.5, float(term.max()) + 0.5))
        )
        g_base = 0.90 * np.maximum(np.asarray(g0_init, dtype=float), 1.0e-15)
        ap = int(term.argmax())
        i_anc = int(np.argmin(np.abs(term[: ap + 1] - v_anchor_outward))) if v_anchor_outward > 0.0 else 0
        v_fwd = term[i_anc:]
        has_tail = abs(float(v_fwd[-1])) > 1.0e-9
        if has_tail:
            v_fwd = np.r_[v_fwd, 0.0]

        cur_f, vh_f, cur_unc_f, g_f, v1t_f = self.integrate_waveform(
            v_fwd, g0_init, fc, None, v_reset_prev, step, compliance_a, c_par_pf, iterations, max_sub, g_hrs_floor=g_base
        )
        g_end0 = g_f[:, -1]
        self.last_set_end_lambda = self.last_lambda_wave[:, -1].copy()
        if has_tail:
            cur_f, vh_f, cur_unc_f, g_f, v1t_f = cur_f[:, :-1], vh_f[:, :-1], cur_unc_f[:, :-1], g_f[:, :-1], v1t_f[:, :-1]
        if i_anc == 0:
            return cur_f, np.abs(vh_f), cur_unc_f, g_end0, v1t_f, g_f

        g_pre = np.broadcast_to(np.asarray(g0_init, dtype=float)[:, None], (len(g0_init), i_anc))
        lam_init = float(self.prior_lambda(v_reset_prev))
        comp = (1.0e-3 if bare else None) if compliance_a is None else compliance_a
        cur_p, vh_p, cur_unc_p, v1t_p = self.solve_circuit(
            term[:i_anc][None, :], g_pre, lam_init, self._prep_1t(fc), None, comp, iterations=iterations
        )
        return (
            np.c_[cur_p, cur_f],
            np.c_[np.abs(vh_p), np.abs(vh_f)],
            np.c_[cur_unc_p, cur_unc_f],
            g_end0,
            np.c_[v1t_p, v1t_f],
            np.c_[g_pre, g_f],
        )

    def simulate_reset(
        self,
        voltage: np.ndarray,
        g0_entry: np.ndarray,
        rev_1t_curve: tuple[np.ndarray, np.ndarray] | None,
        fwd_1t_curve: tuple[np.ndarray, np.ndarray] | None = None,
        step: float = 0.015,
        max_sub: int = 80,
        g_hrs_floor: np.ndarray | float | None = None,
        lam0_entry: np.ndarray | float | None = None,
    ):
        """Thin wrapper calling the exact same universal phase-free integrator over negative RESET."""
        v_neg = -np.abs(np.asarray(voltage, dtype=float))
        cur, vh_s, _, g_w, _ = self.integrate_waveform(
            v_neg,
            g0_entry,
            fwd_1t=fwd_1t_curve,
            rev_1t=rev_1t_curve,
            v_reset_prev=1.5,
            step=step,
            max_sub=max_sub,
            g_hrs_floor=g_hrs_floor,
            lam0_init=lam0_entry,
        )
        return cur, np.abs(vh_s), g_w
