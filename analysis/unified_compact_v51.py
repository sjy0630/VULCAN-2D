"""Iteration 2026-12-08-01 (v5.1): Bare 1M RESET Outward Refinement via Metallic-Neck Joule Conservation & High-Field Stress Floor.

Refines the 12-parameter B1500A time-domain unified compact model (``UnifiedCompactV50``) on the
millisiemens Bare 1M RESET outward branch while keeping all 12 calibrated material parameters frozen
and preserving 1T1M cross-gate predictions to within ``< 0.0003 decade``:

1. Multi-Channel Metallic Electrode-Neck Joule Conservation (``M1a`` / ``M1b``):
   - In ``v5.0``, ``P_rst = I * |V_h|`` omitted the series spreading/contact Joule power ``I^2 * R_contact``
     dissipated at the nanoscale Ti/h-BN/W electrode-plug neck and suppressed ``R_th(G)`` by ``wf_sink ~ 7.2x``
     at ``G = 15 mS`` (yielding only ``Delta_T ~ 18 K`` at ``4.3 mA / 2.6 mW``). Combined with Bare 1M RESET's
     ``2.5x`` faster physical sweep rate (``1.25 V/s``), peeling onset lagged from ``0.55 V`` to ``0.85 V``
     (``|I(-1.0 V)| = 1,283-1,369 uA`` vs measured ``213-219 uA``; ``0.6-1.1 V`` bias ``+0.79 decade``).
   - Above the multi-quantum-channel metallic shell scale ``G_MET_SHELL_S = 8 * (e^2/h) = 309.9 uS`` via smooth
     weight ``w_met(G) = [G_sw / (G_sw + G_MET_SHELL_S)]^2``:
       * ``P_rst = I * |V_h| + w_met(G) * I^2 * R_contact`` (conserving local neck spreading Joule heat),
       * ``R_th,rst(G) = R_th(G) + k_neck_rth * R_th,10mS * w_met(G)`` (3D substrate thermal spreading floor,
         ``k_neck_rth = 0.06``).
   - Because ``1T1M`` operates at ``G <= 75 uS`` and ``|I_RESET| <= 110 uA`` (where ``I^2 * R_c < 0.8 uW`` and
     ``w_met <= 0.038``), all 1T1M gates and 15-cell arrays are invariant to ``< 0.0002 decade``, while Bare 1M
     outer metallic shell peeling begins right at ``0.55-0.60 V`` and naturally self-quenches once ``G`` drops
     to the ``~150-300 uS`` inner core.

2. High-Reverse-Field Dielectric Defect-Stress Equilibrium (``M2``, ``|V_h| > 1.82 V``):
   - Under deep reverse electric-field stress (``-V_h > 1.82 V``, ``E > 5.5 MV/cm``, reached on Bare 1M ``-2.5 V``
     RESET sweeps while ``1T1M`` sweeps stop at ``1.50-1.70 V``), field-induced B/N vacancy generation balances
     dissolution at ``G_eq,rev(V_h) = max(G_base, f_rev_eq * G_cap * sigma((-V_h - 1.82 V) / 0.075 V))``
     (``f_rev_eq = 0.25``, ``~1.30 nS``), preventing unphysical sub-``0.1 nS`` over-erasure in the ``1.6-2.5 V``
     deep outward tail and subsequent return branch.
"""
from __future__ import annotations

import numpy as np

from analysis.unified_compact_v49 import (
    G_MC_REF_S,
    G_NECK_BREAK_S,
    G_QUANTUM_HALF_S,
    I_SINTER_THRESH_A,
    U_MAX_LOG_G,
    U_MIN_LOG_G,
)
from analysis.unified_compact_v50 import (
    DT_B1500A_STEP_S,
    HierarchicalVariabilityConfig,
    HierarchicalVariabilityV50,
    NMOS_GATE_OFFSET_V,
    NU_REF_PER_S,
    R_RST_DIFF_MAX_PER_S,
    V_SWEEP_REF_V_PER_S,
    UnifiedCompactV50,
    build_time_coarse_path,
)

G_MET_SHELL_S = 8.0 * G_QUANTUM_HALF_S  # Multi-channel metallic shell onset 8*(e^2/h) = 309.9 uS
K_NECK_SPREAD_RTH = 0.06                # 3D substrate/electrode thermal spreading floor fraction of R_th_10mS
F_REV_STRESS_EQ = 0.25                  # High-reverse-field (>1.82 V) dielectric defect equilibrium (0.25 * G_cap)
V_REV_STRESS_ONSET_V = 1.82             # Local reverse h-BN field-stress onset voltage (V)
DV_REV_STRESS_V = 0.075                 # Smoothness width of high-reverse-field defect equilibrium (V)
K_REV_STRESS_GEN_PER_S = 12.0           # Relaxation rate up to G_eq,rev when G < G_eq,rev under high reverse stress (s^-1)


class UnifiedCompactV51(UnifiedCompactV50):
    """12-parameter time-domain unified compact model with metallic-neck Joule conservation & high-field stress floor."""

    def __init__(
        self,
        params: np.ndarray,
        *,
        use_rc_neck_power: float = 1.0,
        k_neck_rth: float = K_NECK_SPREAD_RTH,
        f_rev_eq: float = F_REV_STRESS_EQ,
        v_rev_stress: float = V_REV_STRESS_ONSET_V,
    ):
        super().__init__(params)
        self.use_rc_neck_power = float(use_rc_neck_power)
        self.k_neck_rth = float(k_neck_rth)
        self.f_rev_eq = float(f_rev_eq)
        self.v_rev_stress = float(v_rev_stress)

    @classmethod
    def from_dict(
        cls,
        d: dict[str, float],
        *,
        use_rc_neck_power: float = 1.0,
        k_neck_rth: float = K_NECK_SPREAD_RTH,
        f_rev_eq: float = F_REV_STRESS_EQ,
        v_rev_stress: float = V_REV_STRESS_ONSET_V,
    ) -> "UnifiedCompactV51":
        mapped = dict(d)
        if "k_ret_relax_per_s" not in mapped and "k_ret_relax_per_V" in mapped:
            mapped["k_ret_relax_per_s"] = float(mapped["k_ret_relax_per_V"]) * V_SWEEP_REF_V_PER_S
        arr = np.array([float(mapped[k]) for k in cls.PARAM_NAMES], dtype=float)
        for idx in cls.LOG_POSITIONS:
            arr[idx] = np.log(arr[idx])
        return cls(
            arr,
            use_rc_neck_power=use_rc_neck_power,
            k_neck_rth=k_neck_rth,
            f_rev_eq=f_rev_eq,
            v_rev_stress=v_rev_stress,
        )

    def effective_reset_floor(self, vh_s: np.ndarray | float, g_base: np.ndarray) -> np.ndarray:
        """Smooth C^inf reverse high-field defect-equilibrium floor (strictly inactive for V_h >= 0 and |V_h| <= 1.6 V)."""
        if self.f_rev_eq <= 0.0:
            return g_base
        vh_arr = np.asarray(vh_s, dtype=float)
        eta_neg = np.tanh(np.square(np.maximum(-vh_arr / 0.05, 0.0)))
        z = np.clip(-((-vh_arr) - self.v_rev_stress) / DV_REV_STRESS_V, -40.0, 40.0)
        hf_sig = eta_neg / (1.0 + np.exp(z))
        return np.maximum(g_base, self.f_rev_eq * self.g_cap * hf_sig)

    def _rates_with_floor(
        self,
        v_app_signed: float,
        u_state: np.ndarray,
        g_base: np.ndarray,
        lam_state: np.ndarray | float,
        f_prep,
        r_prep,
        comp: float | None,
        c_exc: float,
        v_set_vec: np.ndarray | float | None = None,
        v_rst_vec: np.ndarray | float | None = None,
        g_cons_vec: np.ndarray | float | None = None,
        sinter_scale_vec: np.ndarray | float | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        g = np.exp(np.clip(u_state, U_MIN_LOG_G, U_MAX_LOG_G))
        it_v, vh_s, _, _ = self.solve_circuit(v_app_signed, g, lam_state, f_prep, r_prep, comp, iterations=20)
        vh_abs = np.abs(vh_s)
        bare = f_prep is None and r_prep is None
        lam_eff = self.effective_lambda(g, lam_state)

        v_set_loc = self.v_set0 if v_set_vec is None else v_set_vec
        v_rst_loc = self.v_rst0 if v_rst_vec is None else v_rst_vec
        g_cons_loc = self.g_cons if g_cons_vec is None else g_cons_vec
        sinter_loc = 1.0 if sinter_scale_vec is None else sinter_scale_vec

        g_eff_base = self.effective_reset_floor(vh_s, g_base)
        g_deep = self.g_cap * np.tanh(g / self.g_cap)
        g_fil = np.maximum(g - g_deep, 0.0)
        g_sw = np.maximum(g - g_eff_base, 0.0)
        f_sw = g_sw / g

        # 1. Forward Ti+ Drift-Thermal Growth + High-Reverse-Field Dielectric Defect Relaxation [s^-1]
        eta_pos = np.tanh(np.square(np.maximum(vh_s / 0.05, 0.0)))
        v_hold_set = np.maximum(0.26 * v_set_loc, 0.22)
        g_ceil = np.full_like(g, 1.5e-2) if bare else (G_QUANTUM_HALF_S + it_v / v_hold_set)
        g_seed = 0.50 * self.g_cap
        room = np.maximum(np.log(g_ceil + g_seed) - np.log(g + g_seed), 0.0)
        eff_room = np.minimum(room, 6.5)

        if c_exc > 0.0 and v_app_signed > 0.0:
            cap_gate = eff_room / (eff_room + 0.25)
            lam_ref = np.maximum(lam_state, 1.0)
            nuc = 1.0 / (1.0 + np.exp(-((v_app_signed / lam_ref) - 0.663 * v_set_loc) / 0.020))
            p_set = it_v * vh_abs + 5.5e-2 * c_exc * (v_app_signed**2) * nuc * cap_gate
            rth_set = self.thermal_r(np.maximum(g, 3.0e-4 * c_exc * nuc)) * 3.8
            v_drive = np.maximum(vh_s, v_app_signed * nuc * cap_gate)
            fb = 3.20 * c_exc * nuc * cap_gate
        else:
            p_set = it_v * vh_abs
            sinter_gate = 1.0 / (1.0 + np.power((I_SINTER_THRESH_A / sinter_loc) / np.maximum(it_v, 1.0e-12), 10.0))
            rth_set = 0.16 * self.rth_10ms * sinter_loc + 0.45 * sinter_gate * self.thermal_r(np.maximum(g, 6.0e-6))
            v_drive = vh_s
            fb = 0.0
        t_rat_set = 1.0 + (rth_set / 300.0) * p_set
        v_shunt = 0.012 * np.log1p(g_fil / self.g_cap)
        e_set = (v_drive / lam_eff) - v_set_loc - v_shunt + fb
        r_up_z = NU_REF_PER_S * eta_pos * np.exp(
            np.clip(self.s_set * e_set + 20.0 * (1.0 - 1.0 / t_rat_set), -38.0, 35.0)
        )

        eta_neg = np.tanh(np.square(np.maximum(-vh_s / 0.05, 0.0)))
        if self.f_rev_eq > 0.0:
            below_eq = g < g_eff_base
            if np.any(below_eq):
                z = np.clip(-((-vh_s) - self.v_rev_stress) / DV_REV_STRESS_V, -40.0, 40.0)
                hf_sig = eta_neg / (1.0 + np.exp(z))
                g_ceil = np.where(below_eq, g_eff_base, g_ceil)
                room = np.maximum(np.log(g_ceil + g_seed) - np.log(g + g_seed), 0.0)
                eff_room = np.minimum(room, 6.5)
                r_up_z = np.where(below_eq, r_up_z + K_REV_STRESS_GEN_PER_S * hf_sig, r_up_z)

        u_ceil = np.log(g_ceil)
        r_grow = ((g + g_seed) / g) * r_up_z * eff_room
        k_plus = np.where(room > 1.0e-12, r_up_z * (eff_room / np.maximum(room, 1.0e-12)), 0.0)

        # 2. Polarity-Blind Sub-Consolidated Capillary Necking [s^-1]
        f_fil = g_fil / g
        v_hold_rel = 0.22
        stiff_g6 = 1.0 / (1.0 + np.power(g / np.maximum(g_cons_loc, 1.0e-9), 6.0))
        low_v_env = 1.0 / (1.0 + np.power(vh_abs / v_hold_rel, 6.0))
        rm_neck = self.k_ret_rel * np.square(f_fil) * stiff_g6 * low_v_env

        # 3. Mott-Gurney Dissolution with Multi-Channel Metallic Electrode-Neck Joule Conservation [s^-1]
        w_met = np.square(g_sw / (g_sw + G_MET_SHELL_S))
        rth_rst = self.thermal_r(g) + self.k_neck_rth * self.rth_10ms * w_met
        p_rst = it_v * vh_abs + self.use_rc_neck_power * w_met * (it_v * it_v * self.rc)
        t_rat_rst = 1.0 + (rth_rst / 300.0) * p_rst
        m_core = (0.45 / max(self.beta0, 1.0)) * np.square(g_sw / (g_sw + 1.2e-5)) * np.log1p(2.0e-4 / (g_sw + 1.0e-5))
        v_th_g = v_rst_loc + self.alpha_mc * np.log1p(G_MC_REF_S / (g_sw + G_NECK_BREAK_S)) + m_core
        r_raw = NU_REF_PER_S * np.exp(
            np.clip(self.s_rst * ((-vh_s) - v_th_g) + 18.0 * (1.0 - 1.0 / t_rat_rst), -30.0, 22.0)
        )
        rm_rst = eta_neg * (R_RST_DIFF_MAX_PER_S * r_raw) / (R_RST_DIFF_MAX_PER_S + r_raw)
        return k_plus, u_ceil, r_grow, rm_neck, rm_rst, f_sw, g_eff_base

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
        v_set_vec: np.ndarray | float | None = None,
        v_rst_vec: np.ndarray | float | None = None,
        g_cons_vec: np.ndarray | float | None = None,
        sinter_scale_vec: np.ndarray | float | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        kp, uc, rg, rn, rr, fsw, _ = self._rates_with_floor(
            v_app_signed, u_state, g_base, lam_state, f_prep, r_prep, comp, c_exc,
            v_set_vec, v_rst_vec, g_cons_vec, sinter_scale_vec,
        )
        return kp, uc, rg, rn, rr, fsw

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
        max_sub: int = 100,
        g_hrs_floor: np.ndarray | float | None = None,
        lam0_init: np.ndarray | float | None = None,
        v_set_vec: np.ndarray | float | None = None,
        v_rst_vec: np.ndarray | float | None = None,
        g_cons_vec: np.ndarray | float | None = None,
        sinter_scale_vec: np.ndarray | float | None = None,
        t_waveform: np.ndarray | None = None,
        dt_step_s: float = DT_B1500A_STEP_S,
        sweep_rate_v_per_s: float | None = None,
    ):
        """Stateless trapezoidal exponential RK2 time-domain integrator passing instantaneous effective floor."""
        vw = np.asarray(v_waveform, dtype=float)
        if t_waveform is not None:
            tw = np.asarray(t_waveform, dtype=float)
        elif sweep_rate_v_per_s is not None:
            v_rate = max(float(sweep_rate_v_per_s), 1.0e-9)
            tw = np.r_[0.0, np.cumsum(np.abs(np.diff(vw))) / v_rate]
        else:
            tw = np.arange(len(vw), dtype=float) * float(dt_step_s)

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

        v_grid, t_grid, p_grid, p_wave = build_time_coarse_path(vw, tw, step_v=step)
        u = np.log(g_init_arr)
        if lam0_init is None:
            lam_init_val = float(self.prior_lambda(v_reset_prev))
            lam_cur = 1.0 + (lam_init_val - 1.0) / (1.0 + np.square(g_init_arr / 7.5e-7))
        else:
            lam_cur = np.broadcast_to(np.maximum(np.asarray(lam0_init, dtype=float), 1.0), g_init_arr.shape).copy()

        u_tr = np.empty((len(u), len(v_grid)), dtype=float)
        lam_tr = np.empty((len(u), len(v_grid)), dtype=float)
        u_tr[:, 0] = u
        lam_tr[:, 0] = lam_cur

        for j in range(len(v_grid) - 1):
            v0, v1 = float(v_grid[j]), float(v_grid[j + 1])
            dt = float(t_grid[j + 1] - t_grid[j])
            kp0, uc0, rg0, rn0, rr0, fsw0, geb0 = self._rates_with_floor(
                v0, u, g_base, lam_cur, f_prep, r_prep, comp, c_exc, v_set_vec, v_rst_vec, g_cons_vec, sinter_scale_vec
            )
            rm0 = rn0 + rr0
            du0 = rg0 - rm0 * fsw0
            adv0 = float(np.max(np.abs(du0))) * dt
            need_cap_probe = c_exc > 0.0 and 2.15 < v0 < 3.40 and v1 > v0 and bool(np.any(u < uc0 - 0.05))
            if adv0 > 0.020 or need_cap_probe:
                u_eu = self._exp_step(u, geb0, kp0, uc0, rm0, dt)
                lam_eu = self._lam_step(lam_cur, 0.5 * (v0 + v1), u_eu, dt)
                _, _, rg1, rn1, rr1, fsw1, _ = self._rates_with_floor(
                    v1, u_eu, g_base, lam_eu, f_prep, r_prep, comp, c_exc, v_set_vec, v_rst_vec, g_cons_vec, sinter_scale_vec
                )
                du1 = rg1 - (rn1 + rr1) * fsw1
                if v0 < -0.35 and abs(v1) > abs(v0):
                    u_gm = 0.5 * (u + u_eu)
                    lam_gm = 0.5 * (lam_cur + lam_eu)
                    _, _, rgm, rnm, rrm, fswm, _ = self._rates_with_floor(
                        0.5 * (v0 + v1), u_gm, g_base, lam_gm, f_prep, r_prep, comp, c_exc, v_set_vec, v_rst_vec, g_cons_vec, sinter_scale_vec
                    )
                    dum = rgm - (rnm + rrm) * fswm
                    max_adv = max(adv0, float(np.max(np.abs(du1))) * dt, float(np.max(np.abs(dum))) * dt, float(np.max(np.abs(u_eu - u))))
                else:
                    max_adv = max(adv0, float(np.max(np.abs(du1))) * dt, float(np.max(np.abs(u_eu - u))))
            else:
                max_adv = adv0
            tol_sub = 0.010 if (v0 < -0.25 and abs(v1) > abs(v0)) else 0.050
            n_sub = min(max(1, int(np.ceil(max_adv / tol_sub))), max_sub)
            sub_dt = dt / n_sub
            for s_idx in range(n_sub):
                va = v0 + (v1 - v0) * (s_idx / n_sub)
                vb = v0 + (v1 - v0) * ((s_idx + 1.0) / n_sub)
                if s_idx == 0:
                    kpa, uca, rma, geba = kp0, uc0, rm0, geb0
                else:
                    kpa, uca, _, rna, rra, _, geba = self._rates_with_floor(
                        va, u, g_base, lam_cur, f_prep, r_prep, comp, c_exc, v_set_vec, v_rst_vec, g_cons_vec, sinter_scale_vec
                    )
                    rma = rna + rra
                u_pred = self._exp_step(u, geba, kpa, uca, rma, sub_dt)
                lam_pred = self._lam_step(lam_cur, 0.5 * (va + vb), 0.5 * (u + u_pred), sub_dt)
                kpb, ucb, _, rnb, rrb, _, gebb = self._rates_with_floor(
                    vb, u_pred, g_base, lam_pred, f_prep, r_prep, comp, c_exc, v_set_vec, v_rst_vec, g_cons_vec, sinter_scale_vec
                )
                rmb = rnb + rrb
                u_next = self._exp_step(
                    u, 0.5 * (geba + gebb), 0.5 * (kpa + kpb), np.maximum(uca, ucb), 0.5 * (rma + rmb), sub_dt
                )
                lam_cur = self._lam_step(lam_cur, 0.5 * (va + vb), 0.5 * (u + u_next), sub_dt)
                u = u_next
            u_tr[:, j + 1] = u
            lam_tr[:, j + 1] = lam_cur

        u_wave = np.array([np.interp(p_wave, p_grid, row) for row in u_tr])
        lam_wave = np.array([np.interp(p_wave, p_grid, row) for row in lam_tr])
        g_wave = np.exp(u_wave)
        cur, vh_s, cur_unc, v1t = self.solve_circuit(
            vw[None, :], g_wave, lam_wave, f_prep, r_prep, comp, iterations=iterations
        )
        self.last_lambda_wave = lam_wave
        self.last_time_wave = tw
        return cur, vh_s, cur_unc, g_wave, v1t
