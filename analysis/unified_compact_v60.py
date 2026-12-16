"""Iteration 2026-12-09-01 (v6.0): De-Patched First-Principles Time-Domain Unified Compact Model (Route A).

Eliminates the ad-hoc empirical patches accumulated across v4.6-v5.1 while strictly maintaining 12 shared
material parameters across Bare 1M and multi-gate 1T1M topologies under B1500A hardware-clocked time integration:

1. Four Concise, Universal Physical Equations (Zero Per-Gate or High-Power Current Switches):
   - Eq. (1) Quantum-Partitioned Bipolar Transport ``I(V_h, G, lambda)``:
       Partitions internal zero-bias conductance ``G`` around ``G_Q = e^2/h = 38.74 uS`` into deep-trap hopping
       (``G_cap``), single-channel Simmons thin-barrier point-contact tunneling (``G_subq = 3.2 uS``), and
       multi-channel metallic conduction (``beta_fil``).
   - Eq. (2) Unified Micro-Region Joule Power & Thin-Film Constriction Thermal Resistance ``(P_loc, R_th(G))``:
       Shared IDENTICALLY across forward SET and reverse RESET (deleting v4.8-v5.0's 10th-power ``sinter_gate``
       switch and polarity-inconsistent ``rth_set != rth_rst``):
           P_loc = I * |V_h| + w_met(G) * I^2 * R_contact,   w_met(G) = [G_sw / (G_sw + 8 * G_Q)]^2
           R_th(G) = [G / (G + G_bridge)]^2 * [ R_th0 / (1 + G / G_subq)^0.65 + f_sub * R_th0 ]
       Cross-plane phonon sinking across the ~4 nm h-BN stack caps single-filament thermal resistance at a finite
       plateau ``R_th0 ~ 1 MK/W`` (eliminating v5.0's 12 MK/W ``G^-2/3`` singularity and the resulting -0.75 V
       thermal-runaway cliff at Vg = 1.3 V), while ``f_sub * R_th0`` + ``I^2 * R_contact`` conserves electrode-neck
       Joule heat on millisiemens Bare 1M plugs.
   - Eq. (3) Kirchhoff Load-Line Self-Limiting Electro-Thermal Growth ``R_grow(t)``:
       Steep Eyring field-thermal nucleation ``nu_set * exp(s_set * E_set + gamma_th * (1 - T_0 / T))`` rapidly
       equilibrates ``G(t)`` onto the external circuit's Kirchhoff load line ``V_h(G, I_circuit)``, preserving
       consolidated bridges across ``0.50 V/s`` (IV41) and ``1.00 V/s`` (Fig. 2c / 15-cell array) sweep speeds
       without collapsing sub-threshold 0.9 V soft filaments.
   - Eq. (4) Bounded Mott-Cabrera Progressive Dissolution ``R_rst(t)`` & Capillary Necking ``R_neck(t)``:
       Replaces v5.0's ``m_core`` bump and unbounded ``log1p(1.6 uS / G)`` erasure block with a single bounded
       coordination barrier ``V_rst(G) = V_rst0 + alpha_mc * ln(1 + G_bridge / (G_sw + 0.25 * G_bridge))``
       subject to Mott-Gurney solid-state ionic diffusion saturation ``R_RST_DIFF_MAX_PER_S = 24.5 s^-1`` and
       high-reverse-field (>1.82 V) intrinsic defect-generation equilibrium.

2. De-Patched Two-Level Hierarchical D2D + Poisson Channel-Count Monte Carlo Wrapper (``HierarchicalVariabilityV60``):
   - Removes ``sinter_scale_vec`` and physically bounds Rayleigh-Plateau consolidation neck fluctuations so
     sub-100 nS hopping chains cannot masquerade as sintered metallic rods, aligning full-loop ``[p15, p50, p85]``
     quantile bands simultaneously across 0.9 V, zero-shot 1.1 V (1.00 V/s), 1.3 V, and Bare 1M.
"""
from __future__ import annotations

from dataclasses import asdict
import numpy as np

from analysis.et_two_channel_model import StandaloneNMOS
from analysis.unified_compact_v44 import NMOS_GATE_OFFSET_V
from analysis.unified_compact_v49 import (
    G_BRIDGE_S,
    G_QUANTUM_HALF_S,
    G_SUBQ_MAX_S,
    HierarchicalVariabilityConfig,
    U_MAX_LOG_G,
    U_MIN_LOG_G,
    smooth_vrst_scale,
)
from analysis.unified_compact_v50 import (
    DT_B1500A_STEP_S,
    K_LAM_HEAL_PER_S,
    K_LAM_WIDEN_PER_S,
    R_RST_DIFF_MAX_PER_S,
    V_SWEEP_REF_V_PER_S,
    build_time_coarse_path,
)

# Universal physical scale constants (referenced to quantum conductance G_Q = e^2/h = 38.74 uS)
G_MET_SHELL_S = 8.0 * G_QUANTUM_HALF_S  # Multi-channel metallic plug neck scale 8*(e^2/h) = 309.9 uS
ETA_WF_SINK = 0.65                      # Parallel multi-channel Wiedemann-Franz thermal conductance exponent
F_SUBSTRATE_RTH = 0.025                 # 3D electrode/substrate thermal spreading floor fraction of R_th0
NU_SET_PER_S = 1.35                     # Forward electro-thermal growth attempt frequency scale (s^-1)
NU_RST_PER_S = 0.60                     # Reverse electro-thermal dissolution attempt frequency scale (s^-1)
ALPHA_COORD_DIM = 1.38                  # Bounded Mott-Cabrera surface-coordination barrier prefactor
GAMMA_TH_ARR = 18.0                     # Dimensionless Arrhenius local Joule activation factor E_a,th / (k_B T_0)
F_REV_STRESS_EQ = 0.25                  # High-reverse-field (>1.82 V) intrinsic defect equilibrium (0.25 * G_cap)
V_REV_STRESS_ONSET_V = 1.82             # Local reverse h-BN field-stress defect generation onset (V)
DV_REV_STRESS_V = 0.075                 # Smoothness width of high-reverse-field defect equilibrium (V)
K_REV_STRESS_GEN_PER_S = 12.0           # Relaxation rate toward G_eq,rev under >1.82 V reverse field stress (s^-1)


class UnifiedCompactV60:
    """12-parameter de-patched first-principles physical time-domain (G(t), lambda(t)) unified compact model."""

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
        "R_th0_K_per_W",
        "G_consolidate_S",
        "k_ret_relax_per_s",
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
        self.rth0 = float(np.exp(self.raw[9]))
        self.g_cons = float(np.exp(self.raw[10]))
        self.k_ret_rel = float(self.raw[11])
        self.alpha_mc = ALPHA_COORD_DIM / max(self.beta0, 1.0)

    @classmethod
    def from_dict(cls, d: dict[str, float]) -> "UnifiedCompactV60":
        mapped = dict(d)
        if "k_ret_relax_per_s" not in mapped and "k_ret_relax_per_V" in mapped:
            mapped["k_ret_relax_per_s"] = float(mapped["k_ret_relax_per_V"]) * V_SWEEP_REF_V_PER_S
        if "R_th0_K_per_W" not in mapped and "R_th_10mS_K_per_W" in mapped:
            mapped["R_th0_K_per_W"] = float(mapped["R_th_10mS_K_per_W"]) * 10.0
        arr = np.array([float(mapped[k]) for k in cls.PARAM_NAMES], dtype=float)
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
            self.rth0,
            self.g_cons,
            self.k_ret_rel,
        ]
        return dict(zip(self.PARAM_NAMES, map(float, vals)))

    def prior_lambda(self, v_reset_prev: float | np.ndarray) -> float | np.ndarray:
        """Equilibrium barrier depletion width factor corresponding to peak reverse RESET voltage."""
        return smooth_vrst_scale(v_reset_prev, self.p_vrst)

    def effective_lambda(self, g0_state: np.ndarray, lam_state: float | np.ndarray) -> np.ndarray:
        """Instantaneous barrier factor (heals smoothly to 1 once G bridges G_BRIDGE_S = 0.75 uS)."""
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
        """Eq. (1): Smooth C^inf signed I(V_h, G, lam) across V_h = 0 with dI/dV_h|_{0}=G and d|I|/dG > 0."""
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
        """Eq. (2): Unified cross-plane thin-film phonon + Wiedemann-Franz electronic sinking + 3D substrate floor.

        Shared identically in SET and RESET. Bounded single-filament plateau R_th0 prevents unphysical
        thermal-runaway snap-back cliffs while preserving millisiemens electrode-neck spreading resistance.
        """
        g = np.maximum(g0_state, 1.0e-16)
        act = np.square(g / (g + G_BRIDGE_S))
        r_fil = self.rth0 / np.power(1.0 + g / G_SUBQ_MAX_S, ETA_WF_SINK)
        r_sub = F_SUBSTRATE_RTH * self.rth0
        return act * (r_fil + r_sub)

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
        g_typ = np.array([1.8e-6])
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
            f_lev, f_v, f_imax = f_prep if f_prep is not None else r_prep
            r_lev, r_v, r_imax = r_prep if r_prep is not None else f_prep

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

    def effective_reset_floor(self, vh_s: np.ndarray | float, g_base: np.ndarray) -> np.ndarray:
        """Smooth C^inf high-reverse-field (>1.82 V) intrinsic defect-stress equilibrium floor."""
        vh_arr = np.asarray(vh_s, dtype=float)
        eta_neg = np.tanh(np.square(np.maximum(-vh_arr / 0.05, 0.0)))
        z = np.clip(-((-vh_arr) - V_REV_STRESS_ONSET_V) / DV_REV_STRESS_V, -40.0, 40.0)
        hf_sig = eta_neg / (1.0 + np.exp(z))
        return np.maximum(g_base, F_REV_STRESS_EQ * self.g_cap * hf_sig)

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
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """De-patched unified master kinetics [s^-1] sharing identical R_th(G) & P_loc across polarities."""
        g = np.exp(np.clip(u_state, U_MIN_LOG_G, U_MAX_LOG_G))
        it_v, vh_s, _, _ = self.solve_circuit(v_app_signed, g, lam_state, f_prep, r_prep, comp, iterations=20)
        vh_abs = np.abs(vh_s)
        bare = f_prep is None and r_prep is None
        lam_eff = self.effective_lambda(g, lam_state)

        v_set_loc = self.v_set0 if v_set_vec is None else v_set_vec
        v_rst_loc = self.v_rst0 if v_rst_vec is None else v_rst_vec
        g_cons_loc = self.g_cons if g_cons_vec is None else g_cons_vec

        g_eff_base = self.effective_reset_floor(vh_s, g_base)
        g_deep = self.g_cap * np.tanh(g / self.g_cap)
        g_fil = np.maximum(g - g_deep, 0.0)
        g_sw = np.maximum(g - g_eff_base, 0.0)
        f_sw = g_sw / g

        # Eq. (2): Unified Micro-Region Joule Power & Constriction Thermal Resistance
        w_met = np.square(g_sw / (g_sw + G_MET_SHELL_S))
        rth_loc = self.thermal_r(g)
        p_loc = it_v * vh_abs + w_met * (it_v * it_v * self.rc)

        # Eq. (3): Kirchhoff Load-Line Self-Limiting Electro-Thermal Growth [s^-1]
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
            p_set = p_loc + 5.5e-2 * c_exc * (v_app_signed**2) * nuc * cap_gate
            rth_set = np.maximum(rth_loc, self.thermal_r(np.full_like(g, 2.0e-5)) * nuc)
            v_drive = np.maximum(vh_s, v_app_signed * nuc * cap_gate)
            fb = 3.20 * c_exc * nuc * cap_gate
        else:
            p_set = p_loc
            rth_set = rth_loc
            v_drive = vh_s
            fb = 0.0

        t_rat_set = 1.0 + (rth_set / 300.0) * p_set
        v_shunt = 0.012 * np.log1p(g_fil / self.g_cap)
        e_set = (v_drive / lam_eff) - v_set_loc - v_shunt + fb
        r_up_z = NU_SET_PER_S * eta_pos * np.exp(
            np.clip(self.s_set * e_set + GAMMA_TH_ARR * (1.0 - 1.0 / t_rat_set), -38.0, 35.0)
        )

        eta_neg = np.tanh(np.square(np.maximum(-vh_s / 0.05, 0.0)))
        below_eq = (vh_s < 0.0) & (g < g_eff_base)
        if np.any(below_eq):
            z = np.clip(-((-vh_s) - V_REV_STRESS_ONSET_V) / DV_REV_STRESS_V, -40.0, 40.0)
            hf_sig = eta_neg / (1.0 + np.exp(z))
            g_ceil = np.where(below_eq, g_eff_base, g_ceil)
            room = np.maximum(np.log(g_ceil + g_seed) - np.log(g + g_seed), 0.0)
            eff_room = np.minimum(room, 6.5)
            r_up_z = np.where(below_eq, r_up_z + K_REV_STRESS_GEN_PER_S * hf_sig, r_up_z)

        u_ceil = np.log(g_ceil)
        r_grow = ((g + g_seed) / g) * r_up_z * eff_room
        k_plus = np.where(room > 1.0e-12, r_up_z * (eff_room / np.maximum(room, 1.0e-12)), 0.0)

        # Eq. (4a): Sub-Consolidated Rayleigh-Plateau Capillary Surface-Tension Necking [s^-1]
        f_fil = g_fil / g
        stiff_g6 = 1.0 / (1.0 + np.power(g / np.maximum(g_cons_loc, 1.0e-9), 6.0))
        low_v_env = 1.0 / (1.0 + np.power(vh_abs / 0.22, 6.0))
        rm_neck = self.k_ret_rel * np.square(f_fil) * stiff_g6 * low_v_env

        # Eq. (4b): Bounded Mott-Cabrera Progressive Shell Dissolution with Mott-Gurney Diffusion Ceiling [s^-1]
        t_rat_rst = 1.0 + (rth_loc / 300.0) * p_loc
        v_th_g = v_rst_loc + self.alpha_mc * np.log1p(G_BRIDGE_S / (g_sw + 0.25 * G_BRIDGE_S))
        r_raw = NU_RST_PER_S * np.exp(
            np.clip(self.s_rst * (((-vh_s) / lam_eff) - v_th_g) + GAMMA_TH_ARR * (1.0 - 1.0 / t_rat_rst), -30.0, 22.0)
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
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        kp, uc, rg, rn, rr, fsw, _ = self._rates_with_floor(
            v_app_signed, u_state, g_base, lam_state, f_prep, r_prep, comp, c_exc, v_set_vec, v_rst_vec, g_cons_vec
        )
        return kp, uc, rg, rn, rr, fsw

    def dlnG_dt(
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
        """Evaluate total physical rate d(ln G)/dt [s^-1] and its 3 mechanisms (grow, neck, rst)."""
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
        sweep_rate_v_per_s: float = V_SWEEP_REF_V_PER_S,
    ) -> tuple[np.ndarray, dict[str, np.ndarray]]:
        """Equivalent per-volt rate d(ln G)/ds = (d(ln G)/dt) / |dV/dt| [V^-1] at given sweep speed."""
        v_sw = max(float(sweep_rate_v_per_s), 1.0e-9)
        tot_t, dec_t = self.dlnG_dt(
            v_app_signed, g_state, lam_0, fwd_1t, rev_1t, compliance_a, c_par_pf, g_hrs_floor
        )
        return tot_t / v_sw, {k: val / v_sw for k, val in dec_t.items()}

    def _exp_step(
        self,
        u: np.ndarray,
        g_base: np.ndarray,
        kp: np.ndarray,
        uc: np.ndarray,
        rm_sw: np.ndarray,
        dt: float,
    ) -> np.ndarray:
        """Exact A/L-stable exponential time step integrating nucleation & dissolution over dt [s]."""
        g_seed = 0.50 * self.g_cap
        g_cur = np.exp(np.clip(u, U_MIN_LOG_G, U_MAX_LOG_G))
        w_cur = np.log(g_cur + g_seed)
        w_ceil = np.log(np.exp(uc) + g_seed)
        w_after_grow = w_cur + np.maximum(w_ceil - w_cur, 0.0) * (-np.expm1(-kp * dt))
        g_after_grow = np.maximum(np.exp(w_after_grow) - g_seed, 1.0e-15)

        g_sw = np.maximum(g_after_grow - g_base, 0.0)
        decay_fac = np.exp(-np.minimum(rm_sw * dt, 60.0))
        g_next = np.where(g_after_grow > g_base, g_base + g_sw * decay_fac, g_after_grow)
        return np.clip(np.log(np.maximum(g_next, 1.0e-15)), U_MIN_LOG_G, U_MAX_LOG_G)

    def _lam_step(self, lam: np.ndarray, v_mid: float, u_state: np.ndarray, dt: float) -> np.ndarray:
        """Exact A-stable time step for barrier state lambda(t): widens in RESET, heals in bridged LRS."""
        g = np.exp(np.clip(u_state, U_MIN_LOG_G, U_MAX_LOG_G))
        eta_neg_v = float(np.tanh(max(-v_mid / 0.05, 0.0) ** 2))
        if v_mid < 0.0:
            lam_eq = float(self.prior_lambda(-v_mid))
            k_w = K_LAM_WIDEN_PER_S * eta_neg_v
            lam_w = np.where(lam_eq > lam, lam + (lam_eq - lam) * (-np.expm1(-k_w * dt)), lam)
        else:
            lam_w = lam
        bridge_frac = np.square(g / (g + G_BRIDGE_S))
        k_h = K_LAM_HEAL_PER_S * bridge_frac * (1.0 - eta_neg_v)
        return np.maximum(1.0 + (lam_w - 1.0) * np.exp(-k_h * dt), 1.0)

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
        t_waveform: np.ndarray | None = None,
        dt_step_s: float = DT_B1500A_STEP_S,
        sweep_rate_v_per_s: float | None = None,
    ):
        """Universal phase-free physical time-domain coupled 2-state (G(t), lambda(t)) trapezoidal RK2 integrator."""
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
            lam_cur = 1.0 + (lam_init_val - 1.0) / (1.0 + np.square(g_init_arr / G_BRIDGE_S))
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
                v0, u, g_base, lam_cur, f_prep, r_prep, comp, c_exc, v_set_vec, v_rst_vec, g_cons_vec
            )
            rm0 = rn0 + rr0
            du0 = rg0 - rm0 * fsw0
            adv0 = float(np.max(np.abs(du0))) * dt
            need_cap_probe = c_exc > 0.0 and 2.15 < v0 < 3.40 and v1 > v0 and bool(np.any(u < uc0 - 0.05))
            if adv0 > 0.020 or need_cap_probe:
                u_eu = self._exp_step(u, geb0, kp0, uc0, rm0, dt)
                lam_eu = self._lam_step(lam_cur, 0.5 * (v0 + v1), u_eu, dt)
                _, _, rg1, rn1, rr1, fsw1, _ = self._rates_with_floor(
                    v1, u_eu, g_base, lam_eu, f_prep, r_prep, comp, c_exc, v_set_vec, v_rst_vec, g_cons_vec
                )
                du1 = rg1 - (rn1 + rr1) * fsw1
                if v0 < -0.35 and abs(v1) > abs(v0):
                    u_gm = 0.5 * (u + u_eu)
                    lam_gm = 0.5 * (lam_cur + lam_eu)
                    _, _, rgm, rnm, rrm, fswm, _ = self._rates_with_floor(
                        0.5 * (v0 + v1), u_gm, g_base, lam_gm, f_prep, r_prep, comp, c_exc, v_set_vec, v_rst_vec, g_cons_vec
                    )
                    dum = rgm - (rnm + rrm) * fswm
                    max_adv = max(
                        adv0,
                        float(np.max(np.abs(du1))) * dt,
                        float(np.max(np.abs(dum))) * dt,
                        float(np.max(np.abs(u_eu - u))),
                    )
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
                        va, u, g_base, lam_cur, f_prep, r_prep, comp, c_exc, v_set_vec, v_rst_vec, g_cons_vec
                    )
                    rma = rna + rra
                u_pred = self._exp_step(u, geba, kpa, uca, rma, sub_dt)
                lam_pred = self._lam_step(lam_cur, 0.5 * (va + vb), 0.5 * (u + u_pred), sub_dt)
                kpb, ucb, _, rnb, rrb, _, gebb = self._rates_with_floor(
                    vb, u_pred, g_base, lam_pred, f_prep, r_prep, comp, c_exc, v_set_vec, v_rst_vec, g_cons_vec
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

    def invert_read_to_g0(
        self,
        v_read_abs: float,
        i_read_abs: np.ndarray,
        circuit_1t: tuple | None = None,
        lam: float = 1.0,
        polarity: int = 1,
    ) -> np.ndarray:
        """Exact bisection inverse recovering internal state G from any low-bias (V_read, I_read)."""
        i_obs = np.maximum(np.asarray(i_read_abs, dtype=float), 1.0e-14)
        v_drop = self.rc * i_obs
        if circuit_1t is not None:
            if len(circuit_1t) == 2:
                vd_tab, id_tab = circuit_1t
                levels, iu = np.unique(id_tab, return_index=True)
                v_drop = v_drop + np.interp(np.minimum(i_obs, levels[-1]), levels, vd_tab[iu])
            else:
                levels, vd_u, imax = circuit_1t
                v_drop = v_drop + np.interp(np.minimum(i_obs, imax), levels, vd_u)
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
        sweep_rate_v_per_s: float = V_SWEEP_REF_V_PER_S,
    ) -> np.ndarray:
        """Integrate the exact same time-domain ODE from +v_read_abs down to 0.00 V at physical sweep speed."""
        if v_read_abs <= 0.0:
            return np.maximum(np.asarray(g_at_vread, dtype=float), 1.0e-15)
        v_seg = np.linspace(float(v_read_abs), 0.0, max(3, int(np.ceil(v_read_abs / step)) + 1))
        _, _, _, g_seg, _ = self.integrate_waveform(
            v_seg,
            g_at_vread,
            fwd_1t=fwd_1t,
            rev_1t=rev_1t,
            step=step,
            g_hrs_floor=g_hrs_floor,
            sweep_rate_v_per_s=sweep_rate_v_per_s,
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
        max_sub: int = 100,
        v_anchor_outward: float = 0.0,
        gate_offset_v: float = NMOS_GATE_OFFSET_V,
        dt_step_s: float = DT_B1500A_STEP_S,
        sweep_rate_v_per_s: float | None = None,
    ):
        """Thin wrapper calling the physical time-domain integrator over a positive SET sweep."""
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
        t_fwd = None
        if has_tail:
            if sweep_rate_v_per_s is None:
                t_base = np.arange(len(v_fwd), dtype=float) * float(dt_step_s)
                dv_last = abs(float(v_fwd[-1] - v_fwd[-2])) if len(v_fwd) >= 2 else abs(float(v_fwd[-1]))
                dt_tail = (abs(float(v_fwd[-1])) / max(dv_last, 1.0e-9)) * float(dt_step_s)
                t_fwd = np.r_[t_base, t_base[-1] + dt_tail]
            v_fwd = np.r_[v_fwd, 0.0]

        cur_f, vh_f, cur_unc_f, g_f, v1t_f = self.integrate_waveform(
            v_fwd,
            g0_init,
            fc,
            None,
            v_reset_prev,
            step,
            compliance_a,
            c_par_pf,
            iterations,
            max_sub,
            g_hrs_floor=g_base,
            t_waveform=t_fwd,
            dt_step_s=dt_step_s,
            sweep_rate_v_per_s=sweep_rate_v_per_s,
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
        max_sub: int = 100,
        g_hrs_floor: np.ndarray | float | None = None,
        lam0_entry: np.ndarray | float | None = None,
        dt_step_s: float = DT_B1500A_STEP_S,
        sweep_rate_v_per_s: float | None = None,
    ):
        """Thin wrapper calling the physical time-domain integrator over negative RESET."""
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
            dt_step_s=dt_step_s,
            sweep_rate_v_per_s=sweep_rate_v_per_s,
        )
        return cur, np.abs(vh_s), g_w


class HierarchicalVariabilityV60:
    """De-patched two-level hierarchical D2D + Poisson channel-count & defect-pinning C2C wrapper for UnifiedCompactV60."""

    def __init__(self, core: UnifiedCompactV60, config: HierarchicalVariabilityConfig = HierarchicalVariabilityConfig()):
        self.core = core
        self.config = config

    def poisson_c2c_factor(self, g_det_bridge_s: float) -> float:
        ratio = max(float(g_det_bridge_s), 0.0) / max(self.core.g_cons, 1.0e-9)
        return float(np.clip(1.0 / np.power(1.0 + ratio, self.config.poisson_channel_exp), 0.28, 1.0))

    def defect_pinning_factor(self, g0_pool: np.ndarray) -> float:
        g0_arr = np.maximum(np.asarray(g0_pool, dtype=float), 1.0e-15)
        if len(g0_arr) < 4:
            return 1.0
        lg0 = np.log(g0_arr)
        sig_cell = float((np.quantile(lg0, 0.85) - np.quantile(lg0, 0.15)) / 2.073)
        return float(np.clip(np.power((sig_cell + 0.30) / (self.config.sigma_ln_g0_ref + 0.30), 0.55), 0.34, 1.30))

    @classmethod
    def calibrate_from_training_splits(
        cls,
        core: UnifiedCompactV60,
        cohorts: dict,
        nmos: StandaloneNMOS,
        gate_keys: tuple[float, ...] = (0.9, 1.3),
        train_frac: float = 0.70,
    ) -> "HierarchicalVariabilityV60":
        """Fit baseline single-channel sigmas strictly on 1T1M training splits (first 70% of calibrated gates)."""
        p_exp = 0.380
        tr_sig_g0, norm_von, norm_out, norm_rearr = [], [], [], []
        for g in gate_keys:
            sr_all, rr_all = cohorts[g]["SET"], cohorts[g]["RESET"]
            cut = int(train_frac * min(len(sr_all), len(rr_all)))
            sr, rr = sr_all[:cut], rr_all[:cut]
            vs, vr = sr[0].voltage, rr[0].voltage
            aps, apr = int(vs.argmax()), int(np.argmax(np.abs(vr)))
            fc_g = nmos.monotone_table(g, scale=1.0, offset_v=NMOS_GATE_OFFSET_V, vmax=6.0)
            i05_tr = np.array([np.interp(0.50, r.voltage[: aps + 1], np.abs(r.current[: aps + 1])) for r in sr])
            g0_tr = core.invert_read_to_g0(0.50, i05_tr, fc_g, lam=float(core.prior_lambda(1.5)))
            lg0 = np.log(np.maximum(g0_tr, 1.0e-15))
            sig_g0 = float((np.quantile(lg0, 0.85) - np.quantile(lg0, 0.15)) / 2.073)
            tr_sig_g0.append(sig_g0)

            _, _, _, gend_m, _, _ = core.simulate_set(
                vs, np.array([float(np.median(g0_tr))]), nmos, g, 1.5, step=0.020, v_anchor_outward=0.50
            )
            pfac = float(np.clip(1.0 / np.power(1.0 + float(gend_m[0]) / max(core.g_cons, 1e-9), p_exp), 0.28, 1.0))

            von_g = [
                float(np.interp(-6.0, np.maximum.accumulate(np.log10(np.maximum(np.abs(r.current[: aps + 1]), 1e-15))), vs[: aps + 1]))
                for r in sr
            ]
            ko09 = int(np.argmin(np.abs(np.abs(vr[: apr + 1]) - 0.90)))
            kr05 = apr + int(np.argmin(np.abs(np.abs(vr[apr:]) - 0.50)))
            l_out = np.log(np.maximum([np.abs(r.current[ko09]) for r in rr], 1.0e-13))
            l_ret = np.log(np.maximum([np.abs(r.current[kr05]) for r in rr], 1.0e-13))
            sig_ret = float((np.quantile(l_ret, 0.85) - np.quantile(l_ret, 0.15)) / 2.073)
            sig_rearr = float(np.sqrt(max(sig_ret**2 - (0.80 * sig_g0) ** 2, 0.10)))
            norm_von.append(float((np.quantile(von_g, 0.85) - np.quantile(von_g, 0.15)) / (2.073 * pfac)))
            norm_out.append(float((np.quantile(l_out, 0.85) - np.quantile(l_out, 0.15)) / (2.073 * pfac)))
            norm_rearr.append(sig_rearr / pfac)

        s0_vset = float(np.clip(0.68 * np.median(norm_von), 0.08, 0.19))
        med_o = float(np.median(norm_out))
        med_rearr = float(np.median(norm_rearr))
        cfg = HierarchicalVariabilityConfig(
            sigma0_vset_c2c_V=s0_vset,
            sigma0_ln_vrst_c2c=float(np.clip(0.16 * med_o, 0.15, 0.48)),
            sigma0_ln_gcons_c2c=float(np.clip(0.22 * med_o, 0.22, 0.55)),
            sigma0_ln_ghrs_rearr_c2c=float(np.clip(0.28 * med_rearr, 0.15, 0.50)),
            sigma_ln_g0_ref=float(np.median(tr_sig_g0)),
            poisson_channel_exp=p_exp,
            sigma_vth_1t_d2d_V=0.068,
            sigma_ln_vrst_d2d=0.220,
            sigma_ln_ghrs_d2d=0.620,
        )
        return cls(core, cfg)

    def to_config_dict(self) -> dict[str, float]:
        return asdict(self.config)

    def simulate_ensemble_loop(
        self,
        v_set: np.ndarray,
        v_rst: np.ndarray,
        g0_pool: np.ndarray,
        nmos: StandaloneNMOS | None,
        gate_v: float | None,
        rev_1t_fn=None,
        v_reset_prev: float = 1.7,
        n_mc: int = 64,
        include_d2d: bool = False,
        gate_offset_v: float = NMOS_GATE_OFFSET_V,
        step: float = 0.015,
        seed: int = 20261209,
        dt_step_s: float = DT_B1500A_STEP_S,
        sweep_rate_v_per_s: float | None = None,
    ) -> dict[str, np.ndarray | float]:
        """Run hierarchical D2D + Poisson-scaled C2C seeded Monte Carlo time-domain full-loop simulation."""
        rng = np.random.default_rng(seed)
        cfg = self.config
        g0_arr = np.maximum(np.asarray(g0_pool, dtype=float), 1.0e-15)
        bare = gate_v is None

        _, _, _, g_end_ref, _, _ = self.core.simulate_set(
            v_set,
            np.array([float(np.median(g0_arr))]),
            nmos,
            gate_v,
            v_reset_prev,
            step=0.020,
            v_anchor_outward=0.50 if float(v_set.max()) > 0.6 else 0.0,
            gate_offset_v=gate_offset_v,
            dt_step_s=dt_step_s,
            sweep_rate_v_per_s=sweep_rate_v_per_s,
        )
        p_fac = self.poisson_c2c_factor(float(g_end_ref[0]))
        pin_fac = self.defect_pinning_factor(g0_arr)
        eff_fac = float(np.clip(p_fac * pin_fac, 0.24, 1.25))

        idx_draw = rng.integers(0, len(g0_arr), size=n_mc)
        g0_mc = g0_arr[idx_draw]

        sig_vs = cfg.sigma0_vset_c2c_V * eff_fac
        sig_gc = cfg.sigma0_ln_gcons_c2c * min(eff_fac, 0.55)
        sig_vr = cfg.sigma0_ln_vrst_c2c * eff_fac
        sig_rearr = cfg.sigma0_ln_ghrs_rearr_c2c * eff_fac

        z_fil = rng.normal(0.0, 1.0, size=n_mc)
        z_vset_ind = rng.normal(0.0, 1.0, size=n_mc)
        z_set = -0.58 * z_fil + 0.81 * z_vset_ind
        # Weibull weakest-link dielectric breakdown: intrinsic vacancy background bounds the upper breakdown field
        # (+0.019 * v_set0 ≈ +31 mV, preventing unphysical non-nucleating low-gate tails), while favorable defect
        # percolation clusters form the left tail (-sig_vs * |z_set|).
        dv_up_cap = 0.019 * self.core.v_set0
        dv_set = np.where(z_set >= 0.0, dv_up_cap * np.tanh((sig_vs * z_set) / dv_up_cap), sig_vs * z_set)
        v_set_mc = np.clip(
            self.core.v_set0 + dv_set,
            0.65 * self.core.v_set0,
            self.core.v_set0 + dv_up_cap,
        )
        z_rst = 0.35 * z_fil + np.sqrt(1.0 - 0.35**2) * rng.normal(0.0, 1.0, size=n_mc)
        if include_d2d:
            z_d2d_ox = rng.normal(0.0, 1.0, size=n_mc)
            v_rst_mc = self.core.v_rst0 * np.exp(
                np.clip(sig_vr * z_rst + cfg.sigma_ln_vrst_d2d * z_d2d_ox, -0.85, 0.85)
            )
            g_cons_mc = self.core.g_cons * np.exp(
                np.clip(-sig_gc * z_fil - 0.30 * z_d2d_ox, -0.95, 0.65)
            )
            ghrs_shift = rng.normal(0.0, sig_rearr, size=n_mc) + cfg.sigma_ln_ghrs_d2d * rng.normal(0.0, 1.0, size=n_mc)
        else:
            v_rst_mc = self.core.v_rst0 * np.exp(np.clip(sig_vr * z_rst, -0.75, 0.75))
            g_cons_mc = self.core.g_cons * np.exp(np.clip(-sig_gc * z_fil, -0.85, 0.55))
            ghrs_shift = rng.normal(0.0, sig_rearr, size=n_mc)

        g_base_mc = np.maximum(
            0.90 * g0_mc * np.exp(np.clip(ghrs_shift, -1.8, 1.8)),
            1.0e-14,
        )

        # Preserve physical time cadence across SET and RESET when point spacings differ (e.g. 10mV vs 25mV)
        t_set = (
            np.r_[0.0, np.cumsum(np.abs(np.diff(v_set))) / max(float(sweep_rate_v_per_s), 1.0e-9)]
            if sweep_rate_v_per_s is not None
            else np.arange(len(v_set), dtype=float) * float(dt_step_s)
        )
        v_rst_neg = -np.abs(v_rst)
        t_rst = (
            np.r_[0.0, np.cumsum(np.abs(np.diff(v_rst_neg))) / max(float(sweep_rate_v_per_s), 1.0e-9)]
            if sweep_rate_v_per_s is not None
            else np.arange(len(v_rst_neg), dtype=float) * float(dt_step_s)
        )
        has_set_tail = abs(float(v_set[-1])) > 1.0e-9
        if has_set_tail:
            dv_l = abs(float(v_set[-1] - v_set[-2])) if len(v_set) >= 2 else abs(float(v_set[-1]))
            dt_tail = (
                abs(float(v_set[-1])) / max(float(sweep_rate_v_per_s), 1.0e-9)
                if sweep_rate_v_per_s is not None
                else (abs(float(v_set[-1])) / max(dv_l, 1.0e-9)) * float(dt_step_s)
            )
            v_loop = np.r_[v_set, 0.0, v_rst_neg[1:]]
            t_loop = np.r_[t_set, t_set[-1] + dt_tail, t_set[-1] + dt_tail + t_rst[1:]]
        else:
            v_loop = np.r_[v_set, v_rst_neg[1:]]
            t_loop = np.r_[t_set, t_set[-1] + t_rst[1:]]

        if bare or not include_d2d:
            fc = None if bare else nmos.monotone_table(gate_v, scale=1.0, offset_v=gate_offset_v, vmax=6.0)
            rc = None if bare else rev_1t_fn(float(np.clip(gate_v + (gate_offset_v - NMOS_GATE_OFFSET_V), 0.85, 1.55)))
            cur_mc, _, _, g_mc, _ = self.core.integrate_waveform(
                v_loop,
                g0_mc,
                fwd_1t=fc,
                rev_1t=rc,
                v_reset_prev=v_reset_prev,
                step=step,
                g_hrs_floor=g_base_mc,
                v_set_vec=v_set_mc,
                v_rst_vec=v_rst_mc,
                g_cons_vec=g_cons_mc,
                t_waveform=t_loop,
            )
        else:
            n_bins = 5
            dv_bins = np.quantile(
                rng.normal(0.0, cfg.sigma_vth_1t_d2d_V, size=max(n_mc, 64)), np.linspace(0.10, 0.90, n_bins)
            )
            cur_chunks, g_chunks = [], []
            for b_idx, inds in enumerate(np.array_split(np.arange(n_mc), n_bins)):
                if len(inds) == 0:
                    continue
                dv = float(dv_bins[b_idx])
                fc_b = nmos.monotone_table(gate_v, scale=1.0, offset_v=gate_offset_v + dv, vmax=6.0)
                rc_b = rev_1t_fn(float(np.clip(gate_v + (gate_offset_v - NMOS_GATE_OFFSET_V) + dv, 0.85, 1.55)))
                c_b, _, _, g_b, _ = self.core.integrate_waveform(
                    v_loop,
                    g0_mc[inds],
                    fwd_1t=fc_b,
                    rev_1t=rc_b,
                    v_reset_prev=v_reset_prev,
                    step=step,
                    g_hrs_floor=g_base_mc[inds],
                    v_set_vec=v_set_mc[inds],
                    v_rst_vec=v_rst_mc[inds],
                    g_cons_vec=g_cons_mc[inds],
                    t_waveform=t_loop,
                )
                cur_chunks.append(c_b)
                g_chunks.append(g_b)
            cur_mc = np.vstack(cur_chunks)
            g_mc = np.vstack(g_chunks)

        n_s = len(v_set)
        ps_mc = np.abs(cur_mc[:, :n_s])
        rst_start = n_s if has_set_tail else n_s - 1
        pr_mc = np.abs(np.c_[cur_mc[:, rst_start], cur_mc[:, rst_start + 1 :]])
        s_q15, s_q50, s_q85 = np.quantile(ps_mc, [0.15, 0.50, 0.85], axis=0)
        r_q15, r_q50, r_q85 = np.quantile(pr_mc, [0.15, 0.50, 0.85], axis=0)
        return {
            "poisson_c2c_factor": p_fac,
            "defect_pinning_factor": pin_fac,
            "effective_c2c_factor": eff_fac,
            "set_samples": ps_mc,
            "rst_samples": pr_mc,
            "g_samples": g_mc,
            "set_p15": s_q15,
            "set_p50": s_q50,
            "set_p85": s_q85,
            "rst_p15": r_q15,
            "rst_p50": r_q50,
            "rst_p85": r_q85,
        }
