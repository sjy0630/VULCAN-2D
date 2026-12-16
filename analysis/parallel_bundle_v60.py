"""Parallel sub-filament model on UnifiedCompactV60.

The historical four C2C amplitudes are accompanied by fixed structural
assumptions and wafer priors. The three-state RTN refresh probability is
a reference value, not an independently measured trap switching rate.
Finite endurance runs report drift diagnostics, not proof of stationarity.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import math
import numpy as np

from analysis.et_two_channel_model import StandaloneNMOS
from analysis.unified_compact_v44 import NMOS_GATE_OFFSET_V
from analysis.unified_compact_v49 import (
    G_BRIDGE_S,
    G_QUANTUM_HALF_S,
    G_SUBQ_MAX_S,
    U_MAX_LOG_G,
    U_MIN_LOG_G,
)
from analysis.unified_compact_v50 import DT_B1500A_STEP_S, R_RST_DIFF_MAX_PER_S
from analysis.unified_compact_v60 import (
    DV_REV_STRESS_V,
    GAMMA_TH_ARR,
    G_MET_SHELL_S,
    K_REV_STRESS_GEN_PER_S,
    NU_RST_PER_S,
    NU_SET_PER_S,
    UnifiedCompactV60,
    V_REV_STRESS_ONSET_V,
)

# Universal sub-channel structural constants (derived from G_Q = e^2/h and G_met_shell / G_Q = 8)
M_DEFAULT_SITES = 8
G_MIN_SITE_S = 2.5e-13                  # Single-site deep-dielectric floor (8 * 0.25 pS = 2.0 pS)
G_AUTO_ENDURANCE_FLOOR_1T1M_S = 1.6e-11 # Universal autonomous endurance dielectric floor across all 1T1M gates (16 pS)
F_COL_STERIC_SUBQ = 0.35                # Single atomic defect-column steric neck fraction of G_subq (1.12 uS)
I_SINTER_COALESCE_A = 2.5e-4            # High-current (>250 uA) 3D metallic plug coalescence scale (Bare 1M)
E_SET_ORDER_ANCHOR = 1.02               # Order-statistic anchor centering min_{m=1..8} V_set,m on v_set0
E_RST_ORDER_ANCHOR = 0.08               # Order-statistic anchor centering active sub-channel V_rst,m on v_rst0
E_CONS_ORDER_ANCHOR = 0.45              # Order-statistic anchor centering active sub-channel G_cons,m on g_cons


@dataclass(frozen=True)
class ParallelBundleConfig:
    """Minimal 4-parameter C2C stochastic bundle config (+ frozen v6.0 D2D wafer priors)."""

    # --- 4 Irreducible Calibrated C2C Stochastic Parameters (training splits only) ---
    delta_u_jump_lnG: float = 0.60      # Elementary single-subchannel Compound-Poisson log-conductance jump quantum
    sigma_site: float = 0.96            # Dimensionless atomic coordination barrier dispersion across M defect columns
    kappa_crowd: float = 1.38           # Dimensionless sibling-filament thermal crosstalk / current-crowding factor
    sigma_rtn_lnG: float = 0.28         # Per-subchannel reversible trap telegraph log-conductance amplitude

    # --- Fixed Structural / Analytical Constants ---
    n_sites: int = M_DEFAULT_SITES      # Number of parallel candidate defect columns (G_met_shell / G_Q = 8)
    rtn_flip_prob_20ms: float = 0.3468  # Legacy name: probability of resampling (not necessarily changing) the trap
    enable_coalescence: bool = True     # Zero-parameter lateral sub-filament neck coalescence above 2*G_subq

    # --- Frozen Wafer/Array D2D Structural Priors (unchanged from UnifiedCompactV60) ---
    sigma_vth_1t_d2d_V: float = 0.068
    sigma_ln_vrst_d2d: float = 0.220
    sigma_ln_ghrs_d2d: float = 0.600

    # Independent mechanism controls for matched experiments. These Boolean
    # switches are never fitted. The legacy master flag gates the six neck terms.
    neck_floor: bool = True
    neck_heat: bool = True
    neck_crowding: bool = True
    neck_transfer: bool = True
    neck_shared_loss: bool = True
    neck_rtn: bool = True
    high_field_floor: bool = True
    thermal_crosstalk: bool = True
    observe_rtn: bool = True
    stress_recovery: bool = True       # reversible deep contribution after local high-field activation


class ParallelBundleStochasticV60:
    """Parallel sub-filament fiber-bundle birth-death-rupture Markov engine wrapping frozen UnifiedCompactV60."""

    def __init__(self, core: UnifiedCompactV60, config: ParallelBundleConfig = ParallelBundleConfig()):
        if not isinstance(config.n_sites, (int, np.integer)) or config.n_sites < 1:
            raise ValueError("n_sites must be a positive integer")
        if not 0.0 <= config.rtn_flip_prob_20ms <= 1.0:
            raise ValueError("rtn_flip_prob_20ms must be in [0, 1]")
        self.core = core
        self.config = config

    def to_config_dict(self) -> dict[str, float | int | bool]:
        return asdict(self.config)

    def c2c_parameter_count(self) -> int:
        return 4

    @staticmethod
    def effective_channel_count(g_mat: np.ndarray) -> np.ndarray:
        """Participation ratio K_eff(g) = (sum_m g_m)^2 / sum_m g_m^2 in [1, M]."""
        gm = np.maximum(np.asarray(g_mat, dtype=float), 1.0e-18)
        g_tot = np.sum(gm, axis=-1, keepdims=True)
        w = gm / np.maximum(g_tot, 1.0e-18)
        return 1.0 / np.maximum(np.sum(np.square(w), axis=-1), 1.0e-12)

    def canonical_bundle_from_total_g(self, g_total: np.ndarray | float) -> np.ndarray:
        """Partition scalar total conductance G across M sub-channels with strictly monotonic K_eff(G) in [1, M]."""
        m_sites = int(self.config.n_sites)
        g_arr = np.atleast_1d(np.maximum(np.asarray(g_total, dtype=float), m_sites * G_MIN_SITE_S))
        if m_sites == 1:
            return g_arr[:, None].copy()

        # Smooth order-statistic participation scale: 1 channel in HRS/soft-bridge -> ~2.6 in 1.3 V LRS -> 8 in mS plugs
        tau_k = 0.08 + 1.15 * (g_arr / (g_arr + 4.0e-6)) + 14.0 * np.square(g_arr / (g_arr + 3.0e-4))
        idx_m = np.arange(m_sites, dtype=float)[None, :]
        w_raw = np.exp(-idx_m / tau_k[:, None])
        w_norm = w_raw / np.sum(w_raw, axis=1, keepdims=True)
        rem = np.maximum(g_arr - m_sites * G_MIN_SITE_S, 0.0)[:, None]
        return G_MIN_SITE_S + rem * w_norm

    @staticmethod
    def _neck_weights(g_mat: np.ndarray) -> np.ndarray:
        """Use the most conductive tip in each trajectory, sharing exact ties symmetrically."""
        tips = g_mat == np.max(g_mat, axis=1, keepdims=True)
        return tips / np.sum(tips, axis=1, keepdims=True)

    def rtn_resample_probability(self, dt_s: float) -> float:
        """Time-consistent three-state refresh probability. Actual state changes have probability 2p/3."""
        if not math.isfinite(dt_s) or dt_s < 0.0:
            raise ValueError("dt_s must be finite and nonnegative")
        p = float(self.config.rtn_flip_prob_20ms)
        if dt_s == 0.0 or p == 0.0:
            return 0.0
        if p == 1.0:
            return 1.0
        return -math.expm1(math.log1p(-p) * (dt_s / DT_B1500A_STEP_S))

    @staticmethod
    def _initial_rtn(state, shape, rng, enabled):
        if state is None:
            return rng.choice([-1.0, 0.0, 1.0], size=shape) if enabled else np.zeros(shape)
        values = np.broadcast_to(np.asarray(state, dtype=float), shape)
        if not np.all(np.isin(values, [-1.0, 0.0, 1.0])):
            raise ValueError("rtn_state must contain only -1, 0 or 1")
        return values.copy()

    def _advance_rtn(self, state, dt_s, rng):
        p = self.rtn_resample_probability(dt_s)
        if p == 0.0:
            return state
        refresh = rng.random(size=state.shape) < p
        return np.where(refresh, rng.choice([-1.0, 0.0, 1.0], size=state.shape), state)

    def _observed_conductance(self, g_mat: np.ndarray, rtn_state: np.ndarray | None, enable_rtn: bool = True) -> np.ndarray:
        """Sum parallel sub-channels with per-channel and coalesced-neck trap telegraph modulation."""
        if (not self.config.observe_rtn) or (not enable_rtn) or self.config.sigma_rtn_lnG <= 0.0 or rtn_state is None:
            return np.sum(g_mat, axis=1)
        phi_m = 1.0 / np.sqrt(1.0 + np.maximum(g_mat, 0.0) / G_SUBQ_MAX_S)
        if not (self.config.enable_coalescence and self.config.neck_rtn) or int(self.config.n_sites) <= 1:
            return np.sum(g_mat * np.exp(self.config.sigma_rtn_lnG * phi_m * rtn_state), axis=1)
        g_tot = np.sum(g_mat, axis=1, keepdims=True)
        w_m = g_mat / np.maximum(g_tot, 1.0e-18)
        sum_w2 = np.sum(np.square(w_m), axis=1, keepdims=True)
        f_multi = np.maximum(1.0 - sum_w2, 0.0)
        k_eff = 1.0 / np.maximum(sum_w2, 1.0e-12)
        w_met = np.square(g_tot / (g_tot + G_MET_SHELL_S))
        eta_neck = (g_tot / (g_tot + 2.0 * G_SUBQ_MAX_S)) * (1.0 - w_met) * (f_multi / (f_multi + 0.10))
        phi_neck = np.sqrt(k_eff) / np.sqrt(1.0 + g_tot / G_MET_SHELL_S)
        shared_rtn = np.sum(self._neck_weights(g_mat) * rtn_state, axis=1, keepdims=True)
        mod = (1.0 - eta_neck) * (phi_m * rtn_state) + eta_neck * (phi_neck * shared_rtn)
        return np.sum(g_mat * np.exp(self.config.sigma_rtn_lnG * mod), axis=1)

    def _site_thresholds(
        self,
        e_mat: np.ndarray,
        z_d2d_col: np.ndarray | float = 0.0,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Compute per-site (V_set,m, V_rst,m, G_cons,m) from dimensionless site coordination e_mat."""
        cfg = self.config
        sig = float(cfg.sigma_site)
        if sig <= 0.0:
            v_set_m = np.full_like(e_mat, self.core.v_set0)
            v_rst_m = self.core.v_rst0 * np.exp(np.clip(cfg.sigma_ln_vrst_d2d * z_d2d_col, -0.75, 0.75)) * np.ones_like(e_mat)
            g_cons_m = self.core.g_cons * np.ones_like(e_mat)
            return v_set_m, v_rst_m, g_cons_m

        anchor_set = E_SET_ORDER_ANCHOR if cfg.n_sites > 1 else 0.0
        anchor_rst = E_RST_ORDER_ANCHOR if cfg.n_sites > 1 else 0.0
        anchor_cons = E_CONS_ORDER_ANCHOR if cfg.n_sites > 1 else 0.0

        v_set_m = self.core.v_set0 * np.exp(np.clip(0.075 * sig * (e_mat + anchor_set), -0.25, 0.26))
        v_rst_m = self.core.v_rst0 * np.exp(
            np.clip(0.36 * sig * (e_mat + anchor_rst) + cfg.sigma_ln_vrst_d2d * z_d2d_col, -0.72, 0.65)
        )
        g_cons_m = self.core.g_cons * np.exp(
            np.clip(-0.25 * sig * (e_mat + anchor_cons) - 0.20 * cfg.sigma_ln_vrst_d2d * z_d2d_col, -0.55, 0.45)
        )
        return v_set_m, v_rst_m, g_cons_m

    def _subchannel_rates(
        self,
        v_mid: float,
        g_mat: np.ndarray,
        e_mat: np.ndarray,
        lam_vec: np.ndarray,
        g_floor_site: np.ndarray,
        f_prep,
        r_prep,
        comp: float | None,
        c_exc: float,
        z_d2d_col: np.ndarray | float = 0.0,
    ) -> dict[str, np.ndarray]:
        """Evaluate exact per-subchannel growth, necking, and dissolution rates [s^-1]."""
        cfg = self.config
        m_sites = int(cfg.n_sites)
        bare = f_prep is None and r_prep is None

        g_tot = np.sum(g_mat, axis=1)
        it_v, vh_s, _, _ = self.core.solve_circuit(v_mid, g_tot, lam_vec, f_prep, r_prep, comp, iterations=15)
        vh_abs = np.abs(vh_s)[:, None]
        vh_col = vh_s[:, None]
        lam_eff = self.core.effective_lambda(g_tot, lam_vec)[:, None]

        w_m = g_mat / np.maximum(g_tot[:, None], 1.0e-18)
        g_floor_tot = m_sites * g_floor_site[:, 0]
        g_eff_floor_tot = (self.core.effective_reset_floor(vh_s, g_floor_tot)
                           if cfg.high_field_floor else g_floor_tot)
        if cfg.enable_coalescence and cfg.neck_floor and m_sites > 1:
            # Allocate the entire stress-induced excess once, conserving the core's total floor.
            excess = np.maximum(g_eff_floor_tot - g_floor_tot, 0.0)
            g_eff_site = g_floor_site + excess[:, None] * self._neck_weights(g_mat)
        else:
            g_eff_site = np.broadcast_to((g_eff_floor_tot / m_sites)[:, None], g_mat.shape)
        g_sw_tot = np.maximum(g_tot - np.sum(g_eff_site, axis=1), 0.0)

        # First-principles local constriction + sibling thermal crosstalk:
        # Reduces identically to R_th(G_tot) * P_tot when K_eff = 1 (w_1 = 1, 1 - w_1 = 0) for ANY kappa_crowd.
        w_met = np.square(g_sw_tot / (g_sw_tot + G_MET_SHELL_S))
        rth_tot = self.core.thermal_r(g_tot)[:, None]
        rth_self = rth_tot if m_sites == 1 else self.core.thermal_r(np.maximum(g_mat, self.core.g_cap))
        p_tot = (it_v * np.abs(vh_s) + w_met * (it_v * it_v * self.core.rc))[:, None]
        if cfg.enable_coalescence and cfg.neck_heat and m_sites > 1:
            eta_coal_th = np.where(vh_s < 0.0, (g_sw_tot / (g_sw_tot + 2.0 * G_SUBQ_MAX_S)) * (1.0 - w_met), 0.0)
            rth_crosstalk = (1.0 - eta_coal_th[:, None]) * rth_tot + eta_coal_th[:, None] * rth_self
        else:
            rth_crosstalk = rth_tot
        rth_eff_m = w_m * rth_self
        if cfg.thermal_crosstalk:
            rth_eff_m = rth_eff_m + float(cfg.kappa_crowd) * (1.0 - w_m) * rth_crosstalk
        dt_norm_rst = (rth_eff_m * p_tot) / 300.0

        v_set_m, v_rst_m, g_cons_m = self._site_thresholds(e_mat, z_d2d_col=z_d2d_col)

        # 1. Forward SET growth with single-column sub-quantum steric neck (for M > 1)
        eta_pos = np.tanh(np.square(np.maximum(vh_col / 0.05, 0.0)))
        v_hold_min = np.maximum(0.26 * np.min(v_set_m, axis=1), 0.22)
        g_ceil_tot = np.full_like(g_tot, 1.5e-2) if bare else (G_QUANTUM_HALF_S + it_v / v_hold_min)
        if m_sites == 1:
            sinter_share = np.zeros_like(it_v)
            g_col_cap = g_ceil_tot[:, None]
        else:
            sinter_share = np.square(it_v / (it_v + I_SINTER_COALESCE_A))
            g_col_cap = (F_COL_STERIC_SUBQ * G_SUBQ_MAX_S + (g_ceil_tot / m_sites) * sinter_share)[:, None]

        g_seed = 0.50 * self.core.g_cap
        room_tot = np.maximum(np.log(g_ceil_tot + g_seed) - np.log(g_tot + g_seed), 0.0)[:, None]
        room_col = np.maximum(np.log(g_col_cap + g_seed) - np.log(g_mat + g_seed), 0.0)
        room_m = np.minimum(room_tot, room_col)
        eff_room = np.minimum(room_m, 6.5)

        if c_exc > 0.0 and v_mid > 0.0:
            cap_gate = eff_room / (eff_room + 0.25)
            lam_ref = np.maximum(lam_vec, 1.0)[:, None]
            nuc = 1.0 / (1.0 + np.exp(-((v_mid / lam_ref) - 0.663 * v_set_m) / 0.020))
            p_set = p_tot + 5.5e-2 * c_exc * (v_mid**2) * nuc * cap_gate
            rth_set = np.maximum(rth_tot, self.core.thermal_r(np.full_like(g_mat, 2.0e-5)) * nuc)
            v_drive = np.maximum(vh_col, v_mid * nuc * cap_gate)
            fb = 3.20 * c_exc * nuc * cap_gate
        else:
            p_set = p_tot
            rth_set = np.maximum(rth_tot, rth_eff_m)
            v_drive = vh_col
            fb = 0.0

        t_rat_set = 1.0 + (rth_set / 300.0) * p_set
        g_deep_tot = self.core.g_cap * np.tanh(g_tot / self.core.g_cap)
        g_fil_tot = np.maximum(g_tot - g_deep_tot, 0.0)[:, None]
        v_shunt = 0.012 * np.log1p(g_fil_tot / self.core.g_cap)
        e_set = (v_drive / lam_eff) - v_set_m - v_shunt + fb
        r_up_m = NU_SET_PER_S * eta_pos * np.exp(
            np.clip(self.core.s_set * e_set + GAMMA_TH_ARR * (1.0 - 1.0 / t_rat_set), -38.0, 35.0)
        )
        kp_m = np.where(room_m > 1.0e-12, r_up_m * (eff_room / np.maximum(room_m, 1.0e-12)), 0.0)
        r_grow_m = ((g_mat + g_seed) / np.maximum(g_mat, 1.0e-18)) * r_up_m * eff_room

        # 2. Capillary necking + 3. Mott-Cabrera dissolution
        eta_neg = np.tanh(np.square(np.maximum(-vh_col / 0.05, 0.0)))
        f_fil_tot = g_fil_tot / np.maximum(g_tot[:, None], 1.0e-18)
        stiff_m = 1.0 / (1.0 + np.power(g_tot[:, None] / np.maximum(g_cons_m, 1.0e-10), 6.0))
        low_v_env = 1.0 / (1.0 + np.power(vh_abs / 0.22, 6.0))
        rn_m = self.core.k_ret_rel * np.square(f_fil_tot) * stiff_m * low_v_env

        t_rat_rst = 1.0 + dt_norm_rst
        g_sw_m = np.maximum(g_mat - g_eff_site, 0.0)
        g_sw_sum = np.sum(g_sw_m, axis=1, keepdims=True)
        g_sw_other = np.maximum(g_sw_sum - g_sw_m, 0.0)
        f_act_self = g_sw_m / (g_sw_m + self.core.g_cons)
        f_act_other = g_sw_other / (g_sw_other + self.core.g_cons)
        if cfg.enable_coalescence and cfg.neck_crowding and m_sites > 1:
            k_eff_col = 1.0 / np.maximum(np.sum(np.square(w_m), axis=1, keepdims=True), 1.0e-12)
            eta_coal = g_sw_sum / (g_sw_sum + 2.0 * G_SUBQ_MAX_S)
            crowd_term = (1.0 - w_m) * f_act_self * f_act_other + 1.15 * eta_coal * w_m * np.maximum(k_eff_col - 1.0, 0.0) * f_act_self
        else:
            crowd_term = (1.0 - w_m) * f_act_self * f_act_other
        dv_crowd_m = 0.21 * float(cfg.kappa_crowd) * crowd_term * (1.0 - w_met[:, None])
        v_th_m = np.maximum(
            v_rst_m - dv_crowd_m + self.core.alpha_mc * np.log1p(G_BRIDGE_S / (g_sw_sum + 0.25 * G_BRIDGE_S)),
            0.25 * self.core.v_rst0,
        )
        r_raw_m = NU_RST_PER_S * np.exp(
            np.clip(self.core.s_rst * (((-vh_col) / lam_eff) - v_th_m) + GAMMA_TH_ARR * (1.0 - 1.0 / t_rat_rst), -30.0, 22.0)
        )
        rr_m = eta_neg * ((R_RST_DIFF_MAX_PER_S * r_raw_m) / (R_RST_DIFF_MAX_PER_S + r_raw_m))

        return {
            "it_v": it_v,
            "vh_s": vh_s,
            "w_m": w_m,
            "g_ceil_tot": g_ceil_tot,
            "g_col_cap": g_col_cap,
            "g_eff_site": g_eff_site,
            "sinter_share": sinter_share,
            "kp_m": kp_m,
            "r_grow_m": r_grow_m,
            "rn_m": rn_m,
            "rr_m": rr_m,
            "g_cons_m": g_cons_m,
            "dt_norm_rst": dt_norm_rst,
        }

    def _step_bundle(
        self,
        v_mid: float,
        g_mat: np.ndarray,
        e_mat: np.ndarray,
        lam_vec: np.ndarray,
        g_floor_site: np.ndarray,
        f_prep,
        r_prep,
        comp: float | None,
        c_exc: float,
        sub_dt: float,
        rng: np.random.Generator,
        z_d2d_col: np.ndarray | float = 0.0,
        stress_work: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Advance (g_mat, e_mat, lam_vec) by one mesoscopic time step sub_dt [s]."""
        cfg = self.config
        if not math.isfinite(sub_dt) or sub_dt < 0.0:
            raise ValueError("sub_dt must be finite and nonnegative")
        if sub_dt == 0.0:
            return g_mat.copy(), e_mat.copy(), lam_vec.copy()
        du0 = float(cfg.delta_u_jump_lnG)
        m_sites = int(cfg.n_sites)
        min_site = 1.0e-15 if m_sites == 1 else G_MIN_SITE_S

        rd = self._subchannel_rates(
            v_mid, g_mat, e_mat, lam_vec, g_floor_site, f_prep, r_prep, comp, c_exc, z_d2d_col=z_d2d_col
        )
        g_tot = np.sum(g_mat, axis=1, keepdims=True)
        g_ceil_tot = rd["g_ceil_tot"][:, None]
        g_col_cap = rd["g_col_cap"]
        kp_m = rd["kp_m"]
        g_seed = 0.50 * self.core.g_cap

        # 1. Compound-Poisson forward sub-channel birth / growth
        w_cur_m = np.log(g_mat + g_seed)
        g_ceil_site = np.minimum(g_col_cap, np.maximum(g_mat, g_mat + (g_ceil_tot - g_tot)))
        w_ceil_m = np.log(np.maximum(g_ceil_site, g_mat) + g_seed)
        dw_mean_m = np.maximum(w_ceil_m - w_cur_m, 0.0) * (-np.expm1(-kp_m * sub_dt))

        if du0 > 1.0e-7:
            lam_g = np.minimum(dw_mean_m / du0, 400.0)
            nev_g = np.where(
                lam_g < 25.0,
                rng.poisson(lam_g),
                np.maximum(0.0, np.rint(rng.normal(lam_g, np.sqrt(np.maximum(lam_g, 1.0e-9))))),
            )
            dw_g = np.where(nev_g > 0, rng.gamma(np.maximum(nev_g, 1.0e-6), du0), 0.0)
        else:
            dw_g = dw_mean_m

        g_try = np.maximum(np.exp(np.minimum(w_cur_m + dw_g, w_ceil_m)) - g_seed, min_site)
        inc_m = np.maximum(g_try - g_mat, 0.0)
        inc_tot = np.sum(inc_m, axis=1, keepdims=True)
        max_inc = np.maximum(g_ceil_tot - g_tot, 0.0)
        scale_inc = np.where(inc_tot > max_inc, max_inc / np.maximum(inc_tot, 1.0e-18), 1.0)
        g_ag = g_mat + inc_m * scale_inc

        # Sintering grain homogenization inside >250 uA 3D metallic plugs (Bare 1M)
        sinter_share = rd["sinter_share"]
        if m_sites > 1 and cfg.sigma_site > 0.0 and np.any(sinter_share > 0.25):
            e_mean = np.mean(e_mat, axis=1, keepdims=True)
            active_share = np.where(sinter_share > 0.25, sinter_share, 0.0)
            s_hom = (0.65 * active_share)[:, None] * (-np.expm1(-2.0 * sub_dt))
            e_mat = e_mat + s_hom * (e_mean - e_mat)

        # 2. Re-evaluate reverse dissolution rates on post-growth state g_ag for A-stable splitting
        vh_col = rd["vh_s"][:, None]
        vh_abs = np.abs(vh_col)
        eta_neg = np.tanh(np.square(np.maximum(-vh_col / 0.05, 0.0)))
        g_eff_site = rd["g_eff_site"]

        # Zero-parameter reverse hourglass neck coalescence of 3D metallic plugs (w_met > 0.02 under reverse bias):
        # Transfer only switchable conductance within the active trajectory, conserving total G.
        if cfg.enable_coalescence and cfg.neck_transfer and m_sites > 1:
            g_sw_pre = np.maximum(g_ag - g_eff_site, 0.0)
            g_sw_sum_pre = np.sum(g_sw_pre, axis=1, keepdims=True)
            w_met_pre = np.square(g_sw_sum_pre / (g_sw_sum_pre + G_MET_SHELL_S))
            active = (w_met_pre > 0.02) & (vh_col < -0.05)
            if np.any(active):
                k_coal = 6.0 * self.core.k_ret_rel * w_met_pre * eta_neg
                frac_coal = np.where(active, -np.expm1(-k_coal * sub_dt), 0.0)
                neck = self._neck_weights(g_ag)
                transfer = np.where(neck > 0.0, 0.0, g_sw_pre * frac_coal)
                g_ag = g_ag - transfer + neck * np.sum(transfer, axis=1, keepdims=True)
                if cfg.sigma_site > 0.0:
                    e_mat = e_mat * (1.0 - frac_coal * neck)

        g_ag_tot = np.sum(g_ag, axis=1, keepdims=True)
        g_fil_ag = np.maximum(g_ag_tot - self.core.g_cap * np.tanh(g_ag_tot / self.core.g_cap), 0.0)
        f_fil_ag = g_fil_ag / np.maximum(g_ag_tot, 1.0e-18)
        stiff_ag = 1.0 / (1.0 + np.power(g_ag_tot / np.maximum(rd["g_cons_m"], 1.0e-10), 6.0))
        rn_m = self.core.k_ret_rel * np.square(f_fil_ag) * stiff_ag / (1.0 + np.power(vh_abs / 0.22, 6.0))

        g_sw_ag = np.maximum(g_ag - g_eff_site, 0.0)
        g_sw_sum = np.sum(g_sw_ag, axis=1, keepdims=True)
        w_ag = g_ag / np.maximum(g_ag_tot, 1.0e-18)
        w_met_ag = np.square(g_sw_sum / (g_sw_sum + G_MET_SHELL_S))
        g_sw_other_ag = np.maximum(g_sw_sum - g_sw_ag, 0.0)
        f_self_ag = g_sw_ag / (g_sw_ag + self.core.g_cons)
        f_other_ag = g_sw_other_ag / (g_sw_other_ag + self.core.g_cons)
        # Correlation and crowding share this geometric factor, not a switch.
        eta_coal_ag = (g_sw_sum / (g_sw_sum + 2.0 * G_SUBQ_MAX_S)) * (1.0 - w_met_ag)
        if cfg.enable_coalescence and cfg.neck_crowding and m_sites > 1:
            k_eff_ag = 1.0 / np.maximum(np.sum(np.square(w_ag), axis=1, keepdims=True), 1.0e-12)
            crowd_ag = (
                (1.0 - w_ag) * f_self_ag * f_other_ag
                + 1.15 * eta_coal_ag * w_ag * np.maximum(k_eff_ag - 1.0, 0.0) * f_self_ag
            )
        else:
            crowd_ag = (1.0 - w_ag) * f_self_ag * f_other_ag
        dv_crowd_ag = 0.21 * float(cfg.kappa_crowd) * crowd_ag * (1.0 - w_met_ag)
        _, v_rst_m, _ = self._site_thresholds(e_mat, z_d2d_col=z_d2d_col)
        lam_eff = self.core.effective_lambda(g_ag_tot[:, 0], lam_vec)[:, None]
        t_rat_rst = 1.0 + rd["dt_norm_rst"]
        v_th_m = np.maximum(
            v_rst_m - dv_crowd_ag + self.core.alpha_mc * np.log1p(G_BRIDGE_S / (g_sw_sum + 0.25 * G_BRIDGE_S)),
            0.25 * self.core.v_rst0,
        )
        r_raw_m = NU_RST_PER_S * np.exp(
            np.clip(self.core.s_rst * (((-vh_col) / lam_eff) - v_th_m) + GAMMA_TH_ARR * (1.0 - 1.0 / t_rat_rst), -30.0, 22.0)
        )
        rr_m = eta_neg * ((R_RST_DIFF_MAX_PER_S * r_raw_m) / (R_RST_DIFF_MAX_PER_S + r_raw_m))

        du_loss_mean = (rn_m + rr_m) * sub_dt
        if du0 > 1.0e-7:
            if cfg.enable_coalescence and m_sites > 1 and np.any(vh_col < 0.0):
                reverse = vh_col < 0.0
                # Keep independent jump sizes and draw count unchanged under ablation.
                eta_coal_ag = np.where(reverse & cfg.neck_shared_loss, eta_coal_ag, 0.0)
                du_col_q = np.where(reverse, du0 / np.sqrt(1.0 + np.maximum(g_ag, 0.0) / G_MET_SHELL_S), du0)
                lam_ind = np.minimum(du_loss_mean / np.maximum(du_col_q, 1.0e-6), 400.0)
                nev_ind = np.where(
                    lam_ind < 25.0,
                    rng.poisson(lam_ind),
                    np.maximum(0.0, np.rint(rng.normal(lam_ind, np.sqrt(np.maximum(lam_ind, 1.0e-9))))),
                )
                du_ind = np.where(nev_ind > 0, rng.gamma(np.maximum(nev_ind, 1.0e-6), du_col_q), 0.0)

                du_neck_q = du0 / np.sqrt(1.0 + g_sw_sum / G_MET_SHELL_S)
                du_neck_mean = np.sum(w_ag * du_loss_mean, axis=1, keepdims=True)
                lam_sh = np.minimum(du_neck_mean / np.maximum(du_neck_q, 1.0e-6), 400.0)
                nev_sh = np.where(
                    lam_sh < 25.0,
                    rng.poisson(lam_sh),
                    np.maximum(0.0, np.rint(rng.normal(lam_sh, np.sqrt(np.maximum(lam_sh, 1.0e-9))))),
                )
                du_sh_raw = np.where(nev_sh > 0, rng.gamma(np.maximum(nev_sh, 1.0e-6), du_neck_q), 0.0)
                rate_ratio = du_loss_mean / np.maximum(du_neck_mean, 1.0e-18)
                du_l = (1.0 - eta_coal_ag) * du_ind + eta_coal_ag * (du_sh_raw * rate_ratio)
            else:
                lam_l = np.minimum(du_loss_mean / du0, 400.0)
                nev_l = np.where(
                    lam_l < 25.0,
                    rng.poisson(lam_l),
                    np.maximum(0.0, np.rint(rng.normal(lam_l, np.sqrt(np.maximum(lam_l, 1.0e-9))))),
                )
                du_l = np.where(nev_l > 0, rng.gamma(np.maximum(nev_l, 1.0e-6), du0), 0.0)
        else:
            du_l = du_loss_mean

        g_next = np.where(g_ag > g_eff_site, g_eff_site + g_sw_ag * np.exp(-np.minimum(du_l, 50.0)), g_ag)
        below_eq = (vh_col < 0.0) & (g_next < g_eff_site)
        if cfg.high_field_floor and np.any(below_eq):
            z_hf = np.clip(-((-vh_col) - V_REV_STRESS_ONSET_V) / DV_REV_STRESS_V, -40.0, 40.0)
            hf_sig = eta_neg / (1.0 + np.exp(z_hf))
            g_next = np.where(
                below_eq,
                g_next + (g_eff_site - g_next) * (-np.expm1(-K_REV_STRESS_GEN_PER_S * hf_sig * sub_dt)),
                g_next,
            )
        # A bounded fraction of the shared deep neck is activated above
        # the existing local stress onset. Relax it with the existing
        # retention clock. stress_work belongs to this call, never to self.
        if (stress_work is not None and cfg.stress_recovery and cfg.high_field_floor
                and cfg.enable_coalescence and cfg.neck_floor and m_sites > 1):
            field = -vh_col[:, 0]
            if np.any(field > V_REV_STRESS_ONSET_V) or np.any(stress_work):
                drive = np.tanh(np.maximum(field - V_REV_STRESS_ONSET_V, 0.) / (2. * DV_REV_STRESS_V))
                on = K_REV_STRESS_GEN_PER_S * drive
                off = self.core.k_ret_rel * (1. - drive)
                rate = np.maximum(on + off, 1.e-30)
                steady = on / rate
                decay = -np.expm1(-rate * sub_dt)
                # Integrate the occupancy over this step, not just at its endpoint.
                exposure = steady * sub_dt + (stress_work - steady) * decay / rate
                stress_work[:] = np.clip(stress_work + (steady - stress_work) * decay, 0., 1.)
                deep = 1. - np.square(np.tanh(np.sum(g_next, axis=1) / self.core.g_cap))
                amount = K_REV_STRESS_GEN_PER_S * (1. - drive) * deep * np.maximum(exposure, 0.)
                g_next -= np.maximum(g_next - g_eff_site, 0.) * (-np.expm1(-amount[:, None]))
        g_next = np.clip(g_next, min_site, 5.0e-2)

        # Multi-channel cooperative bond-unzipping (active above bundle consolidation M*G_cons) + ergodic dissolution refresh
        if cfg.sigma_site > 0.0:
            d_diss = np.maximum(np.log(np.maximum(g_ag, 1.0e-18) / np.maximum(g_next, 1.0e-18)), 0.0)
            f_bundle_cons = g_ag_tot / (g_ag_tot + m_sites * self.core.g_cons)
            e_unzip = e_mat - 0.12 * np.minimum(d_diss, 1.6) * f_bundle_cons
            relax_arg = 0.45 * d_diss * (1.0 - f_bundle_cons) + np.where(
                (g_next <= 5.0 * g_eff_site) | (vh_abs < 0.12),
                0.55 * d_diss + np.where(vh_abs < 0.12, 1.8 * sub_dt, 0.20 * sub_dt),
                0.0,
            )
            dec_e = np.exp(-relax_arg)
            std_e = np.sqrt(np.maximum(1.0 - dec_e * dec_e, 0.0))
            e_next = np.clip(e_unzip * dec_e + std_e * rng.normal(0.0, 1.0, size=e_mat.shape), -2.8, 2.8)
        else:
            e_next = e_mat

        u_tot_next = np.clip(np.log(np.maximum(np.sum(g_next, axis=1), 1.0e-15)), U_MIN_LOG_G, U_MAX_LOG_G)
        lam_next = self.core._lam_step(lam_vec, v_mid, u_tot_next, sub_dt)
        return g_next, e_next, lam_next

    @staticmethod
    def _stress_vector(value, n):
        a = np.broadcast_to(np.asarray(value, dtype=float), (n,))
        if not np.all(np.isfinite(a) & (a >= 0.) & (a <= 1.)):
            raise ValueError("stress fraction must be finite and in [0, 1]")
        return a.copy()

    @staticmethod
    def _limit_forward_table(fwd, rev, limit):
        """Apply a positive SET compliance inside the load line, retaining the reverse table."""
        if limit is None:
            return fwd, rev
        if not math.isfinite(limit) or limit <= 0.:
            raise ValueError("compliance_a must be finite and positive")
        if fwd is None and rev is None:
            return None, None  # bare compliance is handled by the core
        pos = fwd if fwd is not None else rev
        neg = rev if rev is not None else fwd
        return (pos[0], pos[1], min(pos[2], float(limit))), neg

    def query_transition_kernel(
        self,
        v_app_signed: float,
        g_state: np.ndarray | float,
        lam_state: np.ndarray | float = 1.0,
        g_bundle: np.ndarray | None = None,
        dt_s: float = DT_B1500A_STEP_S,
        fwd_1t: tuple[np.ndarray, np.ndarray] | None = None,
        rev_1t: tuple[np.ndarray, np.ndarray] | None = None,
        compliance_a: float | None = None,
        g_hrs_floor: np.ndarray | float | None = None,
        major_jump_lnG: float = 0.30,
        n_quad_samples: int = 96,
        seed: int = 20261214,
        e_mat: np.ndarray | None = None,
        rtn_state: np.ndarray | None = None,
        z_d2d: np.ndarray | float = 0.0,
        stress_state: np.ndarray | float = 0.0,
    ) -> dict[str, np.ndarray]:
        """Evaluate one-step hazards and moments, conditioning on any supplied hidden states."""
        p_refresh = self.rtn_resample_probability(dt_s)
        cfg = self.config
        m_sites = int(cfg.n_sites)
        f_prep, r_prep = self.core._prep_1t(fwd_1t), self.core._prep_1t(rev_1t)
        bare = f_prep is None and r_prep is None
        comp = (1.0e-3 if bare else None) if compliance_a is None else compliance_a
        f_prep, r_prep = self._limit_forward_table(f_prep, r_prep, comp)
        c_exc = 1.0 if bare else 0.0

        min_site = 1.0e-15 if m_sites == 1 else G_MIN_SITE_S
        if g_bundle is not None:
            gm_base = np.atleast_2d(np.maximum(np.asarray(g_bundle, dtype=float), min_site))
            if gm_base.ndim != 2 or gm_base.shape[1] != m_sites:
                raise ValueError("g_bundle must have one column per site")
        elif m_sites == 1:
            gm_base = np.maximum(np.atleast_1d(np.asarray(g_state, dtype=float)), min_site)[:, None]
        else:
            gm_base = self.canonical_bundle_from_total_g(g_state)
        n_states = gm_base.shape[0]
        g_tot = np.sum(gm_base, axis=1)
        k_eff = self.effective_channel_count(gm_base)
        lam_in = np.broadcast_to(np.maximum(np.asarray(lam_state, dtype=float), 1.0), (n_states,)).copy()

        if g_hrs_floor is None:
            gf_tot = self.core._default_g_base(g_tot, bare)
        else:
            gf_tot = np.broadcast_to(np.maximum(np.asarray(g_hrs_floor, dtype=float), m_sites * min_site), (n_states,))
        z = np.broadcast_to(np.asarray(z_d2d, dtype=float), (n_states,))
        gf_tot = gf_tot * np.exp(np.clip(cfg.sigma_ln_ghrs_d2d * z, -1.6, 1.6))
        gf_site = np.maximum(gf_tot / m_sites, min_site)[:, None]

        # Marginalize unknown coordination with antithetic Monte Carlo draws.
        rng = np.random.default_rng(seed)
        half_q = max(n_quad_samples // 2, 8)
        q_cnt = 2 * half_q
        gm_rep = np.repeat(gm_base, q_cnt, axis=0)
        if e_mat is None:
            e_half = rng.normal(0.0, 1.0, size=(half_q, m_sites))
            e_rep = np.tile(np.vstack([e_half, -e_half]), (n_states, 1))
        else:
            e_rep = np.repeat(np.broadcast_to(np.asarray(e_mat, dtype=float), gm_base.shape), q_cnt, axis=0)
        z_rep = np.repeat(z, q_cnt)[:, None]
        lam_rep = np.repeat(lam_in, q_cnt)
        gf_rep = np.repeat(gf_site, q_cnt, axis=0)

        rd = self._subchannel_rates(float(v_app_signed), gm_rep, e_rep, lam_rep, gf_rep, f_prep, r_prep, comp, c_exc, z_rep)
        du0 = max(float(cfg.delta_u_jump_lnG), 1.0e-6)
        g_seed = 0.50 * self.core.g_cap

        w_cur = np.log(gm_rep + g_seed)
        g_ceil_site = np.minimum(
            rd["g_col_cap"], np.maximum(gm_rep, gm_rep + (rd["g_ceil_tot"][:, None] - np.sum(gm_rep, axis=1, keepdims=True)))
        )
        w_ceil = np.log(np.maximum(g_ceil_site, gm_rep) + g_seed)
        growth_rate = -np.expm1(-rd["kp_m"] * dt_s) / dt_s if dt_s > 0.0 else rd["kp_m"]
        g_sw_m = np.maximum(gm_rep - rd["g_eff_site"], 0.0)
        f_sw_m = g_sw_m / np.maximum(gm_rep, 1.0e-18)
        # Bundle-level Poisson event hazards [s^-1], including the limit at zero elapsed time.
        h_grow_tot = np.sum(np.maximum(w_ceil - w_cur, 0.0) * growth_rate / du0, axis=1)
        h_snap_tot = np.sum(rd["rn_m"] * f_sw_m / du0, axis=1)
        h_peel_tot = np.sum(rd["rr_m"] * f_sw_m / du0, axis=1)

        if rtn_state is None:
            rtn0 = self._initial_rtn(None, gm_rep.shape, rng, cfg.sigma_rtn_lnG > 0.0)
        else:
            rtn0 = np.repeat(self._initial_rtn(rtn_state, gm_base.shape, rng, True), q_cnt, axis=0)
        g_obs0 = self._observed_conductance(gm_rep, rtn0, enable_rtn=True)
        g_next, _, _ = self._step_bundle(
            float(v_app_signed), gm_rep, e_rep, lam_rep, gf_rep, f_prep, r_prep, comp, c_exc, dt_s, rng, z_rep,
            stress_work=np.repeat(self._stress_vector(stress_state, n_states), q_cnt),
        )
        rtn1 = self._advance_rtn(rtn0, dt_s, rng) if cfg.sigma_rtn_lnG > 0.0 else rtn0
        g_obs1 = self._observed_conductance(g_next, rtn1, enable_rtn=True)
        dln_g = np.log(np.maximum(g_obs1, 1.0e-18) / np.maximum(g_obs0, 1.0e-18)).reshape(n_states, q_cnt)

        hg = h_grow_tot.reshape(n_states, q_cnt)
        hs = h_snap_tot.reshape(n_states, q_cnt)
        hp = h_peel_tot.reshape(n_states, q_cnt)

        # Emergent effective jump quantum scales automatically as ~ delta_u_0 / K_eff!
        eff_quantum = du0 / np.maximum(k_eff, 1.0)
        return {
            "K_eff_channels": k_eff,
            "P_rtn_resample": np.full(n_states, p_refresh if cfg.sigma_rtn_lnG > 0.0 else 0.0),
            "hazard_grow_per_s": np.mean(hg, axis=1),
            "hazard_snap_per_s": np.mean(hs, axis=1),
            "hazard_peel_per_s": np.mean(hp, axis=1),
            "P_grow_event": np.mean(-np.expm1(-hg * dt_s), axis=1),
            "P_snap_event": np.mean(-np.expm1(-hs * dt_s), axis=1),
            "P_peel_event": np.mean(-np.expm1(-hp * dt_s), axis=1),
            "P_any_rupture_event": np.mean(-np.expm1(-(hs + hp) * dt_s), axis=1),
            "P_major_up_jump": np.mean(dln_g >= major_jump_lnG, axis=1),
            "P_major_down_jump": np.mean(dln_g <= -major_jump_lnG, axis=1),
            "P_major_any_jump": np.mean(np.abs(dln_g) >= major_jump_lnG, axis=1),
            "expected_dlnG": np.mean(dln_g, axis=1),
            "std_dlnG": np.std(dln_g, axis=1),
            "effective_bundle_quantum_lnG": eff_quantum,
        }

    def simulate_waveform_bundle(
        self,
        v_waveform: np.ndarray,
        g0_init: np.ndarray | float,
        fwd_1t: tuple[np.ndarray, np.ndarray] | None = None,
        rev_1t: tuple[np.ndarray, np.ndarray] | None = None,
        v_reset_prev: float = 1.5,
        dt_step_s: float = DT_B1500A_STEP_S,
        t_waveform: np.ndarray | None = None,
        n_sub: int = 1,
        g_hrs_floor: np.ndarray | float | None = None,
        lam0_init: np.ndarray | float | None = None,
        g_bundle_init: np.ndarray | None = None,
        e_mat_init: np.ndarray | None = None,
        z_d2d: np.ndarray | float = 0.0,
        seed: int = 20261214,
        enable_rtn: bool = True,
        rtn_state_init: np.ndarray | None = None,
        rng: np.random.Generator | None = None,
        compliance_a: float | None = None,
        stress_init: np.ndarray | float = 0.0,
    ) -> dict[str, np.ndarray]:
        """Integrate trajectories on a finite nondecreasing time grid.

        A duplicate timestamp changes the applied voltage without advancing the state.
        To resume exactly, reuse the same generator (takes precedence over seed),
        final g_bundle, lambda, e_mat_end, rtn_state_end, stress_end, g_hrs_floor and z_d2d.
        The reported floor precedes D2D scaling, so it is scaled only once on resume.
        """
        if rng is None:
            rng = np.random.default_rng(seed)
        cfg = self.config
        m_sites = int(cfg.n_sites)
        min_site = 1.0e-15 if m_sites == 1 else G_MIN_SITE_S

        vw = np.asarray(v_waveform, dtype=float)
        if vw.ndim != 1 or vw.size == 0 or not np.all(np.isfinite(vw)):
            raise ValueError("v_waveform must be a nonempty finite vector")
        if t_waveform is None and (not math.isfinite(dt_step_s) or dt_step_s < 0.0):
            raise ValueError("dt_step_s must be finite and nonnegative")
        if not isinstance(n_sub, (int, np.integer)) or n_sub < 1:
            raise ValueError("n_sub must be a positive integer")
        tw = (
            np.arange(len(vw), dtype=float) * float(dt_step_s)
            if t_waveform is None
            else np.asarray(t_waveform, dtype=float)
        )

        f_prep, r_prep = self.core._prep_1t(fwd_1t), self.core._prep_1t(rev_1t)
        bare = f_prep is None and r_prep is None
        if tw.shape != vw.shape or not np.all(np.isfinite(tw)) or np.any(np.diff(tw) < 0.0):
            raise ValueError("t_waveform must match the voltage vector and be finite and nondecreasing")
        comp = (1.0e-3 if bare else None) if compliance_a is None else compliance_a
        f_prep, r_prep = self._limit_forward_table(f_prep, r_prep, comp)
        c_exc = 1.0 if bare else 0.0

        if g_bundle_init is not None:
            g_mat = np.atleast_2d(np.maximum(np.asarray(g_bundle_init, dtype=float), min_site)).copy()
            if g_mat.ndim != 2 or g_mat.shape[1] != m_sites:
                raise ValueError("g_bundle_init must have one column per site")
            n_traj = g_mat.shape[0]
            g0 = np.sum(g_mat, axis=1)
        else:
            g0 = np.atleast_1d(np.maximum(np.asarray(g0_init, dtype=float), m_sites * min_site))
            n_traj = len(g0)
            if m_sites == 1:
                g_mat = g0[:, None].copy()
            elif cfg.sigma_site <= 0.0 and cfg.delta_u_jump_lnG <= 0.0:
                g_mat = self.canonical_bundle_from_total_g(g0)
            else:
                # Stochastic initial partitioning across M defect sites (higher G spreads across more columns)
                g_mat = np.empty((n_traj, m_sites), dtype=float)
                base_can = self.canonical_bundle_from_total_g(g0)
                jitter = rng.lognormal(0.0, 0.35, size=(n_traj, m_sites))
                raw = np.maximum(base_can - min_site, 0.0) * jitter
                raw_sum = np.sum(raw, axis=1, keepdims=True)
                rem_tot = np.maximum(g0[:, None] - m_sites * min_site, 0.0)
                g_mat = np.where(raw_sum > 1.0e-18, min_site + rem_tot * (raw / np.maximum(raw_sum, 1.0e-18)), min_site)

        z_d2d_arr = np.broadcast_to(np.asarray(z_d2d, dtype=float), (n_traj,))[:, None]

        if g_hrs_floor is None:
            g_base_tot = (
                0.90 * g0 if (vw[0] >= 0.0 and float(np.max(vw)) > 0.50) else self.core._default_g_base(g0, bare)
            )
        else:
            g_base_tot = np.broadcast_to(np.maximum(np.asarray(g_hrs_floor, dtype=float), m_sites * min_site), (n_traj,)).copy()
        floor_input = np.maximum(g_base_tot, m_sites * min_site)
        if cfg.sigma_ln_ghrs_d2d > 0.0 and np.any(z_d2d_arr != 0.0):
            g_base_tot = np.maximum(floor_input * np.exp(np.clip(cfg.sigma_ln_ghrs_d2d * z_d2d_arr[:, 0], -1.6, 1.6)), m_sites * min_site)
        g_floor_site = np.maximum(g_base_tot / m_sites, min_site)[:, None]

        if lam0_init is None:
            lam_val = float(self.core.prior_lambda(v_reset_prev))
            lam_vec = 1.0 + (lam_val - 1.0) / (1.0 + np.square(g0 / G_BRIDGE_S))
        else:
            lam_vec = np.broadcast_to(np.maximum(np.asarray(lam0_init, dtype=float), 1.0), (n_traj,)).copy()

        if e_mat_init is not None:
            e_mat = np.broadcast_to(np.asarray(e_mat_init, dtype=float), (n_traj, m_sites)).copy()
        elif cfg.sigma_site > 0.0:
            e_mat = rng.normal(0.0, 1.0, size=(n_traj, m_sites))
        else:
            e_mat = np.zeros((n_traj, m_sites), dtype=float)

        stress = self._stress_vector(stress_init, n_traj)
        use_rtn = enable_rtn and cfg.sigma_rtn_lnG > 0.0
        rtn_state = self._initial_rtn(rtn_state_init, (n_traj, m_sites), rng, use_rtn)

        n_pts = len(vw)
        g_struct_tr = np.empty((n_traj, n_pts), dtype=float)
        g_obs_tr = np.empty((n_traj, n_pts), dtype=float)
        k_eff_tr = np.empty((n_traj, n_pts), dtype=float)
        lam_tr = np.empty((n_traj, n_pts), dtype=float)
        g_bundle_tr = np.empty((n_traj, n_pts, m_sites), dtype=float)

        g_struct_tr[:, 0] = np.sum(g_mat, axis=1)
        g_obs_tr[:, 0] = self._observed_conductance(g_mat, rtn_state, enable_rtn=enable_rtn)
        k_eff_tr[:, 0] = self.effective_channel_count(g_mat)
        lam_tr[:, 0] = lam_vec
        g_bundle_tr[:, 0, :] = g_mat

        n_sub_eff = int(n_sub)
        for k in range(n_pts - 1):
            v0, v1 = float(vw[k]), float(vw[k + 1])
            dt_full = float(tw[k + 1] - tw[k]) if t_waveform is not None else float(dt_step_s)
            sub_dt = dt_full / n_sub_eff
            for s_i in range(n_sub_eff):
                v_mid = v0 + (v1 - v0) * ((s_i + 0.5) / n_sub_eff)
                g_mat, e_mat, lam_vec = self._step_bundle(
                    v_mid, g_mat, e_mat, lam_vec, g_floor_site, f_prep, r_prep, comp, c_exc, sub_dt, rng, z_d2d_col=z_d2d_arr,
                    stress_work=stress,
                )

            if use_rtn:
                rtn_state = self._advance_rtn(rtn_state, dt_full, rng)

            g_struct_tr[:, k + 1] = np.sum(g_mat, axis=1)
            g_obs_tr[:, k + 1] = self._observed_conductance(g_mat, rtn_state, enable_rtn=enable_rtn)
            k_eff_tr[:, k + 1] = self.effective_channel_count(g_mat)
            lam_tr[:, k + 1] = lam_vec
            g_bundle_tr[:, k + 1, :] = g_mat

        it_cl, vh_tr, _, _ = self.core.solve_circuit(vw[None, :], g_obs_tr, lam_tr, f_prep, r_prep, comp)
        cur_signed = np.where(vw[None, :] >= 0.0, it_cl, -it_cl)
        return {
            "voltage": vw,
            "time_s": tw,
            "current": cur_signed,
            "vh": vh_tr,
            "g_structural": g_struct_tr,
            "g_observed": g_obs_tr,
            "g_bundle": g_bundle_tr,
            "k_eff": k_eff_tr,
            "lambda": lam_tr,
            "e_mat_end": e_mat,
            "rtn_state_end": rtn_state,
            "stress_end": stress,
            "g_hrs_floor": floor_input,
            "z_d2d": z_d2d_arr[:, 0].copy(),
        }

    def forecast_from_mid_state(
        self,
        v_remaining: np.ndarray,
        g_current: float,
        lam_current: float = 1.0,
        g_bundle_current: np.ndarray | None = None,
        g_hrs_floor: float | None = None,
        fwd_1t: tuple[np.ndarray, np.ndarray] | None = None,
        rev_1t: tuple[np.ndarray, np.ndarray] | None = None,
        n_futures: int = 128,
        dt_step_s: float = DT_B1500A_STEP_S,
        seed: int = 20261214,
        e_mat_current: np.ndarray | None = None,
        rtn_state_current: np.ndarray | None = None,
        z_d2d: float = 0.0,
        t_waveform: np.ndarray | None = None,
        n_sub: int = 1,
        compliance_a: float | None = None,
        stress_current: np.ndarray | float = 0.0,
    ) -> dict[str, np.ndarray]:
        """Branch from supplied states. Unknown site and trap states are sampled independently."""
        gm0 = (
            np.repeat(np.atleast_2d(g_bundle_current), n_futures, axis=0)
            if g_bundle_current is not None
            else np.repeat(self.canonical_bundle_from_total_g(float(g_current)), n_futures, axis=0)
        )
        lam0 = np.full(n_futures, float(lam_current), dtype=float)
        gf = None if g_hrs_floor is None else np.full(n_futures, float(g_hrs_floor), dtype=float)
        sim = self.simulate_waveform_bundle(
            v_remaining,
            g0_init=float(g_current),
            g_bundle_init=gm0,
            e_mat_init=e_mat_current,
            rtn_state_init=rtn_state_current,
            stress_init=stress_current,
            z_d2d=z_d2d,
            t_waveform=t_waveform,
            n_sub=n_sub,
            compliance_a=compliance_a,
            lam0_init=lam0,
            g_hrs_floor=gf,
            fwd_1t=fwd_1t,
            rev_1t=rev_1t,
            dt_step_s=dt_step_s,
            seed=seed,
        )
        cur_abs = np.abs(sim["current"])
        g_obs = sim["g_observed"]
        q15, q50, q85 = np.quantile(cur_abs, [0.15, 0.50, 0.85], axis=0)
        gq15, gq50, gq85 = np.quantile(g_obs, [0.15, 0.50, 0.85], axis=0)
        p_cum_rupt2x = np.mean(np.minimum.accumulate(g_obs, axis=1) <= 0.5 * float(g_current), axis=0)
        p_cum_grow5x = np.mean(np.maximum.accumulate(g_obs, axis=1) >= 5.0 * float(g_current), axis=0)
        return {
            "v_remaining": np.asarray(v_remaining, dtype=float),
            "time_s": sim["time_s"],
            "current_samples": cur_abs,
            "g_samples": g_obs,
            "k_eff_samples": sim["k_eff"],
            "i_p15": q15,
            "i_p50": q50,
            "i_p85": q85,
            "g_p15": gq15,
            "g_p50": gq50,
            "g_p85": gq85,
            "P_cumulative_rupture_2x": p_cum_rupt2x,
            "P_cumulative_growth_5x": p_cum_grow5x,
        }

    def simulate_autonomous_endurance(
        self,
        v_set: np.ndarray,
        v_rst: np.ndarray,
        n_cycles: int = 100,
        n_chains: int = 6,
        nmos: StandaloneNMOS | None = None,
        gate_v: float | None = None,
        rev_1t_fn=None,
        gate_offset_v: float = NMOS_GATE_OFFSET_V,
        g0_first_cycle: float = 2.0e-9,
        g_dielectric_floor_total: float | None = None,
        dt_step_s: float = DT_B1500A_STEP_S,
        sweep_rate_v_per_s: float | None = None,
        n_sub: int = 1,
        seed: int = 20261214,
        record_chain0_iv: bool = True,
    ) -> dict[str, np.ndarray | float]:
        """Carry the bundle, site, barrier and trap states across cycles at a fixed floor."""
        rng = np.random.default_rng(seed)
        cfg = self.config
        m_sites = int(cfg.n_sites)
        bare = gate_v is None

        fc = None if bare else nmos.monotone_table(gate_v, scale=1.0, offset_v=gate_offset_v, vmax=6.0)
        rc = (
            None
            if bare
            else rev_1t_fn(float(np.clip(gate_v + (gate_offset_v - NMOS_GATE_OFFSET_V), 0.85, 1.55)))
        )

        vs = np.asarray(v_set, dtype=float)
        vr_neg = -np.abs(np.asarray(v_rst, dtype=float))
        t_set = (
            np.r_[0.0, np.cumsum(np.abs(np.diff(vs))) / max(float(sweep_rate_v_per_s), 1.0e-9)]
            if sweep_rate_v_per_s is not None
            else np.arange(len(vs), dtype=float) * float(dt_step_s)
        )
        t_rst = (
            np.r_[0.0, np.cumsum(np.abs(np.diff(vr_neg))) / max(float(sweep_rate_v_per_s), 1.0e-9)]
            if sweep_rate_v_per_s is not None
            else np.arange(len(vr_neg), dtype=float) * float(dt_step_s)
        )
        has_tail = abs(float(vs[-1])) > 1.0e-9
        if has_tail:
            dv_l = abs(float(vs[-1] - vs[-2])) if len(vs) >= 2 else abs(float(vs[-1]))
            dt_tail = (
                abs(float(vs[-1])) / max(float(sweep_rate_v_per_s), 1.0e-9)
                if sweep_rate_v_per_s is not None
                else (abs(float(vs[-1])) / max(dv_l, 1.0e-9)) * float(dt_step_s)
            )
            v_cyc = np.r_[vs, 0.0, vr_neg[1:]]
            t_cyc = np.r_[t_set, t_set[-1] + dt_tail, t_set[-1] + dt_tail + t_rst[1:]]
        else:
            v_cyc = np.r_[vs, vr_neg[1:]]
            t_cyc = np.r_[t_set, t_set[-1] + t_rst[1:]]

        n_s = len(vs)
        rst_start = n_s if has_tail else n_s - 1
        aps = int(np.argmax(vs))
        apr = int(np.argmax(np.abs(vr_neg)))
        k_hrs_read = int(np.argmin(np.abs(vs[: aps + 1] - 0.50)))
        k_lrs_read = aps + int(np.argmin(np.abs(vs[aps:] - 0.25)))
        k_rst_entry = rst_start + int(np.argmin(np.abs(np.abs(vr_neg[: apr + 1]) - 0.20)))

        # Single universal dielectric floor (NO measurement-derived per-cycle floor!)
        floor_tot = (
            (4.0e-10 if bare else G_AUTO_ENDURANCE_FLOOR_1T1M_S)
            if g_dielectric_floor_total is None
            else float(g_dielectric_floor_total)
        )
        g_floor_vec = np.full(n_chains, floor_tot, dtype=float)

        # Initialize ONLY ONCE at Cycle 1!
        g_mat = np.repeat(self.canonical_bundle_from_total_g(float(g0_first_cycle)), n_chains, axis=0)
        e_mat = rng.normal(0.0, 1.0, size=(n_chains, m_sites))
        lam_vec = np.full(n_chains, float(self.core.prior_lambda(float(np.max(np.abs(vr_neg))))), dtype=float)

        g_hrs_start = np.empty((n_chains, n_cycles), dtype=float)
        g_hrs_end = np.empty((n_chains, n_cycles), dtype=float)
        g_lrs_set_read = np.empty((n_chains, n_cycles), dtype=float)
        g_lrs_rst_entry = np.empty((n_chains, n_cycles), dtype=float)
        i_hrs_read = np.empty((n_chains, n_cycles), dtype=float)
        i_lrs_read = np.empty((n_chains, n_cycles), dtype=float)
        k_eff_lrs = np.empty((n_chains, n_cycles), dtype=float)
        v_set_on = np.empty((n_chains, n_cycles), dtype=float)
        v_g50_rst = np.empty((n_chains, n_cycles), dtype=float)

        chain0_set_i = np.empty((n_cycles, n_s), dtype=float) if record_chain0_iv else None
        chain0_rst_i = np.empty((n_cycles, len(vr_neg)), dtype=float) if record_chain0_iv else None

        vs_out = vs[: aps + 1]
        vr_out = np.abs(vr_neg[: apr + 1])
        m_ref_rst = (vr_out >= 0.15) & (vr_out <= 0.32)

        rtn_state = None
        stress = np.zeros(n_chains)
        for c in range(n_cycles):
            g_hrs_start[:, c] = np.sum(g_mat, axis=1)
            sim = self.simulate_waveform_bundle(
                v_cyc,
                g0_init=g_hrs_start[:, c],
                g_bundle_init=g_mat,
                e_mat_init=e_mat,
                rtn_state_init=rtn_state,
                stress_init=stress,
                lam0_init=lam_vec,
                g_hrs_floor=g_floor_vec,
                fwd_1t=fc,
                rev_1t=rc,
                t_waveform=t_cyc,
                n_sub=n_sub,
                rng=rng,
            )

            g_st = sim["g_structural"]
            cur_abs = np.abs(sim["current"])
            g_hrs_end[:, c] = g_st[:, -1]
            g_lrs_set_read[:, c] = g_st[:, k_lrs_read]
            g_lrs_rst_entry[:, c] = g_st[:, k_rst_entry]
            i_hrs_read[:, c] = cur_abs[:, k_hrs_read]
            i_lrs_read[:, c] = cur_abs[:, k_lrs_read]
            k_eff_lrs[:, c] = sim["k_eff"][:, k_lrs_read]

            # Extract per-cycle V_SET (first crossing >= max(5*G_start, 30 nS)) & V_G50_RESET
            g_out_set = g_st[:, : aps + 1]
            g_rst_seg = np.c_[g_st[:, rst_start], g_st[:, rst_start + 1 : rst_start + 1 + apr]]
            for ch_i in range(n_chains):
                g_thr = max(5.0 * g_hrs_start[ch_i, c], 3.0e-8)
                cr_s = np.flatnonzero(g_out_set[ch_i] >= g_thr)
                v_set_on[ch_i, c] = float(vs_out[int(cr_s[0])]) if cr_s.size else float(vs_out[-1])

                g_ref = float(np.median(g_rst_seg[ch_i, m_ref_rst])) if np.any(m_ref_rst) else float(g_rst_seg[ch_i, 0])
                cr_r = np.flatnonzero((vr_out >= 0.32) & (g_rst_seg[ch_i] <= 0.5 * g_ref))
                v_g50_rst[ch_i, c] = float(vr_out[int(cr_r[0])]) if cr_r.size else float(vr_out[-1])

            if record_chain0_iv:
                chain0_set_i[c] = cur_abs[0, :n_s]
                chain0_rst_i[c] = np.r_[cur_abs[0, rst_start], cur_abs[0, rst_start + 1 :]]

            # AUTONOMOUS HANDOFF: carry exact physical bundle state into Cycle c + 1!
            g_mat = sim["g_bundle"][:, -1, :].copy()
            e_mat = sim["e_mat_end"].copy()
            rtn_state = sim["rtn_state_end"].copy()
            stress = sim["stress_end"]
            lam_vec = sim["lambda"][:, -1].copy()

        # Stationarity audit (burn-in first 10 cycles, compare early stationary [10:40] vs late [70:100])
        s_lo = min(10, n_cycles // 4)
        mid_hi = min(s_lo + max((n_cycles - s_lo) // 3, 5), n_cycles)
        late_lo = max(n_cycles - max((n_cycles - s_lo) // 3, 5), s_lo)
        hrs_early_med = float(np.median(np.log10(np.maximum(g_hrs_end[:, s_lo:mid_hi], 1.0e-15))))
        hrs_late_med = float(np.median(np.log10(np.maximum(g_hrs_end[:, late_lo:], 1.0e-15))))
        lrs_early_med = float(np.median(np.log10(np.maximum(g_lrs_set_read[:, s_lo:mid_hi], 1.0e-15))))
        lrs_late_med = float(np.median(np.log10(np.maximum(g_lrs_set_read[:, late_lo:], 1.0e-15))))

        out = {
            "cycle_index": np.arange(1, n_cycles + 1, dtype=int),
            "universal_dielectric_floor_S": floor_tot,
            "g_hrs_start": g_hrs_start,
            "g_hrs_end": g_hrs_end,
            "g_lrs_set_read": g_lrs_set_read,
            "g_lrs_rst_entry": g_lrs_rst_entry,
            "i_hrs_read_0p50V": i_hrs_read,
            "i_lrs_read_0p25V": i_lrs_read,
            "k_eff_lrs": k_eff_lrs,
            "v_set_turnon": v_set_on,
            "v_g50_reset": v_g50_rst,
            "stationary_hrs_quantiles_S": np.quantile(g_hrs_end[:, s_lo:], [0.15, 0.50, 0.85]),
            "stationary_lrs_quantiles_S": np.quantile(g_lrs_set_read[:, s_lo:], [0.15, 0.50, 0.85]),
            "stationary_k_eff_median": float(np.median(k_eff_lrs[:, s_lo:])),
            "hrs_drift_early_vs_late_decade": abs(hrs_late_med - hrs_early_med),
            "lrs_drift_early_vs_late_decade": abs(lrs_late_med - lrs_early_med),
        }
        if record_chain0_iv:
            out["chain0_set_current"] = chain0_set_i
            out["chain0_rst_current"] = chain0_rst_i
        return out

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
        dt_step_s: float = DT_B1500A_STEP_S,
        sweep_rate_v_per_s: float | None = None,
        seed: int = 20261214,
    ) -> dict[str, np.ndarray | float]:
        """Drop-in compatible full-loop cohort evaluator driven by the 4-parameter M=8 parallel bundle."""
        rng = np.random.default_rng(seed)
        cfg = self.config
        g0_arr = np.maximum(np.asarray(g0_pool, dtype=float), 1.0e-15)
        bare = gate_v is None

        idx_draw = rng.integers(0, len(g0_arr), size=n_mc)
        g0_mc = g0_arr[idx_draw]
        g_base_mc = 0.90 * g0_mc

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
            sim = self.simulate_waveform_bundle(
                v_loop,
                g0_mc,
                fwd_1t=fc,
                rev_1t=rc,
                v_reset_prev=v_reset_prev,
                t_waveform=t_loop,
                g_hrs_floor=g_base_mc,
                seed=int(rng.integers(1, 2**31 - 1)),
            )
            cur_mc = sim["current"]
            g_mc = sim["g_observed"]
            keff_mc = sim["k_eff"]
        else:
            n_bins = 5
            dv_bins = np.quantile(
                rng.normal(0.0, cfg.sigma_vth_1t_d2d_V, size=max(n_mc, 64)), np.linspace(0.10, 0.90, n_bins)
            )
            z_d2d_all = rng.normal(0.0, 1.0, size=n_mc)
            cur_chunks, g_chunks, keff_chunks = [], [], []
            for b_idx, inds in enumerate(np.array_split(np.arange(n_mc), n_bins)):
                if len(inds) == 0:
                    continue
                dv = float(dv_bins[b_idx])
                fc_b = nmos.monotone_table(gate_v, scale=1.0, offset_v=gate_offset_v + dv, vmax=6.0)
                rc_b = rev_1t_fn(float(np.clip(gate_v + (gate_offset_v - NMOS_GATE_OFFSET_V) + dv, 0.85, 1.55)))
                sim_b = self.simulate_waveform_bundle(
                    v_loop,
                    g0_mc[inds],
                    fwd_1t=fc_b,
                    rev_1t=rc_b,
                    v_reset_prev=v_reset_prev,
                    t_waveform=t_loop,
                    g_hrs_floor=g_base_mc[inds],
                    z_d2d=z_d2d_all[inds],
                    seed=int(rng.integers(1, 2**31 - 1)),
                )
                cur_chunks.append(sim_b["current"])
                g_chunks.append(sim_b["g_observed"])
                keff_chunks.append(sim_b["k_eff"])
            cur_mc = np.vstack(cur_chunks)
            g_mc = np.vstack(g_chunks)
            keff_mc = np.vstack(keff_chunks)

        n_s = len(v_set)
        aps = int(np.argmax(v_set))
        k_lrs = aps + int(np.argmin(np.abs(v_set[aps:] - 0.25)))
        ps_mc = np.abs(cur_mc[:, :n_s])
        rst_start = n_s if has_set_tail else n_s - 1
        pr_mc = np.abs(np.c_[cur_mc[:, rst_start], cur_mc[:, rst_start + 1 :]])
        s_q15, s_q50, s_q85 = np.quantile(ps_mc, [0.15, 0.50, 0.85], axis=0)
        r_q15, r_q50, r_q85 = np.quantile(pr_mc, [0.15, 0.50, 0.85], axis=0)
        return {
            "median_k_eff_lrs": float(np.median(keff_mc[:, k_lrs])),
            "set_samples": ps_mc,
            "rst_samples": pr_mc,
            "g_samples": g_mc,
            "k_eff_samples": keff_mc,
            "set_p15": s_q15,
            "set_p50": s_q50,
            "set_p85": s_q85,
            "rst_p15": r_q15,
            "rst_p50": r_q50,
            "rst_p85": r_q85,
        }
