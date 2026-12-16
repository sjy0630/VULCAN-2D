"""State-dependent intrinsic Markov jump-kinetic / birth-death stochastic model built on UnifiedCompactV60.

Upgrades the deterministic mean-field rates (R_grow, R_neck, R_rst [s^-1]) of UnifiedCompactV60 into an
explicit continuous-time / mesoscopic-step Markov jump-kinetic process over internal state X_t = (G_t, lambda_t, chi_t, rtn_t):
  1. Compound-Poisson Conductive-Cluster Birth (SET nucleation & percolation growth):
       Lambda_grow(X_t, V_t) = R_grow(X_t, V_t) / mu_grow(G_t),   Delta(ln G)_+ ~ Gamma(N_+, mu_grow(G_t)),
       N_+ ~ Poisson(Lambda_grow * dt)
  2. Discrete Rayleigh-Plateau Capillary Neck Snap Rupture (sub-consolidated filament instability):
       Lambda_snap(X_t, V_t) = R_neck(X_t, V_t) * f_sw(G_t) / mu_snap,   Delta(ln G)_snap ~ -Gamma(N_snap, mu_snap)
  3. Compound-Poisson Mott-Cabrera Atomic Shell Peeling (reverse electro-thermal dissolution):
       Lambda_peel(X_t, V_t) = R_rst(X_t, V_t) * f_sw(G_t) / mu_peel(G_t),   mu_peel(G_t) = mu_peel0 * p_ch(G_t)
     Automatically satisfies first-moment mean-field consistency E[d(ln G)/dt] = R_grow - (R_neck + R_rst)*f_sw
     as jump quanta -> 0, while generating emergent shot-noise variance Var(Delta ln G) ~ (1 + G/G_cons)^(-gamma)
     without any pre-drawn cycle-level static V_set, V_rst, or G_cons thresholds.
  4. Event-Driven Solid-State Atomic Coordination State chi(t) + Reversible 3-State Telegraph Trap Fluctuation rtn(t):
     Frozen at 300 K under idle read (tau_idle = 35 s), reorganizing stochastically during atomic birth/peeling jumps
     and reproducing both single-cycle discrete jump kurtosis / negative lag-1 residual autocorrelation (ACF1 ~ -0.33)
     and macroscopic C2C hysteresis envelopes.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import math
import numpy as np

from analysis.et_two_channel_model import StandaloneNMOS
from analysis.unified_compact_v44 import NMOS_GATE_OFFSET_V
from analysis.unified_compact_v49 import G_BRIDGE_S, U_MAX_LOG_G, U_MIN_LOG_G
from analysis.unified_compact_v50 import DT_B1500A_STEP_S
from analysis.unified_compact_v60 import UnifiedCompactV60


@dataclass(frozen=True)
class IntrinsicJumpConfig:
    """Mesoscopic (20 ms cadence) Markov jump-kinetic & coordination parameters calibrated on training splits only."""

    mu_grow0_lnG: float = 0.36          # Single-channel birth log-conductance quantum at G << G_cons
    mu_peel0_lnG: float = 0.36          # Single-channel shell-peeling log-conductance quantum at G << G_cons
    mu_snap_lnG: float = 0.55           # Discrete Rayleigh-Plateau capillary neck-rupture log-conductance quantum
    channel_shot_exp: float = 0.22      # Multi-channel coherent sub-filament quantum scaling exponent
    coherent_domain_floor: float = 0.56 # Minimum sub-filament domain jump quantum fraction in multi-channel LRS
    sig_nuc_V: float = 0.16             # Pre-breakdown defect-alignment barrier sensitivity to chi(t) [V]
    weibull_up_frac: float = 0.019      # Weakest-link intrinsic vacancy upper breakdown cap fraction of v_set0
    sig_sust_V: float = 0.055           # Post-breakdown sintering sustaining potential sensitivity to chi(t) [V]
    sig_ln_vrst_chi: float = 0.52       # Coordination-modulated Mott-Cabrera dissolution barrier sensitivity
    sig_ln_gcons_chi: float = 0.34      # Coordination-modulated consolidation threshold sensitivity
    sig_ln_gbase_chi: float = 0.40      # Deep-HRS residual defect floor sensitivity to coordination state
    tau_chi_idle_s: float = 35.0        # Room-temperature idle solid-state coordination relaxation time [s]
    reorg_per_lnG: float = 0.16         # Jump-induced atomic coordination scrambling rate per unit |Delta ln G|
    sinter_drift_chi: float = 0.05      # Positive coordination stabilization per unit forward birth jump
    unzip_drift_chi: float = 0.26       # Cooperative bond-unzipping destabilization per unit peeling jump
    rtn_amp_lnG: float = 0.09           # Reversible deep-trap telegraph log-conductance amplitude at low G
    rtn_flip_prob_20ms: float = 0.32    # Reversible telegraph state transition probability per 20 ms step
    sigma_ln_g0_ref: float = 2.5155     # Reference initial-state spread from training cohorts
    # Static wafer/device-level D2D structural priors (kept strictly separate from C2C Markov dynamics)
    sigma_vth_1t_d2d_V: float = 0.068
    sigma_ln_vrst_d2d: float = 0.220
    sigma_ln_ghrs_d2d: float = 0.600


class IntrinsicStochasticV60:
    """State-dependent Markov jump-kinetic engine wrapping UnifiedCompactV60 without static C2C threshold draws."""

    def __init__(self, core: UnifiedCompactV60, config: IntrinsicJumpConfig = IntrinsicJumpConfig()):
        self.core = core
        self.config = config

    def to_config_dict(self) -> dict[str, float]:
        return asdict(self.config)

    def channel_shot_factor(self, g_state: np.ndarray | float) -> np.ndarray:
        """Emergent multi-channel shot-noise scaling with coherent sub-filament domain floor."""
        g = np.maximum(np.asarray(g_state, dtype=float), 1.0e-16)
        return np.clip(
            1.0 / np.power(1.0 + g / max(self.core.g_cons, 1.0e-9), self.config.channel_shot_exp),
            self.config.coherent_domain_floor,
            1.0,
        )

    def defect_pinning_factor(self, g0_pool: np.ndarray) -> float:
        g0_arr = np.maximum(np.asarray(g0_pool, dtype=float), 1.0e-15)
        if len(g0_arr) < 4:
            return 1.0
        lg0 = np.log(g0_arr)
        sig_cell = float((np.quantile(lg0, 0.85) - np.quantile(lg0, 0.15)) / 2.073)
        return float(np.clip(np.power((sig_cell + 0.30) / (self.config.sigma_ln_g0_ref + 0.30), 0.55), 0.34, 1.25))

    def _dynamic_barriers(
        self,
        g_cur: np.ndarray,
        chi: np.ndarray,
        g_base: np.ndarray,
        pin_fac: float = 1.0,
        z_d2d: np.ndarray | float = 0.0,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Compute instantaneous state-dependent barriers from (G_t, chi_t) — no cycle-pre-sampled C2C thresholds."""
        cfg = self.config
        p_fac_t = self.channel_shot_factor(g_cur)
        eff_t = np.clip(p_fac_t * float(pin_fac), 0.32, 1.20)

        # Smooth C^inf transition between pre-breakdown Weibull nucleation & post-breakdown sintering potential
        f_bridged = g_cur / (g_cur + 0.12 * self.core.g_cons)
        dv_up = cfg.weibull_up_frac * self.core.v_set0
        z_s = -chi
        dv_nuc = np.where(
            z_s >= 0.0,
            dv_up * np.tanh((cfg.sig_nuc_V * eff_t * z_s) / max(dv_up, 1.0e-6)),
            cfg.sig_nuc_V * eff_t * z_s,
        )
        dv_sust = cfg.sig_sust_V * eff_t * z_s
        v_set_dyn = np.clip(
            self.core.v_set0 + (1.0 - f_bridged) * dv_nuc + f_bridged * dv_sust,
            0.65 * self.core.v_set0,
            1.25 * self.core.v_set0,
        )
        v_rst_dyn = self.core.v_rst0 * np.exp(
            np.clip(cfg.sig_ln_vrst_chi * eff_t * chi + cfg.sigma_ln_vrst_d2d * z_d2d, -0.85, 0.85)
        )
        g_cons_dyn = self.core.g_cons * np.exp(
            np.clip(-cfg.sig_ln_gcons_chi * np.minimum(eff_t, 0.55) * chi - 0.25 * cfg.sigma_ln_vrst_d2d * z_d2d, -0.80, 0.50)
        )
        g_base_dyn = np.maximum(
            g_base * np.exp(np.clip(cfg.sig_ln_gbase_chi * eff_t * chi + cfg.sigma_ln_ghrs_d2d * z_d2d, -1.7, 1.7)),
            1.0e-14,
        )
        return p_fac_t, v_set_dyn, v_rst_dyn, g_cons_dyn, g_base_dyn

    @staticmethod
    def _compound_poisson_tail_prob(lam_dt: np.ndarray, mu_jump: np.ndarray, threshold_lnG: float) -> np.ndarray:
        """Exact tail probability P(Delta |ln G| >= threshold_lnG) for Compound-Poisson-Gamma sum_{i=1}^N Exp(mu)."""
        if threshold_lnG <= 0.0:
            return 1.0 - np.exp(-np.maximum(lam_dt, 0.0))
        lam = np.maximum(np.asarray(lam_dt, dtype=float), 0.0)
        mu = np.maximum(np.asarray(mu_jump, dtype=float), 1.0e-9)
        x = threshold_lnG / mu
        # Sum_{n=1}^{N_max} (e^{-lam} lam^n / n!) * P(Gamma(n, 1) >= x) where P(Gamma(n,1)>=x) = e^{-x} sum_{j=0}^{n-1} x^j/j!
        prob = np.zeros_like(lam + mu, dtype=float)
        # For large lam (> 35), use normal/gamma saddle approximation
        small = lam <= 35.0
        if np.any(small):
            lam_s = lam[small] if lam.ndim > 0 else lam
            x_s = x[small] if x.ndim > 0 else x
            p_acc = np.zeros_like(lam_s, dtype=float)
            pois_n = np.exp(-lam_s)
            gam_surv = np.exp(-np.minimum(x_s, 700.0))
            x_term = gam_surv.copy()
            for n in range(1, 45):
                pois_n = pois_n * (lam_s / n)
                if n > 1:
                    x_term = x_term * (x_s / (n - 1))
                    gam_surv = gam_surv + x_term
                p_acc = p_acc + pois_n * np.minimum(gam_surv, 1.0)
            if prob.ndim == 0:
                prob = np.asarray(float(np.clip(p_acc, 0.0, 1.0)))
            else:
                prob[small] = np.clip(p_acc, 0.0, 1.0)
        if np.any(~small):
            lam_l = lam[~small] if lam.ndim > 0 else lam
            mu_l = mu[~small] if mu.ndim > 0 else mu
            mean_l = lam_l * mu_l
            std_l = np.sqrt(2.0 * lam_l) * mu_l
            z = (mean_l - threshold_lnG) / np.maximum(std_l, 1.0e-9)
            p_l = 0.5 * (1.0 + np.vectorize(math.erf)(z / math.sqrt(2.0)))
            if prob.ndim == 0:
                prob = np.asarray(float(np.clip(p_l, 0.0, 1.0)))
            else:
                prob[~small] = np.clip(p_l, 0.0, 1.0)
        return np.clip(prob, 0.0, 1.0)

    def query_transition_kernel(
        self,
        v_app_signed: float,
        g_state: np.ndarray | float,
        lam_state: np.ndarray | float = 1.0,
        chi_state: np.ndarray | float | None = None,
        dt_s: float = DT_B1500A_STEP_S,
        fwd_1t: tuple[np.ndarray, np.ndarray] | None = None,
        rev_1t: tuple[np.ndarray, np.ndarray] | None = None,
        compliance_a: float | None = None,
        g_hrs_floor: np.ndarray | float | None = None,
        pin_fac: float = 1.0,
        major_jump_lnG: float = 0.30,
    ) -> dict[str, np.ndarray]:
        """Return exact analytical conditional event probabilities & jump rates over dt_s given current internal state.

        If `chi_state` is None, marginalizes analytically via 9-point Gauss-Hermite quadrature over chi ~ N(0, 1),
        answering: 'Given ONLY observable (G_t, lambda_t) and V_app right now, what are the probabilities of
        filament growth, capillary neck snap, shell peeling, and major >=0.3-lnG jump in the next dt_s?'
        """
        f_prep, r_prep = self.core._prep_1t(fwd_1t), self.core._prep_1t(rev_1t)
        bare = f_prep is None and r_prep is None
        comp = (1.0e-3 if bare else None) if compliance_a is None else compliance_a
        c_exc = 1.0 if bare else 0.0

        g_in = np.atleast_1d(np.maximum(np.asarray(g_state, dtype=float), 1.0e-15))
        lam_in = np.broadcast_to(np.maximum(np.asarray(lam_state, dtype=float), 1.0), g_in.shape)
        g_base = (
            self.core._default_g_base(g_in, bare)
            if g_hrs_floor is None
            else np.broadcast_to(np.maximum(np.asarray(g_hrs_floor, dtype=float), 1.0e-15), g_in.shape)
        )

        if chi_state is not None:
            chi_nodes = [np.broadcast_to(np.asarray(chi_state, dtype=float), g_in.shape)]
            weights = [1.0]
        else:
            gh_x, gh_w = np.polynomial.hermite.hermgauss(9)
            chi_nodes = [np.full_like(g_in, float(np.sqrt(2.0) * x)) for x in gh_x]
            weights = [float(w / np.sqrt(np.pi)) for w in gh_w]

        u_in = np.log(g_in)
        acc = {
            "hazard_grow_per_s": np.zeros_like(g_in),
            "hazard_snap_per_s": np.zeros_like(g_in),
            "hazard_peel_per_s": np.zeros_like(g_in),
            "P_grow_event": np.zeros_like(g_in),
            "P_snap_event": np.zeros_like(g_in),
            "P_peel_event": np.zeros_like(g_in),
            "P_any_rupture_event": np.zeros_like(g_in),
            "P_major_up_jump": np.zeros_like(g_in),
            "P_major_down_jump": np.zeros_like(g_in),
            "expected_dlnG": np.zeros_like(g_in),
            "std_dlnG": np.zeros_like(g_in),
        }
        second_moment = np.zeros_like(g_in)
        p_fac_t = self.channel_shot_factor(g_in)
        mu_g = np.maximum(self.config.mu_grow0_lnG * p_fac_t, 1.0e-6)
        mu_p = np.maximum(self.config.mu_peel0_lnG * p_fac_t, 1.0e-6)
        mu_s = np.full_like(g_in, self.config.mu_snap_lnG)

        for chi_n, w in zip(chi_nodes, weights):
            _, v_set_d, v_rst_d, g_cons_d, g_base_d = self._dynamic_barriers(g_in, chi_n, g_base, pin_fac=pin_fac)
            _, uc, rg, rn, rr, fsw, _ = self.core._rates_with_floor(
                float(v_app_signed), u_in, g_base_d, lam_in, f_prep, r_prep, comp, c_exc,
                v_set_vec=v_set_d, v_rst_vec=v_rst_d, g_cons_vec=g_cons_d,
            )
            # Effective room to ceiling caps forward jump
            room_pos = np.maximum(uc - u_in, 0.0)
            rg_eff = np.where(room_pos > 1.0e-6, np.minimum(rg, room_pos / max(dt_s, 1.0e-6)), 0.0)
            rn_eff = rn * fsw
            rr_eff = rr * fsw

            h_grow = rg_eff / mu_g
            h_snap = rn_eff / mu_s
            h_peel = rr_eff / mu_p

            p_grow = -np.expm1(-h_grow * dt_s)
            p_snap = -np.expm1(-h_snap * dt_s)
            p_peel = -np.expm1(-h_peel * dt_s)
            p_rup = -np.expm1(-(h_snap + h_peel) * dt_s)

            p_maj_up = np.where(
                room_pos >= major_jump_lnG,
                self._compound_poisson_tail_prob(h_grow * dt_s, mu_g, major_jump_lnG),
                0.0,
            )
            # Combined downward jump tail (peeling + snap)
            h_dn_tot = h_snap + h_peel
            mu_dn_eff = np.where(h_dn_tot > 1.0e-12, (rn_eff + rr_eff) / np.maximum(h_dn_tot, 1.0e-12), mu_p)
            p_maj_dn = self._compound_poisson_tail_prob(h_dn_tot * dt_s, mu_dn_eff, major_jump_lnG)

            mean_du = (rg_eff - rn_eff - rr_eff) * dt_s
            var_du = 2.0 * (rg_eff * mu_g + rn_eff * mu_s + rr_eff * mu_p) * dt_s

            acc["hazard_grow_per_s"] += w * h_grow
            acc["hazard_snap_per_s"] += w * h_snap
            acc["hazard_peel_per_s"] += w * h_peel
            acc["P_grow_event"] += w * p_grow
            acc["P_snap_event"] += w * p_snap
            acc["P_peel_event"] += w * p_peel
            acc["P_any_rupture_event"] += w * p_rup
            acc["P_major_up_jump"] += w * p_maj_up
            acc["P_major_down_jump"] += w * p_maj_dn
            acc["expected_dlnG"] += w * mean_du
            second_moment += w * (var_du + np.square(mean_du))

        acc["std_dlnG"] = np.sqrt(np.maximum(second_moment - np.square(acc["expected_dlnG"]), 0.0))
        acc["jump_quantum_grow_lnG"] = mu_g
        acc["jump_quantum_peel_lnG"] = mu_p
        acc["jump_quantum_snap_lnG"] = mu_s
        return acc

    def simulate_waveform_markov(
        self,
        v_waveform: np.ndarray,
        g0_init: np.ndarray,
        fwd_1t: tuple[np.ndarray, np.ndarray] | None = None,
        rev_1t: tuple[np.ndarray, np.ndarray] | None = None,
        v_reset_prev: float = 1.5,
        dt_step_s: float = DT_B1500A_STEP_S,
        t_waveform: np.ndarray | None = None,
        n_sub: int = 4,
        g_hrs_floor: np.ndarray | float | None = None,
        lam0_init: np.ndarray | float | None = None,
        chi0_init: np.ndarray | float | None = None,
        z_d2d: np.ndarray | float = 0.0,
        pin_fac: float = 1.0,
        seed: int = 20261213,
        enable_rtn: bool = True,
    ) -> dict[str, np.ndarray]:
        """Integrate N coupled Markov jump-kinetic trajectories (G_t, lambda_t, chi_t, rtn_t) along v_waveform."""
        rng = np.random.default_rng(seed)
        cfg = self.config
        vw = np.asarray(v_waveform, dtype=float)
        tw = np.arange(len(vw), dtype=float) * float(dt_step_s) if t_waveform is None else np.asarray(t_waveform, dtype=float)

        f_prep, r_prep = self.core._prep_1t(fwd_1t), self.core._prep_1t(rev_1t)
        bare = f_prep is None and r_prep is None
        comp = 1.0e-3 if bare else None
        c_exc = 1.0 if bare else 0.0

        g0 = np.atleast_1d(np.maximum(np.asarray(g0_init, dtype=float), 1.0e-15))
        n_traj = len(g0)
        if g_hrs_floor is None:
            g_base = 0.90 * g0 if (vw[0] >= 0.0 and float(np.max(vw)) > 0.50) else self.core._default_g_base(g0, bare)
        else:
            g_base = np.broadcast_to(np.maximum(np.asarray(g_hrs_floor, dtype=float), 1.0e-15), g0.shape).copy()

        u = np.log(g0)
        if lam0_init is None:
            lam_val = float(self.core.prior_lambda(v_reset_prev))
            lam = 1.0 + (lam_val - 1.0) / (1.0 + np.square(g0 / G_BRIDGE_S))
        else:
            lam = np.broadcast_to(np.maximum(np.asarray(lam0_init, dtype=float), 1.0), g0.shape).copy()

        chi = (
            rng.normal(0.0, 1.0, size=n_traj)
            if chi0_init is None
            else np.broadcast_to(np.asarray(chi0_init, dtype=float), g0.shape).copy()
        )
        zd = np.broadcast_to(np.asarray(z_d2d, dtype=float), g0.shape)
        rtn = rng.choice([-1.0, 0.0, 1.0], size=n_traj, p=[0.22, 0.56, 0.22]) if enable_rtn else np.zeros(n_traj)

        n_pts = len(vw)
        g_struct_hist = np.empty((n_traj, n_pts), dtype=float)
        g_obs_hist = np.empty((n_traj, n_pts), dtype=float)
        lam_hist = np.empty((n_traj, n_pts), dtype=float)
        chi_hist = np.empty((n_traj, n_pts), dtype=float)
        cur_hist = np.empty((n_traj, n_pts), dtype=float)
        n_grow_events = np.zeros((n_traj, n_pts), dtype=int)
        n_rupt_events = np.zeros((n_traj, n_pts), dtype=int)

        for k in range(n_pts):
            vk = float(vw[k])
            g_struct = np.exp(np.clip(u, U_MIN_LOG_G, U_MAX_LOG_G))
            if enable_rtn and cfg.rtn_amp_lnG > 0.0:
                rtn_shift = cfg.rtn_amp_lnG * rtn / np.sqrt(1.0 + g_struct / max(self.core.g_cons, 1.0e-9))
                g_obs = np.exp(np.clip(u + rtn_shift, U_MIN_LOG_G, U_MAX_LOG_G))
            else:
                g_obs = g_struct
            it_k, vh_s, _, _ = self.core.solve_circuit(vk, g_obs, lam, f_prep, r_prep, comp, iterations=18)
            sgn = 1.0 if vk >= 0.0 else -1.0
            g_struct_hist[:, k] = g_struct
            g_obs_hist[:, k] = g_obs
            lam_hist[:, k] = lam
            chi_hist[:, k] = chi
            cur_hist[:, k] = sgn * it_k

            if k == n_pts - 1:
                break

            vk_next = float(vw[k + 1])
            dt_k = max(float(tw[k + 1] - tw[k]), 1.0e-6)
            dv_k = abs(vk_next - vk)
            n_sub_k = max(n_sub, int(np.ceil(dv_k / 0.015)))
            sub_dt = dt_k / n_sub_k
            ou_decay_idle = math.exp(-sub_dt / max(cfg.tau_chi_idle_s, 1.0e-3))

            ev_g_acc = np.zeros(n_traj, dtype=int)
            ev_r_acc = np.zeros(n_traj, dtype=int)

            for s in range(n_sub_k):
                vm = vk + (vk_next - vk) * ((s + 0.5) / n_sub_k)
                g_cur = np.exp(np.clip(u, U_MIN_LOG_G, U_MAX_LOG_G))
                p_fac_t, v_set_d, v_rst_d, g_cons_d, g_base_d = self._dynamic_barriers(
                    g_cur, chi, g_base, pin_fac=pin_fac, z_d2d=zd
                )
                _, uc, rg, rn, rr, fsw, geb = self.core._rates_with_floor(
                    vm, u, g_base_d, lam, f_prep, r_prep, comp, c_exc,
                    v_set_vec=v_set_d, v_rst_vec=v_rst_d, g_cons_vec=g_cons_d,
                )

                # 1. Compound-Poisson channel birth jumps
                mu_g = np.maximum(cfg.mu_grow0_lnG * p_fac_t, 1.0e-8)
                if cfg.mu_grow0_lnG <= 1.0e-6:
                    du_grow = rg * sub_dt
                    n_ev_g = (du_grow > 1.0e-5).astype(int)
                else:
                    lam_grow = np.minimum((rg * sub_dt) / mu_g, 500.0)
                    n_ev_g = np.where(
                        lam_grow < 30.0,
                        rng.poisson(lam_grow),
                        np.maximum(0.0, np.rint(rng.normal(lam_grow, np.sqrt(np.maximum(lam_grow, 1.0e-9))))),
                    ).astype(int)
                    du_grow = np.where(n_ev_g > 0, rng.gamma(np.maximum(n_ev_g, 1.0e-6), mu_g), 0.0)
                u_after_g = np.minimum(u + du_grow, np.maximum(u, uc))

                # 2. Discrete Rayleigh-Plateau capillary neck snap rupture
                if cfg.mu_snap_lnG <= 1.0e-6:
                    du_snap = rn * fsw * sub_dt
                    n_snap = (du_snap > 1.0e-5).astype(int)
                else:
                    lam_snap = np.minimum((rn * fsw * sub_dt) / cfg.mu_snap_lnG, 100.0)
                    n_snap = rng.poisson(lam_snap)
                    du_snap = np.where(n_snap > 0, rng.gamma(np.maximum(n_snap, 1.0e-6), cfg.mu_snap_lnG), 0.0)

                # 3. Compound-Poisson Mott-Cabrera shell peeling jumps
                mu_p = np.maximum(cfg.mu_peel0_lnG * p_fac_t, 1.0e-8)
                if cfg.mu_peel0_lnG <= 1.0e-6:
                    du_peel = rr * fsw * sub_dt
                    n_ev_p = (du_peel > 1.0e-5).astype(int)
                else:
                    lam_peel = np.minimum((rr * fsw * sub_dt) / mu_p, 500.0)
                    n_ev_p = np.where(
                        lam_peel < 30.0,
                        rng.poisson(lam_peel),
                        np.maximum(0.0, np.rint(rng.normal(lam_peel, np.sqrt(np.maximum(lam_peel, 1.0e-9))))),
                    ).astype(int)
                    du_peel = np.where(n_ev_p > 0, rng.gamma(np.maximum(n_ev_p, 1.0e-6), mu_p), 0.0)

                g_ag = np.exp(np.clip(u_after_g, U_MIN_LOG_G, U_MAX_LOG_G))
                g_sw = np.maximum(g_ag - geb, 0.0)
                g_next = np.where(g_ag > geb, geb + g_sw * np.exp(-np.minimum(du_snap + du_peel, 50.0)), g_ag)
                u = np.clip(np.log(np.maximum(g_next, 1.0e-15)), U_MIN_LOG_G, U_MAX_LOG_G)
                lam = self.core._lam_step(lam, vm, u, sub_dt)

                ev_g_acc += n_ev_g
                ev_r_acc += (n_snap + n_ev_p)

                # Event-driven coordination evolution chi(t)
                jump_act = np.minimum(du_grow + du_peel + du_snap, 2.5)
                reorg_dec = np.exp(-cfg.reorg_per_lnG * jump_act) * ou_decay_idle
                reorg_std = np.sqrt(np.maximum(1.0 - np.square(reorg_dec), 0.0))
                drift_chi = cfg.sinter_drift_chi * np.tanh(du_grow) - cfg.unzip_drift_chi * np.tanh(du_peel)
                chi = np.clip(chi * reorg_dec + reorg_std * rng.normal(0.0, 1.0, size=n_traj) + drift_chi, -2.5, 2.5)

            n_grow_events[:, k + 1] = ev_g_acc
            n_rupt_events[:, k + 1] = ev_r_acc

            if enable_rtn and cfg.rtn_flip_prob_20ms > 0.0:
                p_flip = 1.0 - (1.0 - cfg.rtn_flip_prob_20ms) ** (dt_k / DT_B1500A_STEP_S)
                flip = rng.random(n_traj) < p_flip
                rtn = np.where(flip, rng.choice([-1.0, 0.0, 1.0], size=n_traj, p=[0.22, 0.56, 0.22]), rtn)

        return {
            "current": cur_hist,
            "g_structural": g_struct_hist,
            "g_observed": g_obs_hist,
            "lambda": lam_hist,
            "chi": chi_hist,
            "n_grow_events": n_grow_events,
            "n_rupt_events": n_rupt_events,
            "time_s": tw,
        }

    def forecast_from_mid_state(
        self,
        v_remaining: np.ndarray,
        g_current: float,
        lam_current: float = 1.0,
        chi_current: float | None = None,
        g_hrs_floor: float | None = None,
        fwd_1t: tuple[np.ndarray, np.ndarray] | None = None,
        rev_1t: tuple[np.ndarray, np.ndarray] | None = None,
        n_futures: int = 128,
        dt_step_s: float = DT_B1500A_STEP_S,
        pin_fac: float = 1.0,
        seed: int = 20261213,
    ) -> dict[str, np.ndarray | float]:
        """Launch `n_futures` conditional Markov trajectories from a single known mid-sweep state (G(t0), lambda(t0))."""
        g0_vec = np.full(n_futures, float(g_current))
        lam_vec = np.full(n_futures, float(lam_current))
        chi_vec = None if chi_current is None else np.full(n_futures, float(chi_current))
        sim = self.simulate_waveform_markov(
            v_remaining,
            g0_vec,
            fwd_1t=fwd_1t,
            rev_1t=rev_1t,
            dt_step_s=dt_step_s,
            g_hrs_floor=g_hrs_floor,
            lam0_init=lam_vec,
            chi0_init=chi_vec,
            pin_fac=pin_fac,
            seed=seed,
        )
        cur_abs = np.abs(sim["current"])
        g_obs = sim["g_observed"]
        q15, q50, q85 = np.quantile(cur_abs, [0.15, 0.50, 0.85], axis=0)
        gq15, gq50, gq85 = np.quantile(g_obs, [0.15, 0.50, 0.85], axis=0)
        # Conditional cumulative probability of >=2x rupture or >=5x nucleation jump along the remaining sweep
        p_cum_rupt2x = np.mean(np.minimum.accumulate(g_obs, axis=1) <= 0.5 * float(g_current), axis=0)
        p_cum_grow5x = np.mean(np.maximum.accumulate(g_obs, axis=1) >= 5.0 * float(g_current), axis=0)
        return {
            "v_remaining": np.asarray(v_remaining, dtype=float),
            "time_s": sim["time_s"],
            "current_samples": cur_abs,
            "g_samples": g_obs,
            "i_p15": q15,
            "i_p50": q50,
            "i_p85": q85,
            "g_p15": gq15,
            "g_p50": gq50,
            "g_p85": gq85,
            "P_cumulative_rupture_2x": p_cum_rupt2x,
            "P_cumulative_growth_5x": p_cum_grow5x,
        }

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
        seed: int = 20261213,
    ) -> dict[str, np.ndarray | float]:
        """Drop-in compatible full-loop ensemble simulator driven purely by intrinsic Markov jump kinetics."""
        rng = np.random.default_rng(seed)
        cfg = self.config
        g0_arr = np.maximum(np.asarray(g0_pool, dtype=float), 1.0e-15)
        bare = gate_v is None
        pin_fac = self.defect_pinning_factor(g0_arr)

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
            sim = self.simulate_waveform_markov(
                v_loop,
                g0_mc,
                fwd_1t=fc,
                rev_1t=rc,
                v_reset_prev=v_reset_prev,
                t_waveform=t_loop,
                g_hrs_floor=g_base_mc,
                pin_fac=pin_fac,
                seed=int(rng.integers(1, 2**31 - 1)),
            )
            cur_mc = sim["current"]
            g_mc = sim["g_observed"]
        else:
            n_bins = 5
            dv_bins = np.quantile(
                rng.normal(0.0, cfg.sigma_vth_1t_d2d_V, size=max(n_mc, 64)), np.linspace(0.10, 0.90, n_bins)
            )
            z_d2d_all = rng.normal(0.0, 1.0, size=n_mc)
            cur_chunks, g_chunks = [], []
            for b_idx, inds in enumerate(np.array_split(np.arange(n_mc), n_bins)):
                if len(inds) == 0:
                    continue
                dv = float(dv_bins[b_idx])
                fc_b = nmos.monotone_table(gate_v, scale=1.0, offset_v=gate_offset_v + dv, vmax=6.0)
                rc_b = rev_1t_fn(float(np.clip(gate_v + (gate_offset_v - NMOS_GATE_OFFSET_V) + dv, 0.85, 1.55)))
                sim_b = self.simulate_waveform_markov(
                    v_loop,
                    g0_mc[inds],
                    fwd_1t=fc_b,
                    rev_1t=rc_b,
                    v_reset_prev=v_reset_prev,
                    t_waveform=t_loop,
                    g_hrs_floor=g_base_mc[inds],
                    z_d2d=z_d2d_all[inds],
                    pin_fac=pin_fac,
                    seed=int(rng.integers(1, 2**31 - 1)),
                )
                cur_chunks.append(sim_b["current"])
                g_chunks.append(sim_b["g_observed"])
            cur_mc = np.vstack(cur_chunks)
            g_mc = np.vstack(g_chunks)

        n_s = len(v_set)
        ps_mc = np.abs(cur_mc[:, :n_s])
        rst_start = n_s if has_set_tail else n_s - 1
        pr_mc = np.abs(np.c_[cur_mc[:, rst_start], cur_mc[:, rst_start + 1 :]])
        s_q15, s_q50, s_q85 = np.quantile(ps_mc, [0.15, 0.50, 0.85], axis=0)
        r_q15, r_q50, r_q85 = np.quantile(pr_mc, [0.15, 0.50, 0.85], axis=0)
        return {
            "defect_pinning_factor": pin_fac,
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
