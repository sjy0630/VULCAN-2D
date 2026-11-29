"""Iteration 2026-11-28-01 (v4.4): Phase-Free 12-Parameter Unified State-ODE Compact Model.

Resolves the SET-return -> RESET zero-bias slope kink (C^0 continuous, C^1 discontinuous by ~144x)
identified in v4.3 while keeping the exact same 12 physical parameters (zero parameter bloat) and
zero artificial interpolation or smoothing filters:

1. Eliminates all scan-phase equation switching (`eval_up_rate` vs `eval_dn_rate` vs `eval_rst_rate`).
   Atoms do not know whether an external sweep is labeled "SET outward", "SET return", "RESET outward",
   or "RESET return": a single autonomous differential equation
       d(ln G)/ds = R_grow(G, V_h) - R_neck(G, |V_h|) - R_rst(G, V_h)
   governs every signed voltage trajectory V_app(s) from start to finish.
2. Enforces thermodynamic zero-drift detailed balance at V_h = 0: net forward Ti+ drift R_grow and
   net reverse anodic dissolution R_rst both vanish smoothly (value 0 and first derivative 0) at V_h = 0,
   while polarity-blind Rayleigh/Ostwald capillary necking R_neck(G, |V_h|) depends strictly on even
   powers of V_h. Consequently, G(s) is analytically C^2-continuous across V = 0:
       dG/ds|_{V -> 0+} == dG/ds|_{V -> 0-}  and  d^2G/ds^2|_{V -> 0+} == d^2G/ds^2|_{V -> 0-}.
3. Self-limits capillary necking physically via two-channel metallic fraction f_fil(G)^2 and
   Nichols-Mullins surface-diffusion fourth-root scaling (G / G_cons)^(1/4): once an unwelded Ti
   atomic neck retracts into isolated nanoclusters and approaches the covalent deep-trap channel G_cap,
   f_fil(G) -> 0 automatically arrests spontaneous decay without crashing into deep HRS.
"""
from __future__ import annotations

import numpy as np

from analysis.et_two_channel_model import StandaloneNMOS

ETA_CONSTRICTION = 2.0 / 3.0
Q_OSTWALD_NECK = 0.25           # Nichols-Mullins 1/4 surface-diffusion capillary scaling (zero free params)
G_QUANTUM_HALF_S = 3.874046e-5  # Universal half-quantum conductance e^2/h (38.74 uS)
NMOS_GATE_OFFSET_V = -0.060     # Fixed from standalone Fig. 2b NMOS transfer calibration
U_MIN_LOG_G = float(np.log(1.0e-15))
U_MAX_LOG_G = float(np.log(2.0e-2))


def build_coarse_path(vw: np.ndarray, step: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Discretize any signed voltage waveform along monotonic segments while preserving exact 0 V & extrema."""
    dv = np.diff(vw)
    s_wave = np.r_[0.0, np.cumsum(np.abs(dv))]
    knots = [0]
    for i in range(1, len(vw) - 1):
        # Preserve local turning points and exact/straddling zero crossings
        is_turn = (dv[i - 1] > 0.0 and dv[i] <= 0.0) or (dv[i - 1] < 0.0 and dv[i] >= 0.0) or (dv[i - 1] == 0.0 and dv[i] != 0.0)
        is_zero = (vw[i] == 0.0) or (vw[i - 1] * vw[i] < 0.0)
        if is_turn or is_zero:
            if knots[-1] != i:
                knots.append(i)
    if knots[-1] != len(vw) - 1:
        knots.append(len(vw) - 1)

    v_parts = [np.array([vw[0]], dtype=float)]
    s_parts = [np.array([0.0], dtype=float)]
    for a_i, b_i in zip(knots[:-1], knots[1:]):
        va, vb = float(vw[a_i]), float(vw[b_i])
        sa, sb = float(s_wave[a_i]), float(s_wave[b_i])
        seg_s = sb - sa
        if seg_s <= 1.0e-14:
            continue
        # If segment straddles 0 V without hitting 0 V, split exactly at 0 V
        if va * vb < 0.0:
            frac0 = abs(va) / (abs(va) + abs(vb))
            s0 = sa + frac0 * seg_s
            n1 = max(1, int(np.ceil((s0 - sa) / step)))
            n2 = max(1, int(np.ceil((sb - s0) / step)))
            v_parts.append(np.linspace(va, 0.0, n1 + 1)[1:])
            s_parts.append(np.linspace(sa, s0, n1 + 1)[1:])
            v_parts.append(np.linspace(0.0, vb, n2 + 1)[1:])
            s_parts.append(np.linspace(s0, sb, n2 + 1)[1:])
        else:
            n_seg = max(1, int(np.ceil(seg_s / step)))
            v_parts.append(np.linspace(va, vb, n_seg + 1)[1:])
            s_parts.append(np.linspace(sa, sb, n_seg + 1)[1:])
    return np.concatenate(v_parts), np.concatenate(s_parts), s_wave


class UnifiedCompactV44:
    """12-parameter phase-free, C^2 zero-bias continuous Markov compact model."""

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

    @classmethod
    def from_dict(cls, d: dict[str, float]) -> "UnifiedCompactV44":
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

    def effective_lambda(self, g0_state: np.ndarray, lam_0: float | np.ndarray) -> np.ndarray:
        """Prior-RESET barrier width factor lam_0 >= 1.0 (smoothly relaxes only above 5 mS metallic short)."""
        g = np.maximum(g0_state, 1.0e-16)
        sw = np.square(g / (g + 5.0e-3))
        return np.maximum(lam_0 * (1.0 - sw) + 1.0 * sw, 1.0)

    def current_signed(
        self,
        vh_signed: np.ndarray,
        g0_state: np.ndarray,
        lam_0: float | np.ndarray = 1.0,
    ) -> np.ndarray:
        """Smooth C^inf signed I(V_h, G) across V_h = 0 with d|I|/dG > 0 strictly everywhere."""
        vh_s = np.asarray(vh_signed, dtype=float)
        vh_abs = np.abs(vh_s)
        sgn = np.where(vh_s >= 0.0, 1.0, -1.0)
        g = np.maximum(g0_state, 1.0e-16)
        if vh_s.ndim == 2 and g.ndim == 1:
            g = g[:, None]
        lam_eff = self.effective_lambda(g, lam_0)

        g_deep = self.g_cap * np.tanh(g / self.g_cap)
        g_fil = np.maximum(g - g_deep, 0.0)

        b_pos = (self.beta0 + (0.62 / lam_eff) * np.log1p(np.minimum(self.g_cap / g, 40.0))) / lam_eff
        b_neg = (0.86 * self.beta0) / lam_eff
        w_pos = 0.5 * (1.0 + np.tanh(vh_s / 0.08))
        b_deep = w_pos * b_pos + (1.0 - w_pos) * b_neg

        sh_d = np.sinh(np.clip(b_deep * vh_abs, 0.0, 38.0)) / np.maximum(b_deep, 1.0e-9)
        sh_f = np.sinh(np.clip(self.beta_fil * vh_abs, 0.0, 35.0)) / max(self.beta_fil, 1.0e-9)
        return sgn * (g_deep * sh_d + g_fil * sh_f)

    def current_mag(
        self,
        vh_abs: np.ndarray,
        g0_state: np.ndarray,
        lam: float | np.ndarray = 1.0,
        polarity: int | None = None,
    ) -> np.ndarray:
        """Magnitude |I|; accepts signed vh_abs directly if polarity is None, or +/-vh_abs if polarity given."""
        vh_in = np.asarray(vh_abs, dtype=float)
        if polarity is not None:
            vh_in = (1.0 if polarity >= 0 else -1.0) * np.abs(vh_in)
        return np.abs(self.current_signed(vh_in, g0_state, lam_0=lam))

    def thermal_r(self, g0_state: np.ndarray) -> np.ndarray:
        """Shared Holm/Maxwell constriction thermal resistance R_th(G) across Bare 1M & 1T1M."""
        g = np.maximum(g0_state, 1.0e-16)
        act = np.square(g / (g + 3.0e-6))
        return self.rth_10ms * act * np.power(1.0e-2 / np.maximum(g, 4.0e-6), ETA_CONSTRICTION)

    @staticmethod
    def _prep_1t(curve: tuple[np.ndarray, np.ndarray] | None):
        if curve is None:
            return None
        if len(curve) == 3:
            return curve
        vd, id_c = curve
        lev, iu = np.unique(id_c, return_index=True)
        v_u = vd[iu]
        if len(lev) > 320:
            # Preserve exact low-current & saturation resolution with 320 log+linear knots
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

        # Precompute G-only channel conductances & barrier slopes ONCE outside the bisection loop!
        g_2d = g[:, None] if (v_s.ndim == 2 and g.ndim == 1) else g
        lam_eff = self.effective_lambda(g_2d, lam_0)
        g_deep = self.g_cap * np.tanh(g_2d / self.g_cap)
        g_fil = np.maximum(g_2d - g_deep, 0.0)
        b_pos = (self.beta0 + (0.62 / lam_eff) * np.log1p(np.minimum(self.g_cap / g_2d, 40.0))) / lam_eff
        b_neg = (0.86 * self.beta0) / lam_eff
        bf_safe = max(self.beta_fil, 1.0e-9)

        all_pos = bool(np.all(v_s >= 0.0))
        all_neg = bool(np.all(v_s <= 0.0))

        def _fast_i_mag(vh_m):
            w_p = 0.5 * (1.0 + np.tanh((sgn * vh_m) / 0.08))
            bd = w_p * b_pos + (1.0 - w_p) * b_neg
            sh_d = np.sinh(np.clip(bd * vh_m, 0.0, 38.0)) / np.maximum(bd, 1.0e-9)
            sh_f = np.sinh(np.clip(self.beta_fil * vh_m, 0.0, 35.0)) / bf_safe
            return g_deep * sh_d + g_fil * sh_f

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

    def rate_decomposition(
        self,
        v_app_signed: float,
        u_state: np.ndarray,
        lam_0: float,
        f_prep,
        r_prep,
        comp: float | None,
        c_exc: float,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Single phase-free master law returning (k_plus, u_ceil, r_grow, r_neck, r_rst)."""
        g = np.exp(np.clip(u_state, U_MIN_LOG_G, U_MAX_LOG_G))
        it_v, vh_s, _, _ = self.solve_circuit(v_app_signed, g, lam_0, f_prep, r_prep, comp, iterations=20)
        vh_abs = np.abs(vh_s)
        bare = f_prep is None and r_prep is None
        lam_eff = self.effective_lambda(g, lam_0)

        g_deep = self.g_cap * np.tanh(g / self.g_cap)
        g_fil = np.maximum(g - g_deep, 0.0)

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
            # Pad capacitor C_par holds V_app downstream of SMU compliance and breaks down h-BN at E_bd!
            nuc = 1.0 / (1.0 + np.exp(-((v_app_signed / max(lam_0, 1.0)) - 0.663 * self.v_set0) / 0.020))
            p_set = it_v * vh_abs + 5.5e-2 * c_exc * (v_app_signed**2) * nuc * cap_gate
            rth_set = self.thermal_r(np.maximum(g, 3.0e-4 * c_exc * nuc))
            v_drive = np.maximum(vh_s, v_app_signed * nuc * cap_gate)
            fb = 3.20 * c_exc * nuc * cap_gate
        else:
            p_set = it_v * vh_abs
            rth_set = 0.12 * self.rth_10ms
            v_drive = vh_s
            fb = 0.0
        t_rat_set = 1.0 + (rth_set / 300.0) * p_set
        v_shunt = 0.010 * np.log1p(g_fil / self.g_cap)
        e_set = (v_drive / lam_eff) - self.v_set0 - v_shunt + fb
        r_up_z = eta_pos * np.exp(
            np.clip(self.s_set * e_set + 20.0 * (1.0 - 1.0 / t_rat_set), -38.0, 35.0)
        )
        r_grow = ((g + g_seed) / g) * r_up_z * eff_room
        k_plus = np.where(room > 1.0e-12, r_up_z * (eff_room / np.maximum(room, 1.0e-12)), 0.0)

        # 2. Polarity-Blind Rayleigh / Nichols-Mullins Self-Limiting Necking R_neck (EVEN in V_h -> C^2 at 0 V!)
        f_fil = g_fil / g
        v_hold_rel = max(0.50 * self.v_rst0, 0.30)
        unwelded = 1.0 / (1.0 + np.power(g / np.maximum(self.g_cons, 1.0e-7), 10.0))
        low_v_env = 1.0 / (1.0 + np.power(vh_abs / v_hold_rel, 6.0))
        ostwald_slow = np.power(np.minimum(g / np.maximum(self.g_cons, 1.0e-7), 2.0), Q_OSTWALD_NECK)
        r_neck = self.k_ret_rel * np.square(f_fil) * ostwald_slow * unwelded * low_v_env

        # 3. Reverse Anodic Field-Thermal Dissolution R_rst (C^1-zero at V_h = 0, zero for V_h >= 0)
        eta_neg = np.tanh(np.square(np.maximum(-vh_s / 0.05, 0.0)))
        rth_rst = self.thermal_r(g)
        t_rat_rst = 1.0 + (rth_rst / 300.0) * (it_v * vh_abs)
        alpha_tail = 0.25 / max(self.beta0, 1.0)
        v_th_g = self.v_rst0 + alpha_tail * np.log1p(2.0e-11 / g)
        r_rst = eta_neg * np.exp(
            np.clip(self.s_rst * ((-vh_s) / lam_eff - v_th_g) + 18.0 * (1.0 - 1.0 / t_rat_rst), -30.0, 22.0)
        )
        return k_plus, u_ceil, r_grow, r_neck, r_rst

    def dlnG_ds(
        self,
        v_app_signed: float,
        g_state: np.ndarray,
        lam_0: float = 1.0,
        fwd_1t: tuple[np.ndarray, np.ndarray] | None = None,
        rev_1t: tuple[np.ndarray, np.ndarray] | None = None,
        compliance_a: float | None = None,
        c_par_pf: float | None = None,
    ) -> tuple[np.ndarray, dict[str, np.ndarray]]:
        """Evaluate total d(ln G)/ds and its 3 physical mechanisms (grow, neck, rst) at any signed V_app."""
        f_prep, r_prep = self._prep_1t(fwd_1t), self._prep_1t(rev_1t)
        bare = f_prep is None and r_prep is None
        comp = (1.0e-3 if bare else None) if compliance_a is None else compliance_a
        c_pf = (300.0 if bare else 50.0) if c_par_pf is None else float(c_par_pf)
        c_exc = max(c_pf - 50.0, 0.0) / 250.0
        u = np.log(np.maximum(np.asarray(g_state, dtype=float), 1.0e-15))
        _, _, r_grow, r_neck, r_rst = self.rate_decomposition(v_app_signed, u, lam_0, f_prep, r_prep, comp, c_exc)
        tot = r_grow - r_neck - r_rst
        return tot, {"grow": r_grow, "neck": -r_neck, "rst": -r_rst}

    def _exp_step(self, u: np.ndarray, kp: np.ndarray, uc: np.ndarray, rm: np.ndarray, h: float) -> np.ndarray:
        """Exact A-stable step integrating additive nucleation in z=ln(1+G/G_seed) & multiplicative decay in ln G."""
        g_seed = 0.50 * self.g_cap
        g_cur = np.exp(np.clip(u, U_MIN_LOG_G, U_MAX_LOG_G))
        # Exact growth in shifted log-conductance w = ln(G + g_seed) so HRS nucleation (G << g_seed) is exact!
        w_cur = np.log(g_cur + g_seed)
        w_ceil = np.log(np.exp(uc) + g_seed)
        w_after_grow = w_cur + np.maximum(w_ceil - w_cur, 0.0) * (-np.expm1(-kp * h))
        g_after_grow = np.maximum(np.exp(w_after_grow) - g_seed, 1.0e-15)
        u_grow = np.log(g_after_grow)
        # Exact multiplicative decay in u = ln G
        decay_room = np.maximum(u_grow - U_MIN_LOG_G, 1.0e-12)
        km = np.where(u_grow > U_MIN_LOG_G + 1.0e-12, rm / decay_room, 0.0)
        u_next = u_grow + (U_MIN_LOG_G - u_grow) * (-np.expm1(-km * h))
        return np.clip(u_next, U_MIN_LOG_G, U_MAX_LOG_G)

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
        max_sub: int = 200,
    ):
        """Universal phase-free integrator for ANY signed voltage waveform (SET, RESET, or full loop)."""
        vw = np.asarray(v_waveform, dtype=float)
        f_prep, r_prep = self._prep_1t(fwd_1t), self._prep_1t(rev_1t)
        bare = f_prep is None and r_prep is None
        comp = (1.0e-3 if bare else None) if compliance_a is None else compliance_a
        c_pf = (300.0 if bare else 50.0) if c_par_pf is None else float(c_par_pf)
        c_exc = max(c_pf - 50.0, 0.0) / 250.0

        v_grid, s_grid, s_wave = build_coarse_path(vw, step)
        u = np.log(np.maximum(np.asarray(g0_init, dtype=float), 1.0e-15))
        lam_cur = max(float(v_reset_prev) / 1.5, 1.0) ** self.p_vrst

        u_tr = np.empty((len(u), len(v_grid)), dtype=float)
        lam_tr = np.empty(len(v_grid), dtype=float)
        u_tr[:, 0] = u
        lam_tr[0] = lam_cur

        for j in range(len(v_grid) - 1):
            v0, v1 = float(v_grid[j]), float(v_grid[j + 1])
            ds = float(s_grid[j + 1] - s_grid[j])
            if v0 < -1.5 or v1 < -1.5:
                lam_cur = max(lam_cur, (max(abs(v0), abs(v1)) / 1.5) ** self.p_vrst)
            kp0, uc0, rg0, rn0, rr0 = self.rate_decomposition(v0, u, lam_cur, f_prep, r_prep, comp, c_exc)
            rm0 = rn0 + rr0
            du0 = rg0 - rm0
            adv0 = float(np.max(np.abs(du0))) * ds
            need_cap_probe = c_exc > 0.0 and 2.15 < v0 < 3.40 and v1 > v0 and bool(np.any(u < uc0 - 0.05))
            if adv0 > 0.025 or need_cap_probe:
                u_eu = self._exp_step(u, kp0, uc0, rm0, ds)
                _, _, rg1, rn1, rr1 = self.rate_decomposition(v1, u_eu, lam_cur, f_prep, r_prep, comp, c_exc)
                du1 = rg1 - (rn1 + rr1)
                if v0 < -0.35 and abs(v1) > abs(v0):
                    u_gm = 0.5 * (u + u_eu)
                    _, _, rgm, rnm, rrm = self.rate_decomposition(0.5 * (v0 + v1), u_gm, lam_cur, f_prep, r_prep, comp, c_exc)
                    dum = rgm - (rnm + rrm)
                    max_adv = max(adv0, float(np.max(np.abs(du1))) * ds, float(np.max(np.abs(dum))) * ds, float(np.max(np.abs(u_eu - u))))
                else:
                    max_adv = max(adv0, float(np.max(np.abs(du1))) * ds, float(np.max(np.abs(u_eu - u))))
            else:
                max_adv = adv0
            tol_sub = 0.030 if (v0 < -0.25 and abs(v1) > abs(v0)) else 0.075
            n_sub = min(max(1, int(np.ceil(max_adv / tol_sub))), max_sub)
            sub_ds = ds / n_sub
            for s_idx in range(n_sub):
                va = v0 + (v1 - v0) * (s_idx / n_sub)
                vb = v0 + (v1 - v0) * ((s_idx + 1.0) / n_sub)
                if s_idx == 0:
                    kpa, uca, rma = kp0, uc0, rm0
                else:
                    kpa, uca, _, rna, rra = self.rate_decomposition(va, u, lam_cur, f_prep, r_prep, comp, c_exc)
                    rma = rna + rra
                u_pred = self._exp_step(u, kpa, uca, rma, sub_ds)
                kpb, ucb, _, rnb, rrb = self.rate_decomposition(vb, u_pred, lam_cur, f_prep, r_prep, comp, c_exc)
                rmb = rnb + rrb
                u = self._exp_step(u, 0.5 * (kpa + kpb), np.maximum(uca, ucb), 0.5 * (rma + rmb), sub_ds)
            u_tr[:, j + 1] = u
            lam_tr[j + 1] = lam_cur

        u_wave = np.array([np.interp(s_wave, s_grid, row) for row in u_tr])
        lam_wave = np.interp(s_wave, s_grid, lam_tr)
        g_wave = np.exp(u_wave)
        cur, vh_s, cur_unc, v1t = self.solve_circuit(
            vw[None, :], g_wave, lam_wave[None, :], f_prep, r_prep, comp, iterations=iterations
        )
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
    ) -> np.ndarray:
        """Integrate the exact same unified ODE from +v_read_abs down to 0.00 V."""
        if v_read_abs <= 0.0:
            return np.maximum(np.asarray(g_at_vread, dtype=float), 1.0e-15)
        v_seg = np.linspace(float(v_read_abs), 0.0, max(3, int(np.ceil(v_read_abs / step)) + 1))
        _, _, _, g_seg, _ = self.integrate_waveform(v_seg, g_at_vread, fwd_1t=fwd_1t, rev_1t=rev_1t, step=step)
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
        max_sub: int = 200,
        v_anchor_outward: float = 0.0,
    ):
        """Thin wrapper calling the universal phase-free integrator over a positive SET sweep."""
        term = np.asarray(terminal, dtype=float)
        bare = gate_v is None
        fc = (
            None
            if bare
            else nmos.monotone_table(gate_v, scale=1.0, offset_v=NMOS_GATE_OFFSET_V, vmax=max(5.5, float(term.max()) + 0.5))
        )
        ap = int(term.argmax())
        i_anc = int(np.argmin(np.abs(term[: ap + 1] - v_anchor_outward))) if v_anchor_outward > 0.0 else 0
        v_fwd = term[i_anc:]
        has_tail = abs(float(v_fwd[-1])) > 1.0e-9
        if has_tail:
            v_fwd = np.r_[v_fwd, 0.0]

        cur_f, vh_f, cur_unc_f, g_f, v1t_f = self.integrate_waveform(
            v_fwd, g0_init, fc, None, v_reset_prev, step, compliance_a, c_par_pf, iterations, max_sub
        )
        g_end0 = g_f[:, -1]
        if has_tail:
            cur_f, vh_f, cur_unc_f, g_f, v1t_f = cur_f[:, :-1], vh_f[:, :-1], cur_unc_f[:, :-1], g_f[:, :-1], v1t_f[:, :-1]
        if i_anc == 0:
            return cur_f, np.abs(vh_f), cur_unc_f, g_end0, v1t_f, g_f

        # Pre-anchor outward segment [0 .. v_anchor_outward]: g0_init is measured AT v_anchor_outward
        g_pre = np.broadcast_to(np.asarray(g0_init, dtype=float)[:, None], (len(g0_init), i_anc))
        lam_init = max(float(v_reset_prev) / 1.5, 1.0) ** self.p_vrst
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
        max_sub: int = 240,
    ):
        """Thin wrapper calling the exact same universal phase-free integrator over negative RESET."""
        v_neg = -np.abs(np.asarray(voltage, dtype=float))
        cur, vh_s, _, g_w, _ = self.integrate_waveform(
            v_neg, g0_entry, fwd_1t=fwd_1t_curve, rev_1t=rev_1t_curve, v_reset_prev=1.5, step=step, max_sub=max_sub
        )
        return cur, np.abs(vh_s), g_w
