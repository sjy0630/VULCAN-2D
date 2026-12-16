from __future__ import annotations

import json
import os
from pathlib import Path
import unittest

import numpy as np

from analysis.et_two_channel_model import StandaloneNMOS
from analysis.unified_compact_v60 import (
    DT_B1500A_STEP_S,
    HierarchicalVariabilityConfig,
    HierarchicalVariabilityV60,
    NMOS_GATE_OFFSET_V,
    UnifiedCompactV60,
)
from vulcan2d.transistor import load_reverse_lookup

REPO_ROOT = Path(__file__).resolve().parents[1]
RESULTS_JSON = (
    REPO_ROOT
    / "docs"
    / "model-exploration"
    / "iterations"
    / "2026-12-09-01-去补丁化统一第一性原理紧凑模型v6.0"
    / "iteration_2026_12_09_01_results.json"
)


class TestUnifiedCompactV60(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        results_path = Path(os.environ.get("VULCAN_V60_RESULTS_JSON", str(RESULTS_JSON)))
        payload = json.loads(results_path.read_text(encoding="utf-8"))
        assert payload["parameter_count"] == 12
        cls.model = UnifiedCompactV60.from_dict(payload["parameters"])
        cls.var_cfg = HierarchicalVariabilityConfig(**payload["variability_config_task_separated"])
        cls.var_wrap = HierarchicalVariabilityV60(cls.model, cls.var_cfg)
        cls.nmos = StandaloneNMOS.fit_fig2b(REPO_ROOT / "vulcan2d/data/fig2b_transistor_lookup.json")
        cls.rev_lookup = load_reverse_lookup()
        vd = np.linspace(0.0, 2.0, 201)
        cls.fc_09 = cls.nmos.monotone_table(0.9, scale=1.0, offset_v=NMOS_GATE_OFFSET_V, vmax=6.0)
        cls.rc_09 = (vd, np.array([cls.rev_lookup.current(float(v), 0.9) for v in vd]))
        cls.fc_11 = cls.nmos.monotone_table(1.1, scale=1.0, offset_v=NMOS_GATE_OFFSET_V, vmax=6.0)
        cls.rc_11 = (vd, np.array([cls.rev_lookup.current(float(v), 1.1) for v in vd]))
        cls.fc_13 = cls.nmos.monotone_table(1.3, scale=1.0, offset_v=NMOS_GATE_OFFSET_V, vmax=6.0)
        cls.rc_13 = (vd, np.array([cls.rev_lookup.current(float(v), 1.3) for v in vd]))
        cls.fc_14 = cls.nmos.monotone_table(1.4, scale=1.0, offset_v=NMOS_GATE_OFFSET_V, vmax=6.0)
        cls.rc_14 = (vd, np.array([cls.rev_lookup.current(float(v), 1.4) for v in vd]))

    def test_strict_monotonicity_zero_bias_continuity_and_bounded_thermal_r(self):
        self.assertEqual(len(self.model.to_dict()), 12)
        g_grid = np.logspace(-15, -2, 200)
        for v_s in (-2.7, -1.7, -1.5, -0.8, -0.05, 0.05, 0.25, 0.50, 2.7):
            lam_v = float(self.model.prior_lambda(2.5)) if abs(v_s) > 2.0 else 1.0
            cur_mag = np.abs(self.model.current_signed(np.full_like(g_grid, v_s), g_grid, lam_v))
            self.assertTrue(np.all(np.diff(cur_mag) > 0.0), f"Non-monotonic |I|(G) at V={v_s}")

        g_chk = np.array([2.0e-10, 1.8e-6, 4.5e-5, 1.2e-2])
        eps = 1.0e-6
        slope_pos = self.model.current_signed(np.full_like(g_chk, +eps), g_chk) / eps
        slope_neg = self.model.current_signed(np.full_like(g_chk, -eps), g_chk) / (-eps)
        np.testing.assert_allclose(slope_pos, g_chk, rtol=1e-4)
        np.testing.assert_allclose(slope_neg, g_chk, rtol=1e-4)

        for g_probe, fc_p, rc_p in [(1.6e-6, self.fc_11, self.rc_11), (1.4e-2, None, None)]:
            r_pos, _ = self.model.dlnG_dt(+1.0e-5, np.array([g_probe]), 1.0, fc_p, rc_p)
            r_neg, _ = self.model.dlnG_dt(-1.0e-5, np.array([g_probe]), 1.0, fc_p, rc_p)
            self.assertLess(abs(float(r_pos[0] - r_neg[0])), 1.0e-7)

        # Unified bounded thin-film thermal resistance R_th(G): zero 12 MK/W divergence and monotone above 4 uS
        rth_vals = self.model.thermal_r(g_grid)
        self.assertLess(float(np.max(rth_vals)), 1.5 * self.model.rth0)
        g_above = np.logspace(np.log10(4.0e-6), -2, 80)
        self.assertTrue(np.all(np.diff(self.model.thermal_r(g_above)) < 0.0))

    def test_smooth_bare_1m_peeling_and_sub_mdec_time_step_halving(self):
        v_rst_bare = np.r_[np.linspace(0.0, -2.5, 101), np.linspace(-2.5, 0.0, 101)]
        cur_b_c, _, _ = self.model.simulate_reset(
            v_rst_bare, np.array([1.45e-2]), None, step=0.006, g_hrs_floor=np.array([2.0e-9])
        )
        cur_b_f, _, _ = self.model.simulate_reset(
            v_rst_bare, np.array([1.45e-2]), None, step=0.003, g_hrs_floor=np.array([2.0e-9])
        )
        self.assertGreater(abs(float(cur_b_c[0, 24])), 1.5e-3)     # |I(-0.60 V)| > 1.5 mA
        self.assertGreater(abs(float(cur_b_c[0, 40])), 8.0e-5)     # |I(-1.00 V)| > 80 uA (gradual taper, zero cliff)
        self.assertLess(abs(float(cur_b_c[0, 40])), 9.0e-4)        # |I(-1.00 V)| < 0.9 mA (timely peeling onset)
        self.assertLess(abs(float(cur_b_c[0, 64])), 3.0e-5)        # |I(-1.60 V)| < 30 uA

        nz_b = np.abs(v_rst_bare) > 0.03
        sh_bare = float(np.max(np.abs(np.log10(np.abs(cur_b_c[0, nz_b]) / np.abs(cur_b_f[0, nz_b])))))
        self.assertLess(sh_bare, 0.005)

        v_rst_14 = np.r_[np.linspace(0.0, -1.5, 151), np.linspace(-1.5, 0.0, 151)]
        cur_14_c, _, _ = self.model.simulate_reset(
            v_rst_14, np.array([2.0e-5]), self.rc_14, fwd_1t_curve=self.fc_14, step=0.006, g_hrs_floor=np.array([1.5e-9])
        )
        cur_14_f, _, _ = self.model.simulate_reset(
            v_rst_14, np.array([2.0e-5]), self.rc_14, fwd_1t_curve=self.fc_14, step=0.003, g_hrs_floor=np.array([1.5e-9])
        )
        nz_14 = np.abs(v_rst_14) > 0.02
        sh_14 = float(np.max(np.abs(np.log10(np.abs(cur_14_c[0, nz_14]) / np.abs(cur_14_f[0, nz_14])))))
        self.assertLess(sh_14, 0.005)

    def test_cross_gate_1t1m_physics_concatenation_and_sweep_rate_consistency(self):
        # 1. Exact equivalence between single-call & sequential SET + RESET
        v_set = np.r_[np.linspace(0.0, 5.0, 251), np.linspace(4.98, 0.0, 250)]
        v_rst = np.r_[np.linspace(0.0, -1.7, 171), np.linspace(-1.69, 0.0, 170)]
        v_concat = np.r_[v_set, v_rst[1:]]
        g0 = np.array([1.5e-8])
        fc_match = self.nmos.monotone_table(1.1, scale=1.0, offset_v=NMOS_GATE_OFFSET_V, vmax=5.5)

        cur_all, _, _, g_all, _ = self.model.integrate_waveform(
            v_concat, g0, fc_match, self.rc_11, v_reset_prev=1.7, step=0.0125
        )
        _, _, _, g_end0, _, g_s = self.model.simulate_set(v_set, g0, self.nmos, 1.1, 1.7, step=0.0125)
        cur_r, _, g_r = self.model.simulate_reset(
            v_rst,
            g_end0,
            self.rc_11,
            fwd_1t_curve=fc_match,
            step=0.0125,
            g_hrs_floor=0.90 * g0,
            lam0_entry=self.model.last_set_end_lambda,
        )
        np.testing.assert_allclose(g_all[:, : len(v_set)], g_s, rtol=1e-10, atol=1e-18)
        np.testing.assert_allclose(g_all[:, len(v_set) - 1 :], g_r, rtol=1e-10, atol=1e-18)
        np.testing.assert_allclose(cur_all[:, len(v_set) - 1 :], cur_r, rtol=1e-10, atol=1e-18)

        # 2. Vg=1.1 V retains consolidated filament (G_end > G_consolidate) across both 0.50 V/s and 1.00 V/s
        for rate_dc in (0.50, 1.00):
            _, _, _, ge_11, _, _ = self.model.simulate_set(
                v_set, g0, self.nmos, 1.1, 1.7, step=0.015, sweep_rate_v_per_s=rate_dc
            )
            self.assertGreater(float(ge_11[0]), self.model.g_cons)

        # 3. Faster single ramps delay turn-on and suppress peak growth monotonically; ultrafast ramp suppresses 100 nS crossing
        v_ramp = np.linspace(0.0, 5.0, 501)
        v_ons, g_peaks = [], []
        for rate_vs in (0.10, 0.50, 12.0):
            _, _, _, g_ramp, _ = self.model.integrate_waveform(
                v_ramp, np.array([2.5e-9]), self.fc_11, self.rc_11, v_reset_prev=1.7, step=0.0125, sweep_rate_v_per_s=rate_vs
            )
            crossed = np.flatnonzero(g_ramp[0] >= 1.0e-7)
            v_ons.append(float(v_ramp[crossed[0]]) if crossed.size else None)
            g_peaks.append(float(g_ramp[0].max()))
        slow, medium, ultrafast = v_ons
        self.assertIsNotNone(slow)
        self.assertIsNotNone(medium)
        self.assertLess(slow, medium)
        self.assertIsNone(ultrafast)
        self.assertGreater(g_peaks[0], g_peaks[1])
        self.assertGreater(g_peaks[1], g_peaks[2])

        # 4. Constant-bias hold (dV = 0, dt > 0): potentiates state G(t) strictly monotonically in real time
        v_hold = np.full(76, 2.45)
        t_hold = np.arange(v_hold.size, dtype=float) * DT_B1500A_STEP_S
        _, _, _, g_hold, _ = self.model.integrate_waveform(
            v_hold, g0, self.fc_11, self.rc_11, v_reset_prev=1.5, step=0.015, t_waveform=t_hold
        )
        self.assertTrue(np.all(np.diff(g_hold[0]) > 0.0))
        self.assertGreater(float(g_hold[0, -1]), float(g_hold[0, 0]) * 2.0)

    def test_hierarchical_poisson_mc_reproducibility(self):
        v_set = np.r_[np.linspace(0.0, 5.0, 251), np.linspace(4.98, 0.0, 250)]
        v_rst = np.r_[np.linspace(0.0, -1.7, 86), np.linspace(-1.68, 0.0, 85)]
        rev_fn = lambda g: (
            np.linspace(0.0, 2.0, 201),
            np.array([self.rev_lookup.current(float(v), float(g)) for v in np.linspace(0.0, 2.0, 201)]),
        )
        pool = np.array([1.2e-8, 2.0e-8, 3.5e-8])
        mc_a = self.var_wrap.simulate_ensemble_loop(
            v_set, v_rst, pool, self.nmos, 1.1, rev_1t_fn=rev_fn, n_mc=32, include_d2d=False, seed=42
        )
        mc_b = self.var_wrap.simulate_ensemble_loop(
            v_set, v_rst, pool, self.nmos, 1.1, rev_1t_fn=rev_fn, n_mc=32, include_d2d=False, seed=42
        )
        np.testing.assert_allclose(mc_a["rst_p15"], mc_b["rst_p15"], rtol=1e-12)
        np.testing.assert_allclose(mc_a["rst_p85"], mc_b["rst_p85"], rtol=1e-12)

    def test_positive_set_not_capped_by_higher_hrs_floor_and_mc_hysteresis_open(self):
        # Regression: g_hrs_floor > g0 (which occurs in ~40% of MC samples) must never cap positive SET g_ceil.
        v_set = np.r_[np.linspace(0.0, 5.0, 251), np.linspace(4.98, 0.0, 250)]
        g0 = np.array([2.0e-10])
        g_floor_hi = np.array([1.0e-9])
        cur, _, _, g_w, _ = self.model.integrate_waveform(
            v_set, g0, fwd_1t=self.fc_13, rev_1t=self.rc_13, v_reset_prev=1.5, step=0.015, g_hrs_floor=g_floor_hi
        )
        self.assertGreater(float(g_w[0, 250]), 1.0e-6)
        self.assertGreater(abs(float(cur[0, 475])) / abs(float(cur[0, 25])), 1000.0)

        # In MC ensembles, SET return p15 must stay well above SET outward p85 (open hysteresis window).
        v_rst = np.r_[np.linspace(0.0, -1.5, 76), np.linspace(-1.48, 0.0, 75)]
        rev_fn = lambda g: (
            np.linspace(0.0, 2.0, 201),
            np.array([self.rev_lookup.current(float(v), float(g)) for v in np.linspace(0.0, 2.0, 201)]),
        )
        pool = 2.0e-10 * np.exp(np.linspace(-1.0, 1.0, 32))
        mc = self.var_wrap.simulate_ensemble_loop(
            v_set, v_rst, pool, self.nmos, 1.3, rev_1t_fn=rev_fn, v_reset_prev=1.5, n_mc=48, include_d2d=True, seed=20261209
        )
        ko = int(np.argmin(np.abs(v_set[:251] - 0.50)))
        kr = 250 + int(np.argmin(np.abs(v_set[250:] - 0.50)))
        self.assertGreater(float(mc["set_p15"][kr]) / float(mc["set_p85"][ko]), 100.0)

        # Even at low gate Vg = 0.9 V (0.50 V/s) with wide g0 spread (full-cohort regime), Weibull weakest-link
        # nucleation preserves a clear >15x SET hysteresis window between return p15 and outward p85.
        pool_09 = 2.0e-10 * np.exp(np.linspace(-2.5, 2.5, 64))
        mc_09 = self.var_wrap.simulate_ensemble_loop(
            v_set,
            v_rst,
            pool_09,
            self.nmos,
            0.9,
            rev_1t_fn=rev_fn,
            v_reset_prev=1.5,
            n_mc=64,
            include_d2d=False,
            seed=20261209,
            sweep_rate_v_per_s=0.50,
        )
        self.assertGreater(float(mc_09["set_p15"][kr]) / float(mc_09["set_p85"][ko]), 15.0)


if __name__ == "__main__":
    unittest.main()
