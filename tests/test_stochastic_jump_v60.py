from __future__ import annotations

import json
from pathlib import Path
import unittest

import numpy as np

from analysis.et_two_channel_model import StandaloneNMOS
from analysis.stochastic_jump_v60 import IntrinsicJumpConfig, IntrinsicStochasticV60
from analysis.unified_compact_v44 import NMOS_GATE_OFFSET_V
from analysis.unified_compact_v60 import UnifiedCompactV60
from vulcan2d.transistor import load_reverse_lookup

REPO_ROOT = Path(__file__).resolve().parents[1]
RESULTS_V60_JSON = (
    REPO_ROOT
    / "docs"
    / "model-exploration"
    / "iterations"
    / "2026-12-09-01-去补丁化统一第一性原理紧凑模型v6.0"
    / "iteration_2026_12_09_01_results.json"
)


class TestIntrinsicStochasticV60(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        payload = json.loads(RESULTS_V60_JSON.read_text(encoding="utf-8"))
        cls.core = UnifiedCompactV60.from_dict(payload["parameters"])
        cls.stoch = IntrinsicStochasticV60(cls.core)
        cls.nmos = StandaloneNMOS.fit_fig2b(REPO_ROOT / "vulcan2d/data/fig2b_transistor_lookup.json")
        cls.rev_lookup = load_reverse_lookup()
        vd = np.linspace(0.0, 2.0, 201)
        cls.fc_11 = cls.nmos.monotone_table(1.1, scale=1.0, offset_v=NMOS_GATE_OFFSET_V, vmax=6.0)
        cls.rc_11 = (vd, np.array([cls.rev_lookup.current(float(v), 1.1) for v in vd]))
        cls.fc_13 = cls.nmos.monotone_table(1.3, scale=1.0, offset_v=NMOS_GATE_OFFSET_V, vmax=6.0)
        cls.rc_13 = (vd, np.array([cls.rev_lookup.current(float(v), 1.3) for v in vd]))

    def test_transition_kernel_probability_axioms_and_regime_monotonicity(self):
        g_grid = np.array([2.0e-9, 1.5e-7, 5.0e-6, 2.0e-4])
        # 1. Under strong positive SET bias, growth probability dominates and rupture probability is zero
        k_pos = self.stoch.query_transition_kernel(
            +2.20, g_grid, lam_state=1.0, dt_s=0.020, fwd_1t=self.fc_13, rev_1t=self.rc_13
        )
        for key in ("P_grow_event", "P_snap_event", "P_peel_event", "P_any_rupture_event", "P_major_up_jump", "P_major_down_jump"):
            vals = k_pos[key]
            self.assertTrue(np.all((vals >= 0.0) & (vals <= 1.0)), f"{key} out of [0, 1]: {vals}")
        self.assertGreater(float(k_pos["P_grow_event"][0]), 0.15)
        self.assertEqual(float(k_pos["P_peel_event"][0]), 0.0)

        # 2. Near zero bias, sub-consolidated soft bridge (0.15 uS < G_cons) has higher snap hazard than consolidated plug (200 uS)
        k_zero = self.stoch.query_transition_kernel(
            +0.02, g_grid, lam_state=1.0, dt_s=0.050, fwd_1t=self.fc_11, rev_1t=self.rc_11
        )
        self.assertGreater(float(k_zero["P_snap_event"][1]), float(k_zero["P_snap_event"][3]) * 100.0)

        # 3. Under strong reverse RESET bias, peeling probability increases with |V_app| and jump quantum shrinks with G
        k_neg_lo = self.stoch.query_transition_kernel(-0.45, g_grid, dt_s=0.020, fwd_1t=self.fc_13, rev_1t=self.rc_13)
        k_neg_hi = self.stoch.query_transition_kernel(-1.35, g_grid, dt_s=0.020, fwd_1t=self.fc_13, rev_1t=self.rc_13)
        self.assertGreater(float(k_neg_hi["P_peel_event"][2]), float(k_neg_lo["P_peel_event"][2]))
        self.assertTrue(np.all(np.diff(k_neg_hi["jump_quantum_peel_lnG"]) <= 0.0))

    def test_mean_field_limit_consistency_as_jump_quanta_vanish(self):
        # When jump quanta -> 0, chi = 0 frozen, and RTN = 0, stochastic trajectory converges to deterministic v6.0 ODE
        cfg_mf = IntrinsicJumpConfig(
            mu_grow0_lnG=0.0,
            mu_peel0_lnG=0.0,
            mu_snap_lnG=0.0,
            sig_nuc_V=0.0,
            sig_sust_V=0.0,
            sig_ln_vrst_chi=0.0,
            sig_ln_gcons_chi=0.0,
            sig_ln_gbase_chi=0.0,
            rtn_amp_lnG=0.0,
            rtn_flip_prob_20ms=0.0,
        )
        stoch_mf = IntrinsicStochasticV60(self.core, cfg_mf)
        v_wave = np.r_[np.linspace(0.0, 5.0, 251), np.linspace(4.98, 0.0, 250), np.linspace(-0.02, -1.5, 75)]
        g0 = np.array([1.5e-8])
        sim_mf = stoch_mf.simulate_waveform_markov(
            v_wave, g0, fwd_1t=self.fc_11, rev_1t=self.rc_11, v_reset_prev=1.5, chi0_init=np.array([0.0]), enable_rtn=False
        )
        cur_det, _, _, g_det, _ = self.core.integrate_waveform(
            v_wave, g0, fwd_1t=self.fc_11, rev_1t=self.rc_11, v_reset_prev=1.5, step=0.005
        )
        nz = np.abs(v_wave) > 0.05
        max_dec_diff = float(np.max(np.abs(np.log10(np.abs(sim_mf["current"][0, nz]) / np.abs(cur_det[0, nz])))))
        self.assertLess(max_dec_diff, 0.035)
        self.assertAlmostEqual(
            float(np.log10(sim_mf["g_structural"][0, -1])), float(np.log10(g_det[0, -1])), delta=0.035
        )

    def test_mid_sweep_conditional_branching_and_single_curve_discrete_jumps(self):
        # From a single fixed mid-RESET state (G = 6 uS at V = -0.60 V), futures must genuinely branch (>0.25 dec spread)
        v_rem = np.linspace(-0.60, -1.50, 46)
        fc = self.stoch.forecast_from_mid_state(
            v_rem,
            g_current=6.0e-6,
            lam_current=1.0,
            g_hrs_floor=2.0e-9,
            fwd_1t=self.fc_13,
            rev_1t=self.rc_13,
            n_futures=96,
            seed=12345,
        )
        # At t0 (index 0), structural state is identical across all futures; by V = -1.35 V, trajectories branch widely
        spread_end_dec = float(np.log10(fc["g_p85"][-1] / fc["g_p15"][-1]))
        self.assertGreater(spread_end_dec, 0.30)
        self.assertTrue(np.all(np.diff(fc["P_cumulative_rupture_2x"]) >= -1.0e-12))
        self.assertGreater(float(fc["P_cumulative_rupture_2x"][-1]), 0.25)

    def test_reproducibility_and_emergent_set_hysteresis_hole(self):
        v_set = np.r_[np.linspace(0.0, 5.0, 251), np.linspace(4.98, 0.0, 250)]
        v_rst = np.r_[np.linspace(0.0, -1.5, 76), np.linspace(-1.48, 0.0, 75)]
        rev_fn = lambda g: (
            np.linspace(0.0, 2.0, 201),
            np.array([self.rev_lookup.current(float(v), float(g)) for v in np.linspace(0.0, 2.0, 201)]),
        )
        pool = 2.0e-10 * np.exp(np.linspace(-1.5, 1.5, 32))
        mc1 = self.stoch.simulate_ensemble_loop(
            v_set, v_rst, pool, self.nmos, 0.9, rev_1t_fn=rev_fn, n_mc=48, seed=77, sweep_rate_v_per_s=0.50
        )
        mc2 = self.stoch.simulate_ensemble_loop(
            v_set, v_rst, pool, self.nmos, 0.9, rev_1t_fn=rev_fn, n_mc=48, seed=77, sweep_rate_v_per_s=0.50
        )
        np.testing.assert_allclose(mc1["rst_p50"], mc2["rst_p50"], rtol=1e-12)
        ko = int(np.argmin(np.abs(v_set[:251] - 0.50)))
        kr = 250 + int(np.argmin(np.abs(v_set[250:] - 0.50)))
        self.assertGreater(float(mc1["set_p15"][kr]) / float(mc1["set_p85"][ko]), 15.0)


if __name__ == "__main__":
    unittest.main()
