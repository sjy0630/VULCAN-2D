from __future__ import annotations

import json
from pathlib import Path
import unittest

import numpy as np

from analysis.et_two_channel_model import StandaloneNMOS
from analysis.parallel_bundle_v60 import (
    G_MIN_SITE_S,
    ParallelBundleConfig,
    ParallelBundleStochasticV60,
)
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


class TestParallelBundleStochasticV60(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        payload = json.loads(RESULTS_V60_JSON.read_text(encoding="utf-8"))
        cls.core = UnifiedCompactV60.from_dict(payload["parameters"])
        cls.bundle = ParallelBundleStochasticV60(cls.core)
        cls.nmos = StandaloneNMOS.fit_fig2b(REPO_ROOT / "vulcan2d/data/fig2b_transistor_lookup.json")
        cls.rev_lookup = load_reverse_lookup()
        vd = np.linspace(0.0, 2.0, 201)
        cls.rev_fn = lambda g: (vd, np.array([cls.rev_lookup.current(float(v), float(g)) for v in vd]))
        cls.fc_09 = cls.nmos.monotone_table(0.9, scale=1.0, offset_v=NMOS_GATE_OFFSET_V, vmax=6.0)
        cls.rc_09 = cls.rev_fn(0.9)
        cls.fc_11 = cls.nmos.monotone_table(1.1, scale=1.0, offset_v=NMOS_GATE_OFFSET_V, vmax=6.0)
        cls.rc_11 = cls.rev_fn(1.1)
        cls.fc_13 = cls.nmos.monotone_table(1.3, scale=1.0, offset_v=NMOS_GATE_OFFSET_V, vmax=6.0)
        cls.rc_13 = cls.rev_fn(1.3)

    def test_mean_field_convergence_to_unified_compact_v60(self):
        self.assertEqual(self.bundle.c2c_parameter_count(), 4)
        cfg_mf1 = ParallelBundleConfig(
            delta_u_jump_lnG=0.0,
            sigma_site=0.0,
            kappa_crowd=0.0,
            sigma_rtn_lnG=0.0,
            n_sites=1,
            rtn_flip_prob_20ms=0.0,
        )
        mf1 = ParallelBundleStochasticV60(self.core, cfg_mf1)
        v_wave = np.r_[np.linspace(0.0, 5.0, 251), np.linspace(4.98, 0.0, 250), np.linspace(-0.02, -1.5, 75)]
        g0 = np.array([1.5e-8])
        sim_mf = mf1.simulate_waveform_bundle(
            v_wave, g0, fwd_1t=self.fc_11, rev_1t=self.rc_11, v_reset_prev=1.5, n_sub=4, enable_rtn=False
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

    def test_emergent_channel_count_and_shot_noise_scaling(self):
        # 1. Analytical effective jump quantum shrinks monotonically as G recruits more parallel sub-channels
        g_grid = np.array([2.0e-9, 2.0e-7, 3.0e-6, 1.0e-5, 1.0e-2])
        ker = self.bundle.query_transition_kernel(-0.90, g_grid, dt_s=0.020, fwd_1t=self.fc_13, rev_1t=self.rc_13)
        for key in ("P_grow_event", "P_snap_event", "P_peel_event", "P_any_rupture_event", "P_major_any_jump"):
            self.assertTrue(np.all((ker[key] >= 0.0) & (ker[key] <= 1.0)), f"{key} out of [0, 1]")
        self.assertTrue(np.all(np.diff(ker["K_eff_channels"][1:]) > 0.0))
        self.assertTrue(np.all(np.diff(ker["effective_bundle_quantum_lnG"][1:]) < 0.0))

        # 2. Dynamical LRS K_eff rises monotonically across 0.9 V -> 1.3 V -> Bare 1M
        v_set_1t = np.r_[np.linspace(0.0, 5.0, 126), np.linspace(4.96, 0.0, 125)]
        v_rst_1t = np.r_[np.linspace(0.0, -1.5, 39), np.linspace(-1.46, 0.0, 38)]
        mc_09 = self.bundle.simulate_ensemble_loop(
            v_set_1t, v_rst_1t, np.array([5.0e-10, 1.5e-9]), self.nmos, 0.9,
            rev_1t_fn=self.__class__.rev_fn, n_mc=24, sweep_rate_v_per_s=0.50, seed=11
        )
        mc_13 = self.bundle.simulate_ensemble_loop(
            v_set_1t, v_rst_1t, np.array([3.0e-9, 1.2e-8]), self.nmos, 1.3,
            rev_1t_fn=self.__class__.rev_fn, n_mc=24, sweep_rate_v_per_s=0.50, seed=13
        )
        v_set_1m = np.r_[np.linspace(0.0, 3.0, 151), np.linspace(2.98, 0.0, 150)]
        v_rst_1m = np.r_[np.linspace(0.0, -2.5, 126), np.linspace(-2.48, 0.0, 125)]
        mc_1m = self.bundle.simulate_ensemble_loop(
            v_set_1m, v_rst_1m, np.array([4.0e-10, 1.0e-9]), None, None, n_mc=16, seed=15
        )
        self.assertGreater(float(mc_13["median_k_eff_lrs"]), 1.65 * float(mc_09["median_k_eff_lrs"]))
        self.assertGreater(float(mc_1m["median_k_eff_lrs"]), 6.5)

    def test_hotspot_crowding_single_channel_identity_and_multichannel_acceleration(self):
        b_zero = ParallelBundleStochasticV60(self.core, ParallelBundleConfig(kappa_crowd=0.0))
        b_high = ParallelBundleStochasticV60(self.core, ParallelBundleConfig(kappa_crowd=1.38))

        # Single active channel (K_eff -> 1): kappa_crowd term vanishes for the conducting channel
        g_single = np.full((1, 8), G_MIN_SITE_S)
        g_single[0, 0] = 3.0e-6
        k0_s = b_zero.query_transition_kernel(-0.85, 3.0e-6, g_bundle=g_single, fwd_1t=self.fc_13, rev_1t=self.rc_13, seed=9)
        kh_s = b_high.query_transition_kernel(-0.85, 3.0e-6, g_bundle=g_single, fwd_1t=self.fc_13, rev_1t=self.rc_13, seed=9)
        self.assertAlmostEqual(
            float(k0_s["hazard_peel_per_s"][0]), float(kh_s["hazard_peel_per_s"][0]),
            delta=0.02 * max(float(k0_s["hazard_peel_per_s"][0]), 1.0e-6)
        )

        # Multi-channel bundle (K_eff = 4, G_tot = 12 uS): sibling thermal crosstalk strongly accelerates peeling
        g_multi = np.full((1, 8), G_MIN_SITE_S)
        g_multi[0, :4] = 3.0e-6
        k0_m = b_zero.query_transition_kernel(-0.85, 1.2e-5, g_bundle=g_multi, fwd_1t=self.fc_13, rev_1t=self.rc_13, seed=9)
        kh_m = b_high.query_transition_kernel(-0.85, 1.2e-5, g_bundle=g_multi, fwd_1t=self.fc_13, rev_1t=self.rc_13, seed=9)
        self.assertGreater(float(kh_m["hazard_peel_per_s"][0]), 2.5 * float(k0_m["hazard_peel_per_s"][0]))

    def test_autonomous_100_cycle_endurance_stationarity_without_reset(self):
        v_set = np.r_[np.linspace(0.0, 5.0, 126), np.linspace(4.96, 0.0, 125)]
        v_rst = np.r_[np.linspace(0.0, -1.7, 44), np.linspace(-1.66, 0.0, 43)]
        endur = self.bundle.simulate_autonomous_endurance(
            v_set,
            v_rst,
            n_cycles=100,
            n_chains=3,
            nmos=self.nmos,
            gate_v=1.1,
            rev_1t_fn=self.__class__.rev_fn,
            sweep_rate_v_per_s=1.00,
            n_sub=1,
            seed=20261214,
            record_chain0_iv=False,
        )
        self.assertLess(float(endur["hrs_drift_early_vs_late_decade"]), 0.35)
        self.assertLess(float(endur["lrs_drift_early_vs_late_decade"]), 0.30)
        hrs_med = float(endur["stationary_hrs_quantiles_S"][1])
        lrs_med = float(endur["stationary_lrs_quantiles_S"][1])
        self.assertGreater(lrs_med / hrs_med, 100.0)

    def test_reproducibility_mid_sweep_branching_and_set_hysteresis_hole(self):
        v_rem = np.linspace(-0.60, -1.50, 46)
        fc = self.bundle.forecast_from_mid_state(
            v_rem, g_current=8.0e-6, lam_current=1.0, g_hrs_floor=2.0e-9,
            fwd_1t=self.fc_13, rev_1t=self.rc_13, n_futures=64, seed=321
        )
        self.assertGreater(float(np.log10(fc["g_p85"][-1] / fc["g_p15"][-1])), 0.30)
        self.assertTrue(np.all(np.diff(fc["P_cumulative_rupture_2x"]) >= -1.0e-12))

        v_set = np.r_[np.linspace(0.0, 5.0, 251), np.linspace(4.98, 0.0, 250)]
        v_rst = np.r_[np.linspace(0.0, -1.5, 76), np.linspace(-1.48, 0.0, 75)]
        pool = 2.0e-10 * np.exp(np.linspace(-1.5, 1.5, 32))
        mc1 = self.bundle.simulate_ensemble_loop(
            v_set, v_rst, pool, self.nmos, 0.9, rev_1t_fn=self.__class__.rev_fn, n_mc=48, seed=77, sweep_rate_v_per_s=0.50
        )
        mc2 = self.bundle.simulate_ensemble_loop(
            v_set, v_rst, pool, self.nmos, 0.9, rev_1t_fn=self.__class__.rev_fn, n_mc=48, seed=77, sweep_rate_v_per_s=0.50
        )
        np.testing.assert_allclose(mc1["rst_p50"], mc2["rst_p50"], rtol=1e-12)
        ko = int(np.argmin(np.abs(v_set[:251] - 0.50)))
        kr = 250 + int(np.argmin(np.abs(v_set[250:] - 0.50)))
        self.assertGreater(float(mc1["set_p15"][kr]) / float(mc1["set_p85"][ko]), 15.0)

    def test_zero_parameter_lateral_coalescence_ablation(self):
        self.assertEqual(self.bundle.c2c_parameter_count(), 4)
        b_uncoal = ParallelBundleStochasticV60(self.core, ParallelBundleConfig(enable_coalescence=False))
        b_coal = ParallelBundleStochasticV60(self.core, ParallelBundleConfig(enable_coalescence=True))

        # 1. 1.3 V high-conductance (15-30 uS) major jump probability rises >3x without adding parameters
        g_hot = np.array([1.5e-5, 3.0e-5])
        k_off = b_uncoal.query_transition_kernel(-1.05, g_hot, dt_s=0.020, fwd_1t=self.fc_13, rev_1t=self.rc_13, n_quad_samples=160, seed=42)
        k_on = b_coal.query_transition_kernel(-1.05, g_hot, dt_s=0.020, fwd_1t=self.fc_13, rev_1t=self.rc_13, n_quad_samples=160, seed=42)
        self.assertGreater(float(np.mean(k_on["P_major_any_jump"])), 3.0 * float(np.mean(k_off["P_major_any_jump"])))

        # 2. Bare 1M continuous autonomous HRS median compresses >5x from ~8 nS toward sub-nS empirical regime
        vs_1m = np.r_[np.linspace(0.0, 3.0, 151), np.linspace(2.98, 0.0, 150)]
        vr_1m = np.r_[np.linspace(0.0, -2.5, 126), np.linspace(-2.48, 0.0, 125)]
        ed_off = b_uncoal.simulate_autonomous_endurance(
            vs_1m, vr_1m, n_cycles=24, n_chains=3, g0_first_cycle=6.0e-10, seed=20261215, record_chain0_iv=False
        )
        ed_on = b_coal.simulate_autonomous_endurance(
            vs_1m, vr_1m, n_cycles=24, n_chains=3, g0_first_cycle=6.0e-10, seed=20261215, record_chain0_iv=False
        )
        hrs_off = float(ed_off["stationary_hrs_quantiles_S"][1])
        hrs_on = float(ed_on["stationary_hrs_quantiles_S"][1])
        self.assertLess(hrs_on, 0.20 * hrs_off)
        self.assertLess(hrs_on, 1.5e-9)


if __name__ == "__main__":
    unittest.main()
