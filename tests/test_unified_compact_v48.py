from __future__ import annotations

import json
from pathlib import Path
import unittest

import numpy as np

from analysis.et_two_channel_model import StandaloneNMOS
from analysis.unified_compact_v48 import (
    NMOS_GATE_OFFSET_V,
    StochasticVariabilityV48,
    UnifiedCompactV48,
    VariabilityConfig,
)
from vulcan2d.transistor import load_reverse_lookup

REPO_ROOT = Path(__file__).resolve().parents[1]
RESULTS_JSON = (
    REPO_ROOT
    / "docs"
    / "model-exploration"
    / "iterations"
    / "2026-12-01-01-金属桥烧结热标度与蒙特卡洛随机涨落包络"
    / "iteration_2026_12_01_01_results.json"
)


class TestUnifiedCompactV48(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        payload = json.loads(RESULTS_JSON.read_text(encoding="utf-8"))
        assert payload["parameter_count"] == 12
        cls.model = UnifiedCompactV48.from_dict(payload["parameters"])
        cls.var_cfg = VariabilityConfig(**payload["variability_config_task_separated"])
        cls.var_wrap = StochasticVariabilityV48(cls.model, cls.var_cfg)
        cls.nmos = StandaloneNMOS.fit_fig2b(REPO_ROOT / "vulcan2d/data/fig2b_transistor_lookup.json")
        cls.rev_lookup = load_reverse_lookup()
        vd = np.linspace(0.0, 2.0, 201)
        cls.fc_11 = cls.nmos.monotone_table(1.1, scale=1.0, offset_v=NMOS_GATE_OFFSET_V, vmax=6.0)
        cls.rc_11 = (vd, np.array([cls.rev_lookup.current(float(v), 1.1) for v in vd]))

    def test_strict_monotonicity_and_signed_c1_current(self):
        g_grid = np.logspace(-15, -2, 200)
        for v_s in (-2.7, -1.7, -1.5, -0.8, -0.05, 0.05, 0.25, 0.50, 2.7):
            lam_v = float(self.model.prior_lambda(2.5)) if abs(v_s) > 2.0 else 1.0
            cur_mag = np.abs(self.model.current_signed(np.full_like(g_grid, v_s), g_grid, lam_v))
            self.assertTrue(np.all(np.diff(cur_mag) > 0.0), f"Non-monotonic |I|(G) at V={v_s}")

        g_chk = np.array([2.0e-10, 1.8e-6, 4.5e-5])
        eps = 1.0e-6
        slope_pos = self.model.current_signed(np.full_like(g_chk, +eps), g_chk) / eps
        slope_neg = self.model.current_signed(np.full_like(g_chk, -eps), g_chk) / (-eps)
        np.testing.assert_allclose(slope_pos, g_chk, rtol=1e-4)
        np.testing.assert_allclose(slope_neg, g_chk, rtol=1e-4)

    def test_item1_metallic_sintering_and_bare_1m_wiedemann_franz_scaling(self):
        # 1A: 1.4 V hot-spot metallic sintering lifts +0.25 V retention above 5.0 uA while 0.9 V stays < 0.45 uA
        wave = np.r_[np.linspace(0.0, 5.0, 101), np.linspace(4.95, 0.0, 100)]
        idx_025 = 100 + int(np.argmin(np.abs(wave[100:] - 0.25)))
        c_09, _, _, g0_09, _, _ = self.model.simulate_set(wave, np.array([6.0e-10]), self.nmos, 0.9, 1.5, step=0.0125)
        c_14, _, _, g0_14, _, _ = self.model.simulate_set(wave, np.array([1.7e-9]), self.nmos, 1.4, 1.5, step=0.0125)
        self.assertLess(abs(float(c_09[0, idx_025])), 0.45e-6)
        self.assertGreater(abs(float(c_14[0, idx_025])), 5.0e-6)
        self.assertGreater(float(g0_14[0] / g0_09[0]), 50.0)

        # 1B: Bare 1M Wiedemann-Franz scaling avoids v4.7's premature 0.55 V collapse (retains >1.5 mA at -0.60 V)
        v_rst_bare = np.r_[np.linspace(0.0, -2.5, 251), np.linspace(-2.49, 0.0, 250)]
        cur_b, _, _ = self.model.simulate_reset(v_rst_bare, np.array([1.5e-2]), None, step=0.015, g_hrs_floor=np.array([2.0e-9]))
        self.assertGreater(abs(float(cur_b[0, 60])), 1.5e-3)
        self.assertLess(abs(float(cur_b[0, 160])), 5.0e-5)

    def test_item2_two_state_equivalence_and_seeded_monte_carlo_envelope(self):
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
            v_rst, g_end0, self.rc_11, fwd_1t_curve=fc_match, step=0.0125, g_hrs_floor=0.90 * g0, lam0_entry=self.model.last_set_end_lambda
        )
        np.testing.assert_allclose(g_all[:, : len(v_set)], g_s, rtol=1e-10, atol=1e-18)
        np.testing.assert_allclose(g_all[:, len(v_set) - 1 :], g_r, rtol=1e-10, atol=1e-18)
        np.testing.assert_allclose(cur_all[:, len(v_set) - 1 :], cur_r, rtol=1e-10, atol=1e-18)

        # Verify exact seed reproducibility and wide physical p15-p85 RESET envelope (>0.7 decade)
        rev_fn = lambda g: (
            np.linspace(0.0, 2.0, 201),
            np.array([self.rev_lookup.current(float(v), float(g)) for v in np.linspace(0.0, 2.0, 201)]),
        )
        mc1 = self.var_wrap.simulate_ensemble_loop(
            v_set, v_rst, np.array([1.2e-8, 2.0e-8, 3.5e-8]), self.nmos, 1.1, rev_1t_fn=rev_fn, n_mc=32, include_d2d=True, seed=42
        )
        mc2 = self.var_wrap.simulate_ensemble_loop(
            v_set, v_rst, np.array([1.2e-8, 2.0e-8, 3.5e-8]), self.nmos, 1.1, rev_1t_fn=rev_fn, n_mc=32, include_d2d=True, seed=42
        )
        np.testing.assert_allclose(mc1["rst_p15"], mc2["rst_p15"], rtol=1e-12)
        np.testing.assert_allclose(mc1["rst_p85"], mc2["rst_p85"], rtol=1e-12)
        width_dec = float(np.median(np.log10(mc1["rst_p85"][30:150] / mc1["rst_p15"][30:150])))
        self.assertGreater(width_dec, 0.70)


if __name__ == "__main__":
    unittest.main()
