from __future__ import annotations

import json
from pathlib import Path
import unittest

import numpy as np

from analysis.et_two_channel_model import StandaloneNMOS
from analysis.unified_compact_v46 import NMOS_GATE_OFFSET_V, UnifiedCompactV46
from vulcan2d.transistor import load_reverse_lookup

REPO_ROOT = Path(__file__).resolve().parents[1]
RESULTS_JSON = (
    REPO_ROOT
    / "docs"
    / "model-exploration"
    / "iterations"
    / "2026-11-29-02-准欧姆胖肚圆弧与双状态自洽闭环模型"
    / "iteration_2026_11_29_02_results.json"
)


class TestUnifiedCompactV46(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        payload = json.loads(RESULTS_JSON.read_text(encoding="utf-8"))
        assert payload["parameter_count"] == 12
        cls.model = UnifiedCompactV46.from_dict(payload["parameters"])
        cls.nmos = StandaloneNMOS.fit_fig2b(REPO_ROOT / "vulcan2d/data/fig2b_transistor_lookup.json")
        rev_lookup = load_reverse_lookup()
        vd = np.linspace(0.0, 2.0, 201)
        cls.fc_11 = cls.nmos.monotone_table(1.1, scale=1.0, offset_v=NMOS_GATE_OFFSET_V, vmax=6.0)
        cls.rc_11 = (vd, np.array([rev_lookup.current(float(v), 1.1) for v in vd]))

    def test_strict_monotonicity_and_signed_c1_current(self):
        g_grid = np.logspace(-15, -2, 200)
        for v_s in (-2.7, -1.7, -1.5, -0.8, -0.05, 0.05, 0.25, 0.50, 2.7):
            lam_v = float(self.model.prior_lambda(2.5)) if abs(v_s) > 2.0 else 1.0
            cur_mag = np.abs(self.model.current_signed(np.full_like(g_grid, v_s), g_grid, lam_0=lam_v))
            self.assertTrue(np.all(np.diff(cur_mag) > 0.0), f"Non-monotonic |I|(G) at V={v_s}")
        g_chk = np.array([2.0e-10, 1.5e-7, 4.5e-5])
        eps = 1.0e-6
        slope_pos = self.model.current_signed(np.full_like(g_chk, +eps), g_chk) / eps
        slope_neg = self.model.current_signed(np.full_like(g_chk, -eps), g_chk) / (-eps)
        np.testing.assert_allclose(slope_pos, g_chk, rtol=1e-4)
        np.testing.assert_allclose(slope_neg, g_chk, rtol=1e-4)

    def test_coupled_two_state_equivalence_and_multicycle_closure(self):
        # 1. Exact analytical C^1 rate continuity across V = 0
        g_states = np.array([3.0e-11, 5.0e-9, 1.5e-7, 2.0e-6, 5.5e-5])
        r_plus, _ = self.model.dlnG_ds(+1.0e-6, g_states, 1.0, self.fc_11, self.rc_11)
        r_minus, _ = self.model.dlnG_ds(-1.0e-6, g_states, 1.0, self.fc_11, self.rc_11)
        np.testing.assert_allclose(r_plus, r_minus, rtol=1e-6, atol=1e-8)

        # 2. Single-call continuous -1.70 V loop == sequential simulate_set + simulate_reset (EVEN AT -1.70 V!)
        v_set = np.r_[np.linspace(0.0, 5.0, 251), np.linspace(4.98, 0.0, 250)]
        v_rst = np.r_[np.linspace(0.0, -1.7, 171), np.linspace(-1.69, 0.0, 170)]
        v_concat = np.r_[v_set, v_rst[1:]]
        g0 = np.array([3.5e-8])
        fc_match = self.nmos.monotone_table(1.1, scale=1.0, offset_v=NMOS_GATE_OFFSET_V, vmax=5.5)

        cur_all, _, _, g_all, _ = self.model.integrate_waveform(
            v_concat, g0, fc_match, self.rc_11, v_reset_prev=1.7, step=0.0125
        )
        cur_s, _, _, g_end0, _, g_s = self.model.simulate_set(v_set, g0, self.nmos, 1.1, 1.7, step=0.0125)
        lam_end0 = self.model.last_set_end_lambda.copy()
        # Verify bridged LRS healed prior lambda(1.7V) ~ 1.28 back down to ~1.000!
        self.assertLess(float(lam_end0[0]), 1.005)

        cur_r, _, g_r = self.model.simulate_reset(
            v_rst, g_end0, self.rc_11, fwd_1t_curve=fc_match, step=0.0125, g_hrs_floor=0.90 * g0, lam0_entry=lam_end0
        )
        np.testing.assert_allclose(g_all[:, : len(v_set)], g_s, rtol=1e-10, atol=1e-18)
        np.testing.assert_allclose(g_all[:, len(v_set) - 1 :], g_r, rtol=1e-10, atol=1e-18)
        np.testing.assert_allclose(cur_all[:, len(v_set) - 1 :], cur_r, rtol=1e-10, atol=1e-18)

        # 3. Plump outward RESET arch check: at -0.50 V outward, current >> -0.50 V return by > 10x (13.4x vs v4.5's ~3.2x)!
        i_050_out = float(cur_r[0, 50])
        i_050_ret = float(cur_r[0, -51])
        self.assertGreater(i_050_out / i_050_ret, 10.0)
        self.assertGreaterEqual(float(g_all[0, -1]), float(0.88 * g0[0]))

    def test_plump_vs_soft_bridge_and_inversion(self):
        wave = np.r_[np.linspace(0.0, 5.0, 101), np.linspace(4.95, 0.0, 100)]
        idx_025 = 100 + int(np.argmin(np.abs(wave[100:] - 0.25)))
        c_09, _, _, g0_09, _, _ = self.model.simulate_set(wave, np.array([6.0e-10]), self.nmos, 0.9, 1.5, step=0.0125)
        c_14, _, _, g0_14, _, _ = self.model.simulate_set(wave, np.array([1.7e-9]), self.nmos, 1.4, 1.5, step=0.0125)
        self.assertLess(float(c_09[0, idx_025]), 0.60e-6)
        self.assertGreater(float(c_14[0, idx_025]), 5.00e-6)
        self.assertGreater(float(g0_14[0] / g0_09[0]), 20.0)

        for v_rd in (0.01, 0.25):
            g_true = np.array([5.0e-11, 2.0e-8, 3.0e-6, 4.0e-5])
            i_obs, _, _, _ = self.model.solve_circuit(
                v_rd, g_true, 1.0, self.model._prep_1t(self.fc_11), self.model._prep_1t(self.rc_11)
            )
            g_rec = self.model.invert_read_to_g0(v_rd, i_obs, self.fc_11, lam=1.0)
            np.testing.assert_allclose(np.log10(g_rec), np.log10(g_true), atol=5e-3)


if __name__ == "__main__":
    unittest.main()
