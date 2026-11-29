from __future__ import annotations

import json
from pathlib import Path
import unittest

import numpy as np

from analysis.et_two_channel_model import StandaloneNMOS
from analysis.unified_compact_v45 import NMOS_GATE_OFFSET_V, UnifiedCompactV45
from vulcan2d.transistor import load_reverse_lookup

REPO_ROOT = Path(__file__).resolve().parents[1]
RESULTS_JSON = (
    REPO_ROOT
    / "docs"
    / "model-exploration"
    / "iterations"
    / "2026-11-29-01-量子通道拆分与闭环高阻态跨器件RESET修复"
    / "iteration_2026_11_29_01_results.json"
)


class TestUnifiedCompactV45(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        payload = json.loads(RESULTS_JSON.read_text(encoding="utf-8"))
        assert payload["parameter_count"] == 12
        cls.model = UnifiedCompactV45.from_dict(payload["parameters"])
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

    def test_zero_bias_c1_rate_continuity_and_cycle_closure(self):
        # 1. Exact analytical C^1 rate continuity across V = 0 (+eps vs -eps)
        g_states = np.array([3.0e-11, 5.0e-9, 1.5e-7, 2.0e-6, 5.5e-5])
        r_plus, _ = self.model.dlnG_ds(+1.0e-6, g_states, 1.0, self.fc_11, self.rc_11)
        r_minus, _ = self.model.dlnG_ds(-1.0e-6, g_states, 1.0, self.fc_11, self.rc_11)
        np.testing.assert_allclose(r_plus, r_minus, rtol=1e-6, atol=1e-8)

        # 2. Single-call continuous bipolar -1.70 V loop vs sequential simulate_set + simulate_reset + loop closure!
        v_set = np.r_[np.linspace(0.0, 5.0, 251), np.linspace(4.98, 0.0, 250)]
        v_rst = np.r_[np.linspace(0.0, -1.7, 171), np.linspace(-1.69, 0.0, 170)]
        v_concat = np.r_[v_set, v_rst[1:]]
        g0 = np.array([3.5e-8])
        fc_match = self.nmos.monotone_table(1.1, scale=1.0, offset_v=NMOS_GATE_OFFSET_V, vmax=5.5)

        cur_all, _, _, g_all, _ = self.model.integrate_waveform(
            v_concat, g0, fc_match, self.rc_11, v_reset_prev=1.7, step=0.0125
        )
        cur_s, _, _, g_end0, _, g_s = self.model.simulate_set(v_set, g0, self.nmos, 1.1, 1.7, step=0.0125)
        # Note: in full loop starting at v_reset_prev=1.7, RESET runs at lam(1.7); check standalone -1.5 V equivalence too
        v_rst15 = np.r_[np.linspace(0.0, -1.5, 151), np.linspace(-1.49, 0.0, 150)]
        v_concat15 = np.r_[v_set, v_rst15[1:]]
        cur_all15, _, _, g_all15, _ = self.model.integrate_waveform(
            v_concat15, g0, fc_match, self.rc_11, v_reset_prev=1.5, step=0.0125
        )
        _, _, _, g_end15, _, g_s15 = self.model.simulate_set(v_set, g0, self.nmos, 1.1, 1.5, step=0.0125)
        cur_r15, _, g_r15 = self.model.simulate_reset(
            v_rst15, g_end15, self.rc_11, fwd_1t_curve=fc_match, step=0.0125, g_hrs_floor=0.90 * g0
        )
        np.testing.assert_allclose(g_all15[:, : len(v_set)], g_s15, rtol=1e-10, atol=1e-18)
        np.testing.assert_allclose(g_all15[:, len(v_set) - 1 :], g_r15, rtol=1e-10, atol=1e-18)
        np.testing.assert_allclose(cur_all15[:, len(v_set) - 1 :], cur_r15, rtol=1e-10, atol=1e-18)

        # Verify -1.70 V cycle closes back onto pre-SET defect background instead of crashing to 10^-11 S!
        self.assertGreaterEqual(float(g_all[0, -1]), float(0.88 * g0[0]))
        self.assertLessEqual(float(g_all[0, -1]), float(2.50 * g0[0]))

        # 3. Finite-difference C^2 smoothness across V = 0
        iz = len(v_set) - 1
        v_fine_zero = np.array([0.004, 0.002, 0.0, -0.002, -0.004])
        _, _, _, g_fz, _ = self.model.integrate_waveform(
            v_fine_zero, np.array([g_all15[0, iz - 1]]), fc_match, self.rc_11, v_reset_prev=1.5, step=0.001, g_hrs_floor=0.90 * g0
        )
        fd_l_fine = (np.log(g_fz[0, 2]) - np.log(g_fz[0, 1])) / 0.002
        fd_r_fine = (np.log(g_fz[0, 3]) - np.log(g_fz[0, 2])) / 0.002
        self.assertLess(abs(fd_l_fine - fd_r_fine), 0.03)

    def test_subquantum_vs_consolidated_bridge_and_inversion(self):
        wave = np.r_[np.linspace(0.0, 5.0, 101), np.linspace(4.95, 0.0, 100)]
        idx_025 = 100 + int(np.argmin(np.abs(wave[100:] - 0.25)))
        c_09, _, _, g0_09, _, _ = self.model.simulate_set(wave, np.array([6.0e-10]), self.nmos, 0.9, 1.5, step=0.0125)
        c_14, _, _, g0_14, _, _ = self.model.simulate_set(wave, np.array([1.7e-9]), self.nmos, 1.4, 1.5, step=0.0125)
        self.assertLess(float(c_09[0, idx_025]), 0.30e-6)
        self.assertGreater(float(c_14[0, idx_025]), 1.00e-6)
        self.assertGreater(float(g0_14[0] / g0_09[0]), 6.0)

        for v_rd in (0.01, 0.25):
            g_true = np.array([5.0e-11, 2.0e-8, 3.0e-6, 4.0e-5])
            i_obs, _, _, _ = self.model.solve_circuit(
                v_rd, g_true, 1.0, self.model._prep_1t(self.fc_11), self.model._prep_1t(self.rc_11)
            )
            g_rec = self.model.invert_read_to_g0(v_rd, i_obs, self.fc_11, lam=1.0)
            np.testing.assert_allclose(np.log10(g_rec), np.log10(g_true), atol=5e-3)


if __name__ == "__main__":
    unittest.main()
