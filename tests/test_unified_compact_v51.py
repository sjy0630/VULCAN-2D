from __future__ import annotations

import json
from pathlib import Path
import unittest

import numpy as np

from analysis.et_two_channel_model import StandaloneNMOS
from analysis.unified_compact_v50 import (
    DT_B1500A_STEP_S,
    NMOS_GATE_OFFSET_V,
    UnifiedCompactV50,
)
from analysis.unified_compact_v51 import UnifiedCompactV51
from vulcan2d.transistor import load_reverse_lookup

REPO_ROOT = Path(__file__).resolve().parents[1]
V50_RESULTS_JSON = (
    REPO_ROOT
    / "docs"
    / "model-exploration"
    / "iterations"
    / "2026-12-07-01-B1500A实测驻留时间域统一动力学模型"
    / "iteration_2026_12_07_01_results.json"
)


class TestUnifiedCompactV51(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        payload = json.loads(V50_RESULTS_JSON.read_text(encoding="utf-8"))
        assert payload["parameter_count"] == 12
        cls.v50 = UnifiedCompactV50.from_dict(payload["parameters"])
        cls.model = UnifiedCompactV51.from_dict(payload["parameters"])
        cls.nmos = StandaloneNMOS.fit_fig2b(REPO_ROOT / "vulcan2d/data/fig2b_transistor_lookup.json")
        cls.rev_lookup = load_reverse_lookup()
        vd = np.linspace(0.0, 2.0, 201)
        cls.fc_11 = cls.nmos.monotone_table(1.1, scale=1.0, offset_v=NMOS_GATE_OFFSET_V, vmax=6.0)
        cls.rc_11 = (vd, np.array([cls.rev_lookup.current(float(v), 1.1) for v in vd]))
        cls.fc_14 = cls.nmos.monotone_table(1.4, scale=1.0, offset_v=NMOS_GATE_OFFSET_V, vmax=6.0)
        cls.rc_14 = (vd, np.array([cls.rev_lookup.current(float(v), 1.4) for v in vd]))

    def test_strict_monotonicity_and_zero_bias_time_rate_continuity(self):
        g_grid = np.logspace(-15, -2, 200)
        for v_s in (-2.5, -1.9, -1.5, -0.8, -0.05, 0.05, 0.25, 0.50, 2.7):
            lam_v = float(self.model.prior_lambda(2.5)) if abs(v_s) > 2.0 else 1.0
            cur_mag = np.abs(self.model.current_signed(np.full_like(g_grid, v_s), g_grid, lam_v))
            self.assertTrue(np.all(np.diff(cur_mag) > 0.0), f"Non-monotonic |I|(G) at V={v_s}")

        for g_val, fc, rc in [(1.45e-2, None, None), (1.6e-6, self.fc_11, self.rc_11), (4.6e-5, self.fc_14, self.rc_14)]:
            r_pos, _ = self.model.dlnG_dt(+1.0e-5, np.array([g_val]), 1.0, fc, rc)
            r_neg, _ = self.model.dlnG_dt(-1.0e-5, np.array([g_val]), 1.0, fc, rc)
            self.assertLess(abs(float(r_pos[0] - r_neg[0])), 1.0e-7)

    def test_bare_1m_outward_peel_onset_tail_floor_and_step_halving(self):
        v_rst_bare = np.r_[np.linspace(0.0, -2.5, 101), np.linspace(-2.5, 0.0, 101)]
        g_entry = np.array([1.50e-2])
        g_floor = np.array([8.0e-11])  # Low pre-SET anchor testing high-reverse-field stress floor

        cur_50, _, _ = self.v50.simulate_reset(v_rst_bare, g_entry, None, step=0.003, g_hrs_floor=g_floor)
        cur_c, _, _ = self.model.simulate_reset(v_rst_bare, g_entry, None, step=0.003, g_hrs_floor=g_floor)
        cur_f, _, _ = self.model.simulate_reset(v_rst_bare, g_entry, None, step=0.0015, g_hrs_floor=g_floor)

        # Fixes v5.0's +0.30 V delayed peeling (at -0.80 V and -1.00 V, v5.0 was ~5.0 mA and ~1.3 mA vs ~1.1 mA & ~215 uA measured)
        i_06 = abs(float(cur_c[0, 24]))   # -0.60 V
        i_08 = abs(float(cur_c[0, 32]))   # -0.80 V
        i_10 = abs(float(cur_c[0, 40]))   # -1.00 V
        i_24 = abs(float(cur_c[0, 96]))   # -2.40 V
        self.assertGreater(i_06, 2.5e-3)
        self.assertLess(i_08, 2.2e-3)
        self.assertGreater(i_10, 5.0e-5)
        self.assertLess(i_10, 4.0e-4)
        self.assertLess(i_10, abs(float(cur_50[0, 40])) * 0.35)
        # High-reverse-field stress floor prevents sub-20 nA over-erasure at -2.40 V
        self.assertGreater(i_24, 3.5e-8)

        nz = np.abs(v_rst_bare) > 0.03
        sh_bare = float(np.max(np.abs(np.log10(np.abs(cur_c[0, nz]) / np.abs(cur_f[0, nz])))))
        self.assertLess(sh_bare, 0.005)

    def test_cross_gate_1t1m_invariance(self):
        for fc, rc, g_ent, vmax_r in [
            (self.fc_11, self.rc_11, 1.43e-6, 1.7),
            (self.fc_14, self.rc_14, 46.6e-6, 1.5),
        ]:
            v_rst = np.r_[np.linspace(0.0, -vmax_r, 151), np.linspace(-vmax_r + 0.01, 0.0, 150)]
            c50, _, _ = self.v50.simulate_reset(v_rst, np.array([g_ent]), rc, fwd_1t_curve=fc, step=0.003, g_hrs_floor=np.array([1.5e-9]))
            c51, _, _ = self.model.simulate_reset(v_rst, np.array([g_ent]), rc, fwd_1t_curve=fc, step=0.003, g_hrs_floor=np.array([1.5e-9]))
            nz = np.abs(v_rst) > 0.02
            max_diff = float(np.max(np.abs(np.log10(np.abs(c51[0, nz]) / np.abs(c50[0, nz])))))
            self.assertLess(max_diff, 0.0005)

    def test_concatenation_equivalence_on_bare_1m_and_1t1m(self):
        v_set = np.r_[np.linspace(0.0, 5.0, 101), np.linspace(4.95, 0.0, 100)]
        v_rst = np.r_[np.linspace(0.0, -2.5, 101), np.linspace(-2.475, 0.0, 100)]
        v_concat = np.r_[v_set, v_rst[1:]]
        g0 = np.array([1.2e-10])

        cur_all, _, _, g_all, _ = self.model.integrate_waveform(v_concat, g0, v_reset_prev=2.5, step=0.0125)
        _, _, _, g_end0, _, g_s = self.model.simulate_set(v_set, g0, None, None, 2.5, step=0.0125)
        cur_r, _, g_r = self.model.simulate_reset(
            v_rst, g_end0, None, step=0.0125, g_hrs_floor=0.90 * g0, lam0_entry=self.model.last_set_end_lambda
        )
        np.testing.assert_allclose(g_all[:, : len(v_set)], g_s, rtol=1e-10, atol=1e-18)
        np.testing.assert_allclose(g_all[:, len(v_set) - 1 :], g_r, rtol=1e-10, atol=1e-18)
        np.testing.assert_allclose(cur_all[:, len(v_set) - 1 :], cur_r, rtol=1e-10, atol=1e-18)


if __name__ == "__main__":
    unittest.main()
