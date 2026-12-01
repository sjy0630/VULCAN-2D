from __future__ import annotations

import json
from pathlib import Path
import unittest

import numpy as np

from analysis.et_two_channel_model import StandaloneNMOS
from analysis.unified_compact_v49 import (
    HierarchicalVariabilityConfig,
    HierarchicalVariabilityV49,
    NMOS_GATE_OFFSET_V,
    UnifiedCompactV49,
)
from vulcan2d.transistor import load_reverse_lookup

REPO_ROOT = Path(__file__).resolve().parents[1]
RESULTS_JSON = (
    REPO_ROOT
    / "docs"
    / "model-exploration"
    / "iterations"
    / "2026-12-01-02-扩散限速平滑剥落与双层泊松随机包络"
    / "iteration_2026_12_01_02_results.json"
)


class TestUnifiedCompactV49(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        payload = json.loads(RESULTS_JSON.read_text(encoding="utf-8"))
        assert payload["parameter_count"] == 12
        cls.model = UnifiedCompactV49.from_dict(payload["parameters"])
        cls.var_cfg = HierarchicalVariabilityConfig(**payload["variability_config_task_separated"])
        cls.var_wrap = HierarchicalVariabilityV49(cls.model, cls.var_cfg)
        cls.nmos = StandaloneNMOS.fit_fig2b(REPO_ROOT / "vulcan2d/data/fig2b_transistor_lookup.json")
        cls.rev_lookup = load_reverse_lookup()
        vd = np.linspace(0.0, 2.0, 201)
        cls.fc_11 = cls.nmos.monotone_table(1.1, scale=1.0, offset_v=NMOS_GATE_OFFSET_V, vmax=6.0)
        cls.rc_11 = (vd, np.array([cls.rev_lookup.current(float(v), 1.1) for v in vd]))
        cls.fc_14 = cls.nmos.monotone_table(1.4, scale=1.0, offset_v=NMOS_GATE_OFFSET_V, vmax=6.0)
        cls.rc_14 = (vd, np.array([cls.rev_lookup.current(float(v), 1.4) for v in vd]))

    def test_strict_monotonicity_and_zero_bias_c1_c2_continuity(self):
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

        r_pos, _ = self.model.dlnG_ds(+1.0e-5, np.array([1.6e-6]), 1.0, self.fc_11, self.rc_11)
        r_neg, _ = self.model.dlnG_ds(-1.0e-5, np.array([1.6e-6]), 1.0, self.fc_11, self.rc_11)
        self.assertLess(abs(float(r_pos[0] - r_neg[0])), 1.0e-7)

    def test_fix1_smooth_bare_1m_taper_and_fix2_sub_mdec_step_halving(self):
        # Fix #1: Bare 1M peels smoothly across 0.8-1.5 V instead of collapsing vertically at 0.87 V
        v_rst_bare = np.r_[np.linspace(0.0, -2.5, 251), np.linspace(-2.49, 0.0, 250)]
        cur_b_c, _, _ = self.model.simulate_reset(
            v_rst_bare, np.array([1.45e-2]), None, step=0.012, g_hrs_floor=np.array([2.0e-9])
        )
        cur_b_f, _, _ = self.model.simulate_reset(
            v_rst_bare, np.array([1.45e-2]), None, step=0.006, g_hrs_floor=np.array([2.0e-9])
        )
        self.assertGreater(abs(float(cur_b_c[0, 60])), 1.5e-3)      # |I(-0.60 V)| > 1.5 mA
        self.assertGreater(abs(float(cur_b_c[0, 100])), 8.0e-5)     # |I(-1.00 V)| > 80 uA (gradual taper, no 5 uA cliff!)
        self.assertLess(abs(float(cur_b_c[0, 100])), 1.2e-3)        # |I(-1.00 V)| < 1.2 mA (peeling underway)
        self.assertLess(abs(float(cur_b_c[0, 160])), 3.0e-5)        # |I(-1.60 V)| < 30 uA (erased by -1.6 V)

        # Fix #2: Step-halving error < 0.005 dec on both Bare 1M (14.5 mS) and 1.4 V metallic bridge (45 uS)
        nz_b = np.abs(v_rst_bare) > 0.02
        sh_bare = float(np.max(np.abs(np.log10(np.abs(cur_b_c[0, nz_b]) / np.abs(cur_b_f[0, nz_b])))))
        self.assertLess(sh_bare, 0.005)

        v_rst_14 = np.r_[np.linspace(0.0, -1.5, 151), np.linspace(-1.49, 0.0, 150)]
        cur_14_c, _, _ = self.model.simulate_reset(
            v_rst_14, np.array([4.5e-5]), self.rc_14, fwd_1t_curve=self.fc_14, step=0.012, g_hrs_floor=np.array([1.5e-9])
        )
        cur_14_f, _, _ = self.model.simulate_reset(
            v_rst_14, np.array([4.5e-5]), self.rc_14, fwd_1t_curve=self.fc_14, step=0.006, g_hrs_floor=np.array([1.5e-9])
        )
        nz_14 = np.abs(v_rst_14) > 0.02
        sh_14 = float(np.max(np.abs(np.log10(np.abs(cur_14_c[0, nz_14]) / np.abs(cur_14_f[0, nz_14])))))
        self.assertLess(sh_14, 0.005)

    def test_fix3_hierarchical_poisson_c2c_and_two_state_equivalence(self):
        # Poisson C2C scaling attenuates sintered multi-channel bridges vs fragile sub-consolidated bridges
        p_fragile = self.var_wrap.poisson_c2c_factor(8.0e-8)
        p_cons = self.var_wrap.poisson_c2c_factor(1.8e-6)
        p_sinter = self.var_wrap.poisson_c2c_factor(4.5e-5)
        self.assertGreater(p_fragile, p_cons)
        self.assertGreater(p_cons, p_sinter)
        self.assertLess(p_sinter, 0.55 * p_fragile)

        # Single-call vs sequential SET + RESET exact equivalence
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

        # Exact seed reproducibility + hierarchical separation (D2D+C2C wider than pure single-cell C2C)
        rev_fn = lambda g: (
            np.linspace(0.0, 2.0, 201),
            np.array([self.rev_lookup.current(float(v), float(g)) for v in np.linspace(0.0, 2.0, 201)]),
        )
        pool = np.array([1.2e-8, 2.0e-8, 3.5e-8])
        mc_c2c_a = self.var_wrap.simulate_ensemble_loop(
            v_set, v_rst, pool, self.nmos, 1.1, rev_1t_fn=rev_fn, n_mc=32, include_d2d=False, seed=42
        )
        mc_c2c_b = self.var_wrap.simulate_ensemble_loop(
            v_set, v_rst, pool, self.nmos, 1.1, rev_1t_fn=rev_fn, n_mc=32, include_d2d=False, seed=42
        )
        mc_hier = self.var_wrap.simulate_ensemble_loop(
            v_set, v_rst, pool, self.nmos, 1.1, rev_1t_fn=rev_fn, n_mc=32, include_d2d=True, seed=42
        )
        np.testing.assert_allclose(mc_c2c_a["rst_p15"], mc_c2c_b["rst_p15"], rtol=1e-12)
        np.testing.assert_allclose(mc_c2c_a["rst_p85"], mc_c2c_b["rst_p85"], rtol=1e-12)
        bw_c2c = float(np.median(np.log10(mc_c2c_a["rst_p85"][30:150] / mc_c2c_a["rst_p15"][30:150])))
        bw_hier = float(np.median(np.log10(mc_hier["rst_p85"][30:150] / mc_hier["rst_p15"][30:150])))
        self.assertGreater(bw_c2c, 0.50)
        self.assertGreaterEqual(bw_hier, bw_c2c * 0.95)


if __name__ == "__main__":
    unittest.main()
