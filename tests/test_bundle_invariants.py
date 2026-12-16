"""Regression tests for physical state and elapsed-time invariants. No external workbooks."""
import unittest

import numpy as np

from analysis.parallel_bundle_v60 import ParallelBundleConfig, ParallelBundleStochasticV60
from analysis.unified_compact_v60 import UnifiedCompactV60


class BundleInvariants(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Rounded synthetic fixture in SI units. These tests do not evaluate fit quality.
        cls.core = UnifiedCompactV60.from_dict(dict(
            R_contact_ohm=60., beta0_per_V=7.6, beta_fil_per_V=1.25, G_cap_S=5.4e-9,
            p_vrst_exp=2.38, v_crit_set_V=1.64, s_set_per_V=15., v_crit_rst_V=.56,
            s_rst_per_V=4.5, R_th0_K_per_W=1.09e6, G_consolidate_S=6.8e-7,
            k_ret_relax_per_s=4.,
        ))

    def model(self, **config):
        return ParallelBundleStochasticV60(self.core, ParallelBundleConfig(**config))

    @staticmethod
    def step(model, v, g, e):
        # Keep the stochastic innovations of the first row identical in a mixed batch.
        return model._step_bundle(
            v, g, e, np.ones(len(g)), np.full((len(g), 1), 4e-10 / g.shape[1]),
            None, None, 1e-3, 1., .02, np.random.default_rng(0),
        )

    def test_low_current_row_is_independent_of_metallic_neighbor(self):
        for coal in (False, True):
            for sigma in (0., .96):
                model = self.model(enable_coalescence=coal, delta_u_jump_lnG=0., sigma_site=sigma)
                totals = np.array([40e-6, 1e-3])
                bundles = (np.full((2, 8), 1/8) * totals[:, None], model.canonical_bundle_from_total_g(totals))
                for g in bundles:
                    for v in (-.4, .4):
                        e = np.tile(np.linspace(-1., 1., 8), (2, 1))
                        original = e.copy()
                        alone = self.step(model, v, g[:1], e[:1])
                        mixed = self.step(model, v, g, e)
                        np.testing.assert_array_equal(e, original)
                        for a, b in zip(alone, mixed):
                            np.testing.assert_allclose(a, b[:1], rtol=1e-13, atol=0.)

    def test_total_floor_conserved_at_low_and_high_reverse_fields(self):
        for sites in (1, 3, 8):
            for coal in (False, True):
                model = self.model(n_sites=sites, enable_coalescence=coal)
                g = model.canonical_bundle_from_total_g([4e-5, 1e-3, 1e-8])
                g[2] = 1e-8 / sites  # tied tips
                base = np.array([4e-10, 1e-10, 2e-10])
                for v in (-.4, -2.4):
                    rd = model._subchannel_rates(
                        v, g, np.zeros_like(g), np.ones(3), base[:, None] / sites,
                        None, None, 1e-3, 1.,
                    )
                    target = self.core.effective_reset_floor(rd["vh_s"], base)
                    if v == -2.4:
                        self.assertTrue(np.all(target > base))
                    floor = rd["g_eff_site"]
                    self.assertEqual(floor.shape, g.shape)
                    np.testing.assert_allclose(floor.sum(axis=1), target, rtol=1e-14, atol=0.)
                    np.testing.assert_allclose(floor[2], target[2] / sites, rtol=1e-14, atol=0.)

    def test_permutation_equivariance_with_shared_tip_and_ties(self):
        model = self.model(sigma_site=0., delta_u_jump_lnG=0.)
        g = model.canonical_bundle_from_total_g([1e-3, 4e-5, 1e-8])
        g[1, :2] = g[1, 0]
        rng = np.random.default_rng(731)
        e = rng.normal(size=g.shape)
        rtn = rng.choice([-1., 0., 1.], size=g.shape)
        p = np.array([4, 7, 1, 5, 6, 2, 0, 3])
        base = model._observed_conductance(g, rtn)
        permuted = model._observed_conductance(g[:, p], rtn[:, p])
        np.testing.assert_allclose(base, permuted, rtol=1e-13, atol=0.)
        for v in (-.4, -2.4):
            g1, e1, lam1 = self.step(model, v, g, e)
            g2, e2, lam2 = self.step(model, v, g[:, p], e[:, p])
            np.testing.assert_allclose(g1[:, p], g2, rtol=1e-13, atol=0.)
            np.testing.assert_array_equal(e1[:, p], e2)
            np.testing.assert_allclose(lam1, lam2, rtol=1e-13)

    def test_rtn_semigroup_and_refresh_vs_state_change(self):
        model = self.model(n_sites=1, sigma_site=0., delta_u_jump_lnG=0.)
        p = model.rtn_resample_probability
        self.assertAlmostEqual(p(.02), model.config.rtn_flip_prob_20ms)
        self.assertAlmostEqual(1 - p(.04), (1 - p(.001)) ** 40)
        self.assertEqual(self.model(rtn_flip_prob_20ms=1.).rtn_resample_probability(0.), 0.)
        n = 8192
        for dt in (.001, .01, .02, .04):
            sim = model.simulate_waveform_bundle(
                [0., 0.], np.full(n, 1e-10), dt_step_s=dt, rtn_state_init=0., seed=97,
            )
            # Resampling uniformly from three levels leaves the trap unchanged one third of the time.
            rate = 2 * p(dt) / 3
            self.assertLess(abs(np.mean(sim["rtn_state_end"] != 0.) - rate), 5 * np.sqrt(rate * (1 - rate) / n))

    def test_query_and_waveform_share_conditioned_one_step_distribution(self):
        model = self.model()
        g = model.canonical_bundle_from_total_g(4e-6)
        e = np.linspace(-.7, .7, 8)
        n = 256
        for dt in (0., 1e-7, .001, .02, .04):
            q = model.query_transition_kernel(
                -.7, 4e-6, g_bundle=g, e_mat=e, rtn_state=1., dt_s=dt, seed=46,
                z_d2d=.6, n_quad_samples=n, g_hrs_floor=2e-10,
            )
            sim = model.simulate_waveform_bundle(
                [-.7, -.7], 4e-6, g_bundle_init=np.repeat(g, n, axis=0), lam0_init=1.,
                e_mat_init=e, rtn_state_init=1., dt_step_s=dt, z_d2d=.6, seed=46, g_hrs_floor=2e-10,
            )
            dg = np.log(sim["g_observed"][:, 1] / sim["g_observed"][:, 0])
            self.assertAlmostEqual(q["P_rtn_resample"][0], 1 - (1 - .3468) ** (dt / .02))
            self.assertAlmostEqual(q["expected_dlnG"][0], dg.mean())
            self.assertAlmostEqual(q["std_dlnG"][0], dg.std())
            self.assertAlmostEqual(q["P_major_any_jump"][0], np.mean(np.abs(dg) >= .3))

    def test_short_step_has_no_artificial_duration(self):
        model = self.model(sigma_site=0., delta_u_jump_lnG=0., sigma_rtn_lnG=0.)
        g = model.canonical_bundle_from_total_g(4e-6)
        sim = model.simulate_waveform_bundle(
            [-1., -1., -1.], 4e-6, t_waveform=[0., 0., 1e-7], lam0_init=1., g_hrs_floor=4e-10,
        )
        np.testing.assert_array_equal(sim["g_bundle"][:, 1], g)
        expected, _, _ = model._step_bundle(
            -1., g, np.zeros_like(g), np.ones(1), np.array([[4e-10 / 8]]),
            None, None, 1e-3, 1., 1e-7, np.random.default_rng(0),
        )
        np.testing.assert_allclose(sim["g_bundle"][:, -1], expected, atol=0., rtol=1e-13)
        self.assertLess(expected.sum(), g.sum())

    def test_invalid_time_grids_and_site_counts(self):
        model = self.model()
        for t in ([0.], [0., -1.], [0., np.nan], [0., np.inf]):
            with self.assertRaises(ValueError):
                model.simulate_waveform_bundle([0., 0.], 1e-8, t_waveform=t)
        for dt in (-.01, np.inf, np.nan):
            with self.assertRaises(ValueError):
                model.query_transition_kernel(-.5, 1e-6, dt_s=dt)
        with self.assertRaises(ValueError):
            model.simulate_waveform_bundle([0.], 1e-8, g_bundle_init=np.ones(7))
        with self.assertRaises(ValueError):
            self.model(n_sites=0)

    def test_resumed_waveform_matches_uninterrupted_stochastic_trajectory(self):
        model = self.model()
        v = np.array([0., 1.2, 1.9, 0., 0., -.7, -1.5, 0.])
        t = np.array([0., .01, .05, .07, .07, .10, .13, .15])
        kwargs = dict(g0_init=[4e-9, 1e-9], g_hrs_floor=[4e-10, 8e-11], z_d2d=[.8, -.3])
        full = model.simulate_waveform_bundle(v, t_waveform=t, rng=np.random.default_rng(88), **kwargs)
        rng = np.random.default_rng(88)
        prefix = model.simulate_waveform_bundle(v[:4], t_waveform=t[:4], rng=rng, **kwargs)
        suffix = model.simulate_waveform_bundle(
            v[3:], t_waveform=t[3:], rng=rng, g0_init=prefix["g_structural"][:, -1],
            g_bundle_init=prefix["g_bundle"][:, -1], e_mat_init=prefix["e_mat_end"],
            lam0_init=prefix["lambda"][:, -1], rtn_state_init=prefix["rtn_state_end"],
            g_hrs_floor=prefix["g_hrs_floor"], z_d2d=prefix["z_d2d"],
        )
        for key in ("g_bundle", "g_structural", "g_observed", "lambda", "current"):
            np.testing.assert_array_equal(full[key][:, 3:], suffix[key])
        for key in ("e_mat_end", "rtn_state_end"):
            np.testing.assert_array_equal(full[key], suffix[key])

    def test_forecast_branches_preserve_initial_traps(self):
        model = self.model()
        g = model.canonical_bundle_from_total_g(4e-6)
        e = np.linspace(-.6, .8, 8)
        rtn = np.array([[-1., 0., 1., 1., 0., 1., -1., 0.]])
        branch = model.forecast_from_mid_state(
            np.array([-.5, -.8]), 4e-6, g_bundle_current=g, e_mat_current=e,
            rtn_state_current=rtn, n_futures=32, seed=774,
        )
        np.testing.assert_allclose(branch["g_samples"][:, 0], model._observed_conductance(g, rtn)[0])
        self.assertGreater(branch["g_samples"][:, 1].std(), 0.)

    def test_endurance_carries_all_four_states_between_cycles(self):
        model = self.model()
        advance = model.simulate_waveform_bundle
        history = []

        def record_cycle(*args, **kw):
            if history:
                previous = history[-1]
                np.testing.assert_array_equal(kw["rtn_state_init"], previous["rtn_state_end"])
                np.testing.assert_array_equal(kw["g_bundle_init"], previous["g_bundle"][:, -1])
                np.testing.assert_array_equal(kw["e_mat_init"], previous["e_mat_end"])
                np.testing.assert_array_equal(kw["lam0_init"], previous["lambda"][:, -1])
            sim = advance(*args, **kw)
            if history:
                np.testing.assert_array_equal(sim["g_observed"][:, 0], history[-1]["g_observed"][:, -1])
            history.append(sim)
            return sim

        model.simulate_waveform_bundle = record_cycle
        v = np.array([0., .25, .5, 1.5, .5, .25, 0.])
        model.simulate_autonomous_endurance(v, v, n_cycles=3, n_chains=4, seed=5354)
        self.assertEqual(len(history), 3)

    def test_substep_distribution_at_fixed_bias(self):
        # A local weak-convergence check only. It does not establish sweep-wide convergence.
        model = self.model()
        loss_rates = []
        mean_deltas = []
        for n_sub in (1, 2, 4):
            sim = model.simulate_waveform_bundle([-.7, -.7], np.full(2048, 4e-6), n_sub=n_sub, seed=42345)
            delta = np.log(sim["g_structural"][:, 1] / sim["g_structural"][:, 0])
            loss_rates.append(np.mean(delta < -.075))
            mean_deltas.append(delta.mean())
        self.assertGreater(min(loss_rates), .04)
        self.assertLess(np.ptp(loss_rates), .05)
        self.assertLess(np.ptp(mean_deltas), .025)

    def test_stress_requires_local_onset_and_does_not_change_cold_paths(self):
        v = [0., -.8, -1.7, -.3, 0.]
        init = np.array([5.e-10, 5.e-7, 1.e-3])
        hot = self.model().simulate_waveform_bundle(v, init, seed=45)
        cold = self.model(stress_recovery=False).simulate_waveform_bundle(v, init, seed=45)
        np.testing.assert_array_equal(hot['stress_end'], 0.)
        np.testing.assert_array_equal(hot['current'], cold['current'])

    def test_excited_fraction_advances_only_on_its_own_local_field(self):
        model = self.model()
        v = [-2.5, -2.5]
        initial = np.array([0., 0.])
        s = model.simulate_waveform_bundle(v, [4.e-10, .04], stress_init=initial, seed=50)
        self.assertGreater(s['stress_end'][0], 0.)
        self.assertEqual(s['stress_end'][1], 0.)
        np.testing.assert_array_equal(initial, 0.)
        with self.assertRaises(ValueError):
            model.simulate_waveform_bundle(v, 1.e-9, stress_init=1.2)

    def test_continuation_during_recovery(self):
        v = np.array([0., -2.3, -2.5, -2.5, -2.0, -1.3, -.1, 0.])
        model = self.model()
        g = np.full(16, 4.e-10)
        full = model.simulate_waveform_bundle(v, g, seed=67)
        rng = np.random.default_rng(67)
        head = model.simulate_waveform_bundle(v[:5], g, rng=rng)
        self.assertTrue(np.all(head['stress_end'] > 0.))
        tail = model.simulate_waveform_bundle(
            v[4:], head['g_structural'][:, -1], g_bundle_init=head['g_bundle'][:, -1],
            lam0_init=head['lambda'][:, -1], e_mat_init=head['e_mat_end'],
            g_hrs_floor=head['g_hrs_floor'], rtn_state_init=head['rtn_state_end'],
            stress_init=head['stress_end'], rng=rng)
        np.testing.assert_array_equal(tail['stress_end'], full['stress_end'])
        self.assertTrue(np.all(tail['stress_end'] < head['stress_end']))
        np.testing.assert_array_equal(tail['current'], full['current'][:, 4:])

    def test_observation_ablation_preserves_physical_trajectory(self):
        x = np.array([0., -1., -2.3, -1., 0.])
        g = np.geomspace(1.e-9, 1.e-4, 32)
        enabled = self.model().simulate_waveform_bundle(x, g, seed=80)
        for flag in ['observe_rtn','neck_rtn']:
            ablated = self.model(**{flag:False}).simulate_waveform_bundle(x, g, seed=80)
            np.testing.assert_array_equal(ablated['g_bundle'],enabled['g_bundle'])
            np.testing.assert_array_equal(ablated['stress_end'],enabled['stress_end'])
            self.assertTrue(np.any(ablated['g_observed'] != enabled['g_observed']))

    def test_external_compliance_changes_forward_load_line_only(self):
        table = (np.array([0., 1., 2.]), np.array([0., .001, .002]))
        def read(v, limit):
            return self.model().simulate_waveform_bundle(
                [v], 1.e-4, fwd_1t=table, rev_1t=table, compliance_a=limit, seed=43)
        pos = read(1., 1.e-6)
        self.assertLessEqual(pos['current'][0, 0], 1.e-6)
        self.assertLess(pos['vh'][0, 0], read(1., None)['vh'][0, 0])
        np.testing.assert_equal(read(-1.,1.e-6)['current'], read(-1.,None)['current'])
        with self.assertRaises(ValueError):
            read(1.,0.)


if __name__ == "__main__":
    unittest.main()
