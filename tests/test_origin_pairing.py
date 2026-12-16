"""Small Origin fixtures. No external workbooks required."""
from types import SimpleNamespace
import unittest

import numpy as np

from analysis.origin_pairing import (
    interval_metrics, origin_cycle_number, pair_origin_cycles, rmse, scoring_mask,
)


def fixture(sets, resets, name="图12_111"):
    index = {"names": [name], "curves": [["heading"]]}
    cohort = {"SET": [], "RESET": []}
    for k, ids, polarity in (("SET", sets, "正"), ("RESET", resets, "负")):
        for cycle in ids:
            label = str(len(index["curves"]))
            curve = k + "_B" + (f"@{cycle}" if cycle != 1 else "")
            row = [None] * 14
            row[4:8], row[13] = [int(label), 1.1, polarity, curve], name
            index["curves"].append(row)
            cohort[k].append(SimpleNamespace(label=label))
    return index, cohort


def scan(v, mask):
    return SimpleNamespace(voltage=np.asarray(v), masks={"use_unclamped": np.asarray(mask, dtype=bool)})


class OriginPairingTests(unittest.TestCase):
    def test_origin_111_hole_does_not_shift_the_other_cycles(self):
        index, cohort = fixture(range(1, 166), [k for k in range(1, 163) if k != 10])
        pairs = pair_origin_cycles(index, 1, 1.1, cohort)
        self.assertEqual(len(pairs.ids), 161)
        self.assertEqual(pairs.missing_reset, (10, 163, 164, 165))
        self.assertEqual(pairs.positional_mismatches, 152)
        self.assertEqual(pairs.report()["continuous_ranges_inclusive"], [[1, 9], [11, 162]])
        self.assertEqual(pairs.report()["cycle_SET_label_RESET_label"][9], [11, "11", "175"])

    def test_permutations_and_shared_gaps(self):
        index, cohort = fixture([6, 1, 4, 2], [2, 1, 6, 5])
        pairs = pair_origin_cycles(index, 1, 1.1, cohort)
        self.assertEqual(pairs.ids, (1, 2, 6))
        self.assertEqual(pairs.segments, ((1, 2), (6,)))
        self.assertEqual([x.label for x in pairs.sets], ["2", "4", "1"])
        self.assertEqual([x.label for x in pairs.resets], ["6", "5", "7"])
        self.assertEqual(pairs.missing_set, (5,))
        self.assertEqual(pairs.missing_reset, (4,))

    def test_same_numeric_device_label_different_source(self):
        idx, cohort = fixture([1], [1], "图17_322")
        other, _ = fixture([3], [3], "图24_阵列_322")
        idx["names"].extend(other["names"])
        idx["curves"].extend(other["curves"][1:])
        self.assertEqual(pair_origin_cycles(idx, 1, 1.1, cohort).ids, (1,))
        self.assertEqual(pair_origin_cycles(idx, 2, 1.1, cohort).ids, (3,))
        with self.assertRaises(ValueError):
            pair_origin_cycles(idx, 1, 1.3, cohort)

    def test_graph_reuse_and_ambiguous_metadata(self):
        idx, cohort = fixture([1], [1])
        copy = idx["curves"][1].copy()
        copy[10] = "another color"
        idx["curves"].append(copy)
        self.assertEqual(pair_origin_cycles(idx, 1, 1.1, cohort).ids, (1,))
        copy[7] = "SET_B@2"
        with self.assertRaisesRegex(ValueError, "Conflicting"):
            pair_origin_cycles(idx, 1, 1.1, cohort)

    def test_duplicate_missing_or_unpaired_sources_fail_closed(self):
        for idx, rows in (fixture([1], [1, 1]), fixture([1], [2]), fixture([1], [1], "Fig. 2c")):
            with self.assertRaises(ValueError):
                pair_origin_cycles(idx, 1, 1.1, rows)
        idx, rows = fixture([1], [1])
        rows["SET"][0].label = "2"
        with self.assertRaises(ValueError):
            pair_origin_cycles(idx, 1, 1.1, rows)

    def test_suffix(self):
        self.assertEqual(origin_cycle_number("foo_B"), 1)
        self.assertEqual(origin_cycle_number("foo_B@162"), 162)
        for bad in ("foo_B@", "foo_B@0", "foo_B@1@2", "", "foo_B@2.1"):
            with self.assertRaises(ValueError):
                origin_cycle_number(bad)


class ScoringTests(unittest.TestCase):
    def test_same_window_excludes_anchor_clamps_and_boundaries(self):
        s = scan([0.50, 0.55, 0.56, 5., 0.6], [1, 1, 1, 0, 1])
        r = scan([0., -0.05, -0.06, -1.7, -0.12], [1, 1, 1, 0, 1])
        for row, phase in ((s, "SET"), (r, "RESET")):
            np.testing.assert_array_equal(scoring_mask([row], phase), [[0, 0, 1, 0, 1]])

    def test_uninflated_interval_and_winkler_penalty(self):
        obs = np.array([[0.9, -1., 10., 11., 1e10]])
        metrics = interval_metrics(obs, np.ones(5), np.full(5, 10.), np.array([[1, 1, 1, 1, 0]], bool))
        self.assertEqual((metrics["hits"], metrics["points"]), (2, 4))
        self.assertEqual(metrics["coverage_pct"], 50.)
        self.assertEqual(metrics["mean_width_decade"], 1.)
        self.assertAlmostEqual(metrics["interval_score_decade"], 1 + np.log10(1.1 / .9) * 2 / .3 / 4)
        with self.assertRaises(ValueError):
            interval_metrics(obs, 10., 1., np.ones_like(obs, dtype=bool))

    def test_loop_pooling_and_reset_apex(self):
        from analysis.eval_v60_full_iv41_and_15cells import branch_scores, interval_summary

        obs = {"SET": np.ones((1, 4)), "RESET": np.ones((1, 4))}
        masks = {"SET": np.array([[0, 1, 0, 0]], bool), "RESET": np.array([[0, 1, 1, 1]], bool)}
        ps = np.full((1, 4), 10.)
        pr = np.array([[1., 1., 10., 100.]])
        scores = branch_scores(ps, pr, obs, masks, np.array([0., -.1, -.2, -.1]))
        self.assertAlmostEqual(scores["RESET_auto_outward_RMSE_decade"], np.sqrt(.5))
        self.assertAlmostEqual(scores["RESET_auto_return_RMSE_decade"], 2.)
        self.assertAlmostEqual(scores["Full_loop_RMSE_decade"], np.sqrt(6/4))
        mc = {"set_p15": np.ones(4) * 1.1, "set_p85": np.full(4, 2.),
              "rst_p15": np.ones(4), "rst_p85": np.ones(4)}
        stats = interval_summary(mc, obs, masks)
        self.assertEqual(stats["SET"]["coverage_pct"], 0.)
        self.assertEqual(stats["Full_loop"]["coverage_pct"], 75.)
        self.assertAlmostEqual(stats["Full_loop"]["interval_score_decade"],
                               stats["SET"]["interval_score_decade"] / 4)

    def test_current_floor_and_invalid_scores(self):
        p = np.array([1e-17, -1e-20, np.nan])
        m = np.array([0., 1e-19, 0.])
        self.assertAlmostEqual(rmse(p, m, np.array([True, True, False])), np.sqrt(.5))
        for mask in (np.zeros(3, bool), np.ones(3, bool)):
            with self.assertRaises(ValueError):
                rmse(p, m, mask)


if __name__ == "__main__":
    unittest.main()
