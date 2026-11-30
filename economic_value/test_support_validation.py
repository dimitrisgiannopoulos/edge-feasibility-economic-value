"""Fast checks of the controlled path change and published paired outcomes."""

import json
import unittest

import numpy as np
import pandas as pd

from .environment import build_environment
from .run_support_validation import HAIRPIN_MS, KEY, ROOT, change_hairpin


class SupportValidationTests(unittest.TestCase):
    def test_only_core_delay_changes(self):
        env = build_environment(90000, demand_pattern="uniform")
        for ms in HAIRPIN_MS:
            changed = change_hairpin(env, ms)
            self.assertIs(changed.sites, env.sites)
            self.assertEqual(changed.instance.budget, env.instance.budget)
            for old, new in zip(env.paths, changed.paths):
                g, s = old["group"], old["site"]
                if old["kind"] != "CORE_HAIRPIN":
                    self.assertEqual(new, old)
                    self.assertEqual(changed.resolved_support[g, s], env.resolved_support[g, s])
                else:
                    self.assertAlmostEqual(new["delay_ms"], old["delay_ms"] + (ms - 30))
                    self.assertEqual(changed.resolved_support[g, s], new["delay_ms"] <= 50)

    def test_paired_figures_reconcile(self):
        path = ROOT / "results/support_validation_v1"
        data = pd.read_csv(path / "hairpin_outcomes.csv")
        self.assertEqual(len(data), 180)
        np.testing.assert_allclose(data.profit, data.revenue - data.fixed_cost - data.variable_cost)
        pivot = data.pivot(index=[*KEY, "hairpin_ms", "max_revenue"], columns="method",
                           values="profit").reset_index()
        pivot["gain"] = 100*(pivot["Current feasibility"] - pivot["Catalog + geography"]) / pivot.max_revenue
        summary = pd.read_csv(path / "hairpin_summary.csv").set_index("hairpin_ms")
        np.testing.assert_allclose(summary.gain_points, pivot.groupby("hairpin_ms").gain.mean())
        matched = pd.read_csv(path / "prior_matched_outcomes.csv")
        self.assertTrue((matched.groupby(KEY).sample_count.nunique() == 3).all())
        self.assertEqual(matched.groupby(KEY).ngroups, 15)
        np.testing.assert_allclose(matched.current_minus_prior + matched.prior_minus_catalog,
                                   matched.current_minus_catalog, atol=1e-8)
        # A purchased site must appear only once in a footprint.
        for selection in data.selected_sites.map(json.loads):
            self.assertEqual(len(selection), len(set(selection)))


if __name__ == "__main__":
    unittest.main()
