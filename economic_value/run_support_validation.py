"""Paired hairpin-delay sensitivity and matched catalog/prior validation.

Run from the root of artifact v0.1.2: python -m economic_value.run_support_validation
All other inputs, including the saved time-bounded prior solutions, are from that release.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from itertools import repeat
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .environment import _resolve, build_environment, catalog_support
from .hardening import evaluate_greedy_information_pair


ROOT = Path(__file__).resolve().parent.parent
FAMILIES = ("regular", "multi_hotspot", "asymmetric")
REFERENCE = 30
HAIRPIN_MS = (20, REFERENCE, 40)
CALIBRATION = ROOT / "economic_value/config/catalog_delay_model.json"
KEY = ["topology", "seed"]


def recalibrate():
    """Fit the original OLS specification on its development paths at each delay."""
    design, delays, hairpin = [], [], []
    for seed in range(10000, 10030):
        env = build_environment(seed, topology=FAMILIES[seed % 3])
        for p in env.paths:
            if not p["allowed"]:
                continue
            a, s = env.areas[p["area"]], env.sites[p["site"]]
            distance = np.hypot(a["x"] - s["x"], a["y"] - s["y"])
            design.append((1, distance, s["tier"] == "REGIONAL", s["tier"] == "CENTRAL"))
            delays.append(p["delay_ms"])
            hairpin.append(p["kind"] == "CORE_HAIRPIN")
    y = np.array(delays)[:, None] + np.outer(hairpin, np.array(HAIRPIN_MS) - REFERENCE)
    coefficients = np.linalg.lstsq(design, y, rcond=None)[0].T
    keys = ["intercept", "distance", "tier_regional", "tier_central"]
    models = {ms: dict(zip(keys, row), tier_local=0.0) for ms, row in zip(HAIRPIN_MS, coefficients)}
    frozen = json.loads(CALIBRATION.read_text())
    assert len(delays) == frozen["observations"]
    np.testing.assert_allclose([models[REFERENCE][k] for k in keys], [frozen[k] for k in keys])
    return models


def change_hairpin(env, ms):
    """Change only the core-path intercept; retain every draw, rule and condition."""
    if ms == REFERENCE:
        return env
    delays = env.delay_ms.copy()
    paths = []
    for p in env.paths:
        if p["kind"] == "CORE_HAIRPIN":
            delay = p["delay_ms"] + (ms - REFERENCE)
            p = dict(p, delay_ms=delay)
            delays[p["group"], p["site"]] = delay
        paths.append(p)
    raw, support = _resolve(paths, delays, env.metadata["delay_budget_ms"], *delays.shape)
    if ms > REFERENCE:
        assert np.all(support <= env.resolved_support)
    else:
        assert np.all(support >= env.resolved_support)
    return replace(env, paths=tuple(paths), delay_ms=delays, raw_status=raw,
                   resolved_support=support, instance=env.instance.with_support(support))


def evaluate(task, models):
    family, seed, settings = task
    base = build_environment(seed, topology=family,
                             demand_pattern="uniform" if family == "regular" else "hotspots")
    rows = []
    for ms in settings:
        env = change_hairpin(base, ms)
        instance = env.instance.with_budget(env.metadata["budget_levels"][2])
        outcomes = evaluate_greedy_information_pair(env, instance, models[ms])
        predicted = catalog_support(env, models[ms]).mean()
        for record in outcomes:
            rows.append(dict(topology=family, seed=seed, hairpin_ms=ms, budget=instance.budget,
                             max_revenue=instance.max_revenue, catalog_support_rate=predicted,
                             actual_support_rate=env.resolved_support.mean(),
                             **{k: record[k] for k in ("method", "profit", "selected_sites",
                                  "qualifying_coverage", "no_deployment", "revenue",
                                  "fixed_cost", "variable_cost")}))
    return rows


def wide_profits(data):
    return data.pivot(index=KEY + ["hairpin_ms", "budget", "max_revenue"],
                      columns="method", values="profit").rename(columns={
                          "Catalog + geography": "catalog", "Current feasibility": "current",
                      }).reset_index()


def report(data, prior, output):
    """Validate baseline identities before exporting either matched comparison."""
    final = pd.read_csv(ROOT / "results/final_v2/outcomes.csv").query("budget_index == 2")
    hairpin = data[data.seed >= 90000].copy()
    paired = wide_profits(hairpin)
    control = hairpin[hairpin.hairpin_ms == REFERENCE].merge(
        final, on=KEY + ["method"], suffixes=("", "_saved"), validate="one_to_one")
    assert len(control) == 60 and len(paired) == 90
    for k in ("budget", "profit", "qualifying_coverage"):
        np.testing.assert_allclose(control[k], control[k + "_saved"], rtol=1e-8, atol=1e-6)
    paired["gain"] = 100 * (paired.current - paired.catalog) / paired.max_revenue
    summary = paired.groupby("hairpin_ms").agg(environments=("gain", "size"),
        catalog_profit=("catalog", "mean"), current_profit=("current", "mean"),
        gain_points=("gain", "mean")).reset_index()
    # Resample whole environments within each of the three equally weighted families.
    rng = np.random.default_rng(20261130)
    draws = []
    for _, g in paired.groupby("topology"):
        v = g.pivot(index="seed", columns="hairpin_ms", values="gain")[list(HAIRPIN_MS)].to_numpy()
        assert v.shape == (10, 3) and np.isfinite(v).all()
        draws.append(v[rng.integers(len(v), size=(10000, len(v)))].mean(axis=1))
    summary["ci_low"], summary["ci_high"] = np.quantile(np.mean(draws, axis=0), [.025, .975], axis=0)
    hairpin.to_csv(output / "hairpin_outcomes.csv", index=False)
    summary.to_csv(output / "hairpin_summary.csv", index=False)

    controls = wide_profits(data[data.seed < 90000])
    matched = prior.merge(controls, on=KEY, validate="many_to_one", suffixes=("", "_replay"))
    assert len(controls) == 15 and len(matched) == len(prior) == 45
    np.testing.assert_allclose(matched.budget, matched.budget_replay)
    np.testing.assert_allclose(matched.current, matched.reference_profit, atol=1e-6)
    matched["prior_minus_catalog"] = 100 * (matched.realized_profit - matched.catalog) / matched.max_revenue
    matched["current_minus_prior"] = 100 * (matched.current - matched.realized_profit) / matched.max_revenue
    matched["current_minus_catalog"] = 100 * (matched.current - matched.catalog) / matched.max_revenue
    np.testing.assert_allclose(matched.prior_minus_catalog + matched.current_minus_prior,
                               matched.current_minus_catalog, atol=1e-8)
    matched.to_csv(output / "prior_matched_outcomes.csv", index=False)
    table = matched.groupby("sample_count").agg(environments=("current", "size"), catalog=("catalog", "mean"),
        prior=("realized_profit", "mean"), current=("current", "mean"),
        prior_minus_catalog=("prior_minus_catalog", "mean"), current_minus_prior=("current_minus_prior", "mean"),
        current_minus_catalog=("current_minus_catalog", "mean"))
    prior_blocks = matched.groupby(["seed", "sample_count"]).current_minus_prior.mean().unstack()
    assert prior_blocks.shape == (5, 3)
    values = prior_blocks[table.index].to_numpy()
    draws = np.random.default_rng(20261130).integers(len(values), size=(10000, len(values)))
    table["ci_low"], table["ci_high"] = np.quantile(values[draws].mean(axis=1), [.025, .975], axis=0)
    table.to_csv(output / "prior_matched_summary.csv")
    print(summary.to_string(index=False))


def capacity_check(output):
    """Bound each site's possible contribution before paying its fixed cost."""
    source = pd.read_csv(ROOT / "results/hardening_diagnostics_v1/experiment4_outcomes.csv")
    cases = source.query("compute_ratio == 0.75 and throughput_ratio == 3 and method == 'Current feasibility'")
    assert len(cases) == len(cases.drop_duplicates(KEY)) == 60
    rows = []
    for case in cases.itertuples():
        d = build_environment(case.seed, topology=case.topology,
            demand_pattern="uniform" if case.topology == "regular" else "hotspots",
            compute_ratio=.75, throughput_ratio=3).instance
        # An optimistic upper bound: ignore reachability, demand, budget and bandwidth.
        margin = (d.revenue[:, None] - d.variable_cost) / d.compute_per_unit[:, None]
        ceiling = d.compute_capacity * margin.max(axis=0).clip(min=0)
        below = ceiling <= d.fixed_cost
        selected = np.isin(d.site_ids, json.loads(case.selected_sites))
        assert not np.any(below & selected)
        rows.append(dict(seed=case.seed, topology=case.topology, sites=len(below),
                         cannot_recover_fixed=int(below.sum()), selected=int(selected.sum()),
                         qualifying_coverage=case.qualifying_coverage))
    pd.DataFrame(rows).to_csv(output / "compute_break_even.csv", index=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--output", type=Path, default=ROOT / "results/support_validation_v1")
    args = parser.parse_args()
    args.output.mkdir(exist_ok=True, parents=True)
    models = recalibrate()
    prior = pd.read_csv(ROOT / "results/prior_stability_v3/outcomes.csv")
    tasks = [(f, 90000 + 10000*i + r, HAIRPIN_MS) for i, f in enumerate(FAMILIES) for r in range(10)]
    tasks += [(f, s, (REFERENCE,)) for f, s in prior[KEY].drop_duplicates().itertuples(index=False, name=None)]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        rows = [row for batch in pool.map(evaluate, tasks, repeat(models)) for row in batch]
    report(pd.DataFrame(rows), prior, args.output)
    capacity_check(args.output)
    (args.output / "catalog_fits.json").write_text(json.dumps(models, indent=2) + "\n")


if __name__ == "__main__":
    main()
