# Economic Value of Design-Time Edge Feasibility Exposure

Version `v0.1.4` of the reproducibility artifact for *The Economic Value of
Design-Time Feasibility Exposure for Multi-Operator Edge Deployment*.

The artifact contains the synthetic path and policy generator, catalog and
prior-informed comparators, common profit model, correction model, frozen
configurations, raw experiment outcomes, summary tables, and plotting code.
All site locations, service demand, network paths, and monetary values are
synthetic. No operator data or market-calibrated prices are included.

## Setup

Use Python 3.8 or later in a clean environment:

```bash
python -m pip install -r requirements.txt
```

## Verify the released results

The following commands use the supplied raw outcomes and do not rerun the
computationally expensive planning campaign:

```bash
python -m unittest economic_value.test_correctness economic_value.test_hardening economic_value.test_support_validation
python -m economic_value.diagnose_informed_losses
python -m economic_value.analyze_extensions
python -m economic_value.validate_extensions
python -m economic_value.generate_extension_plots
```

`results/evidence_summary_v1/` contains the figure inputs and the exact
ten-case diagnosis of informed-greedy losses. Plots are written to
`figures/evidence_v1/`. The numerical runners never make plots.

## Regenerate the experiments

The frozen configurations are in `economic_value/config/`. The principal
independent evaluation is:

```bash
python -m economic_value.run_final_evaluation \
  --config economic_value/config/final_v2.json --output results/final_v2
```

The matched requirement comparator is:

```bash
python -m economic_value.run_prior_stability \
  --config economic_value/config/requirement_prior_v1.json \
  --output results/requirement_prior_v1
```

This validation uses 15 physical environments (five per topology, seeds
starting at 70000) under three delay profiles, for 45 environment-profile
cases. The separate 50-ms prior-stability subset uses 15 different physical
environments (seeds starting at 46000). Thus its 48-map effect differs from
the 50-ms requirement-validation effect despite matching sample count,
profile, and budget.

To reproduce the supplementary network sensitivity and matched comparison:

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m economic_value.run_support_validation --workers 4
```

`results/support_validation_v1/` contains the separate catalog fits, 180 raw
planner outcomes from 30 networks at three fixed core delays (20/30/40 ms),
and the paired gains. Only the core-path intercept changes. The script refits
the catalog rule on development paths at each setting and checks the 30-ms
control against the frozen principal run. It also replays catalog and current
planning on the 15 prior-stability environments, joins the saved sampled
solutions by seed and topology, and checks all informed profits and budgets.
Differences in the matched tables are profit differences per 100 units of
potential revenue, not relative increases in profit. Prior sample counts use
nested maps. The new prior interval keeps each seed's three topologies together.
`compute_break_even.csv` records how many sites could not cover their fixed
cost even at full compute utilization and the best unit margin, ignoring
demand, reachability and network capacity.

The correction experiment's CSV field `detection_fraction` is the fraction
of the horizon before purchased sites may be added or dropped. Assignment
within the initial footprint already uses actual support from the start.

Additional runner commands and seed ranges are documented in
`EXPERIMENT_PROTOCOL.md`. Supplied raw CSV files let readers inspect and
replot the results without waiting for every solver run. Checkpoints were
omitted from the release because they duplicate those CSV outcomes; rerunning
the numerical modules creates fresh checkpoints.

## Scope

The 20 ms catalog estimator predicts no supported site, which is diagnosed
explicitly in `requirement_catalog_diagnostics.csv`. The 20 ms result against
that catalog baseline is an empty-baseline boundary; the prior-informed
comparison provides the stronger strict-requirement check. The largest
250-area/500-site scaling runs reach the time limit and return incumbents.

The study evaluates a truthful resolved support map. The EDFS-style response
replay is a synthetic integration check for one operator and profile.
