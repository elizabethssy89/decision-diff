# decision-diff

[![PyPI](https://img.shields.io/pypi/v/decision-diff)](https://pypi.org/project/decision-diff/)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue)](https://pypi.org/project/decision-diff/)
[![CI](https://github.com/elizabethssy89/decision-diff/actions/workflows/ci.yml/badge.svg)](https://github.com/elizabethssy89/decision-diff/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue)](LICENSE)

**Check that a data migration keeps business decisions, not only rows and totals.**

When pricing, billing or eligibility logic moves from legacy SQL, spreadsheets and
macros to a cloud data platform, the migration is usually signed off on reconciliation:
row counts match, keys are unique, column totals agree within 0.1%. Those checks can all
pass while a minimum charge starts applying to different customers, an approval flag
flips, or a price crosses a band edge. `decision-diff` compares the decisions
themselves, record by record, and tells you how many records to check by hand and
whether a "smart" sample is worth building.

```text
$ decision-diff compare legacy.csv new.csv --key quote_id --decision price_band \
    --decision min_charge_applied:flag --decision needs_approval:flag \
    --decision total_price:amount:0.005 --sum total_price

Records compared: 5,000. Records with a changed decision: 58.

| Decision           | Kind     | Changed | Share |
|--------------------|----------|--------:|------:|
| price_band         | category |       0 | 0.00% |
| min_charge_applied | flag     |      58 | 1.16% |
| needs_approval     | flag     |       0 | 0.00% |
| total_price        | amount   |      58 | 1.16% |

Data-level reconciliation
| Check              | Legacy     | New        | Passed |
|--------------------|-----------:|-----------:|--------|
| row count          | 5,000      | 5,000      | yes    |
| distinct keys      | 5,000      | 5,000      | yes    |
| sum of total_price | 966,579.97 | 966,473.01 | yes    |

Reconciliation passed, but decisions changed: the checks above would not have caught this.
```

(Output of the bundled synthetic example, slightly condensed.)

## Install

```bash
pip install decision-diff        # Python 3.10+, depends only on pandas
```

From source: `pip install -e ".[dev]"` in a clone of this repository.

## What it does

| Command / function | Question it answers |
|---|---|
| `compare` | Which records changed a decision, and would reconciliation have noticed? |
| `sample` | Which records should a person check? Random, random but spread across blocks, or closest to a decision boundary. |
| `sample-size` | How many random records catch a fault that changes k of N records, with 95% probability? |
| `optimal` | How many random records are worth checking, given what a missed decision costs? |
| `threshold` | How much better than random must a targeted sample be to be worth building? |

### 1. Compare decisions

```python
import pandas as pd
from decision_diff import Decision, compare, reconcile

legacy = pd.read_csv("legacy.csv")
new = pd.read_csv("new.csv")

result = compare(legacy, new, key="quote_id", decisions=[
    Decision("price_band"),                          # equal values only
    Decision("needs_approval", kind="flag"),         # True/False, 1/0, Y/N ...
    Decision("total_price", kind="amount", tolerance=0.005),
])
result.summary          # per decision: compared, changed, share
result.changes          # one row per changed decision: key, decision, legacy, new
result.missing_keys     # keys only in the legacy table
result.extra_keys       # keys only in the new table
print(result.to_markdown())

reconcile(legacy, new, key="quote_id", sum_columns=["total_price"]).passed
```

The key must be unique in both tables. If the new platform issues new identifiers,
join a crosswalk to the legacy key first: comparing by the new key hides duplicated
records and reports harmless re-keying as a change.

### 2. Choose records to inspect

```python
from decision_diff import block_random_sample, boundary_sample, random_sample

random_sample(new, 50, seed=1)

block_random_sample(new, 50, blocks=["market", "week"], seed=1)

boundary_sample(
    new, 50,
    boundaries={"pre_min_price": [75.0], "total_price": [150, 500, 1500]},
    blocks=["market", "week"],
    seed=1,
)
```

`boundary_sample` ranks records by their relative distance to the nearest threshold
and takes them in rounds across blocks, so every market × week is visited before any
gives a second record.

`block_random_sample` draws distinct blocks at random and one random record from each.
From the command line, `--block` without `--boundary` gives this sample.

**Start with a random sample.** In two pre-registered studies by the author (below),
neither a risk score nor a boundary-and-coverage sample added more to reconciliation
than a random sample of the same size by a useful margin. A block-balanced random
sample did as well as the boundary sample and needs no thresholds, so it is the
baseline a targeted design has to beat. If you build one, use it beside a random
sample, and run `threshold` first.

### 3. How many records?

```bash
$ decision-diff sample-size --records 6000 --affected 120
Inspect 147 random records: P(at least one of 120 changed records in the sample) = 0.951.

$ decision-diff optimal --incidence 0.01 --decisions 60 --loss-ratio 100 --coverage 0.8
Inspect 248 random records (value index 12.1); they catch such a fault with probability 0.917.

$ decision-diff optimal --incidence 0.001 --decisions 6 --loss-ratio 100 --coverage 0.8
Random sampling does not pay for this fault class (value index 0.12 <= 1): the expected
loss it prevents is below the cost of the inspections.
```

`optimal` minimises inspection cost plus the expected loss from a fault that both the
existing checks and the sample miss. `--loss-ratio` is the cost of one undetected
decision change divided by the cost of inspecting one record. `--incidence` is the
share of records the fault affects in any output (k/N), which is what a sample can see;
`--decisions` is the number of records whose decision changes (D), which is what a miss
costs. Random sampling for a class of faults pays only if
loss-ratio × (1 − coverage) × D × k/N > 1. When every affected record also changes a
decision this is loss-ratio × (1 − coverage) × N × p² > 1, so very rare faults are
seldom worth hunting by sampling.

### 4. Is a targeted sample worth building?

```bash
$ decision-diff threshold --coverage 0.77 --gain 0.02
With the existing check catching 77% of faults, a targeted sample needs to beat a random
sample of the same size by 0.087 (detection probability) on the faults that check misses,
to gain 0.020 overall.
```

Once reconciliation is in place, a second check only adds on the faults reconciliation
misses: overall gain = (1 − coverage) × advantage there. With reconciliation catching
77% of faults, a 2-point gain needs about a 9-point advantage on the rest. Estimate that
advantage before investing in a scoring model.

## Use in CI

`--fail-on-change` exits with status 1 when any decision changed, and the report is
appended to the GitHub Actions job summary when `GITHUB_STEP_SUMMARY` is set:

```yaml
- run: pip install decision-diff
- run: >
    decision-diff compare legacy.csv new.csv --key quote_id
    --decision needs_approval:flag --decision total_price:amount:0.005
    --sum total_price --fail-on-change --out changed_decisions.csv
```

## Try it

```bash
python examples/make_example.py     # synthetic quotes, ids start with SYN-
decision-diff compare examples/data/legacy.csv examples/data/new.csv --key quote_id \
  --decision price_band --decision min_charge_applied:flag \
  --decision needs_approval:flag --decision total_price:amount:0.005 --sum total_price
```

The example migration tests the minimum charge before the fuel surcharge instead of
after it. Totals move by about 0.01%, inside a 0.1% tolerance, and 58 of 5,000 quotes
change their minimum-charge decision.

## Background

The methods come from research on validating pricing-system migrations by Suying Song:
an open benchmark with a legacy and a dbt implementation of the same pricing rules,
and two pre-registered confirmatory studies on generated and real-world faults. In that
benchmark, data-level reconciliation missed 20–23% of the faults that changed a business
decision, and a small random sample of records closed more than half of the gap.

> Song, S. *When Better Checks Add Less: Conditional Complementarity in
> Decision-System Validation.* Manuscript in preparation.

The benchmark (code, synthetic data, protocols and all results) is open:

> Song, S. (2026). *When Reconciliation Is Not Enough: A Decision-Aware Validation
> Benchmark for Pricing-System Migrations* (Version 1.0.0). Zenodo.
> https://doi.org/10.5281/zenodo.25309285 ·
> [GitHub](https://github.com/elizabethssy89/decision-aware-migration-benchmark)

The manuscript will be linked here when it is public. How the package maps to the paper:

| Package | Paper |
|---|---|
| `compare`, `reconcile` | decision consistency vs. data-level reconciliation (sections 3.1, 3.2 and 5.1) |
| `sample_size_for_detection`, `detection_probability` | sample sizes for a random record sample (section 8.3) |
| `optimal_random_sample` | when random sampling pays, and how much (section 7.2) |
| `required_advantage`, `expected_gain` | the decomposition and the threshold delta / (1 - pi) (sections 3.4 and 6.3) |
| `boundary_sample` | boundary-and-coverage targeting, tested in the second registered study (section 6) |
| `block_random_sample` | the block-balanced random baseline (section 6.4) |

## Citing

See [`CITATION.cff`](CITATION.cff), or use GitHub's "Cite this repository" button.

## Contributing

Issues and pull requests are welcome, especially reports of migration faults that
reconciliation missed in practice (anonymised), and adapters for other table sources.
Run `pytest` and `ruff check .` before opening a pull request.

## License

MIT. See [`LICENSE`](LICENSE).
