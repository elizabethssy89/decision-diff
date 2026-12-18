"""Command line: decision-diff {compare, sample, sample-size, optimal, threshold}."""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import pandas as pd

from decision_diff import budget
from decision_diff.compare import Decision, compare
from decision_diff.reconcile import reconcile
from decision_diff.sampling import block_random_sample, boundary_sample, random_sample


def _read(path: str) -> pd.DataFrame:
    p = Path(path)
    if p.suffix.lower() in {".parquet", ".pq"}:
        return pd.read_parquet(p)
    return pd.read_csv(p, compression="infer")


def _decision(spec: str) -> Decision:
    """column[:kind[:tolerance]], e.g. needs_approval:flag or total_price:amount:0.01"""
    parts = spec.split(":")
    if len(parts) > 3:
        raise argparse.ArgumentTypeError(f"bad decision {spec!r}")
    try:
        return Decision(parts[0], *(parts[1:2] or ["category"]),
                        *([float(parts[2])] if len(parts) == 3 else []))
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from exc


def _boundary(spec: str) -> tuple[str, list[float]]:
    """column=t1,t2,..."""
    col, _, values = spec.partition("=")
    if not col or not values:
        raise argparse.ArgumentTypeError(f"bad boundary {spec!r}; use column=t1,t2")
    return col, [float(v) for v in values.split(",")]


def _cmd_compare(a) -> int:
    legacy, new = _read(a.legacy), _read(a.new)
    res = compare(legacy, new, key=a.key, decisions=a.decision)
    rec = reconcile(legacy, new, key=a.key, sum_columns=a.sum or (),
                    rel_tolerance=a.rel_tolerance)
    report = (res.to_markdown() + "\n\n### Data-level reconciliation\n\n"
              + rec.to_markdown() + "\n")
    if rec.passed and not res.consistent:
        report += ("\nReconciliation passed, but decisions changed: the checks above "
                   "would not have caught this.\n")
    print(report)
    if a.markdown:
        Path(a.markdown).write_text(report, encoding="utf-8")
    summary = os.environ.get("GITHUB_STEP_SUMMARY")
    if summary:
        with open(summary, "a", encoding="utf-8") as fh:
            fh.write(report)
    if a.out:
        res.changes.to_csv(a.out, index=False)
    return 1 if a.fail_on_change and not res.consistent else 0


def _cmd_sample(a) -> int:
    df = _read(a.table)
    if a.boundary:
        out = boundary_sample(df, a.n, dict(a.boundary), blocks=a.block, seed=a.seed)
    elif a.block:
        out = block_random_sample(df, a.n, a.block, seed=a.seed)
    else:
        out = random_sample(df, a.n, seed=a.seed)
    if a.out:
        out.to_csv(a.out, index=False)
    else:
        out.to_csv(sys.stdout, index=False)
    return 0


def _cmd_sample_size(a) -> int:
    b = budget.sample_size_for_detection(a.records, a.affected, a.confidence)
    p = budget.detection_probability(a.records, a.affected, b)
    print(f"Inspect {b:,} random records: P(at least one of {a.affected:,} changed "
          f"records in the sample) = {p:.3f}.")
    return 0


def _cmd_optimal(a) -> int:
    r = budget.optimal_random_sample(a.incidence, a.decisions, a.loss_ratio, a.coverage,
                                     a.records)
    if not r.pays:
        print(f"Random sampling does not pay for this fault class (value index "
              f"{r.value_index:.3g} <= 1): the expected loss it prevents is below the "
              f"cost of the inspections.")
    else:
        print(f"Inspect {r.sample_size:,} random records (value index {r.value_index:.3g}); "
              f"they catch such a fault with probability {r.detection:.3f}.")
    return 0


def _cmd_threshold(a) -> int:
    need = budget.required_advantage(a.gain, a.coverage)
    print(f"With the existing check catching {a.coverage:.0%} of faults, a targeted "
          f"sample needs to beat a random sample of the same size by {need:.3f} "
          f"(detection probability) on the faults that check misses, to gain {a.gain:.3f} "
          f"overall.")
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="decision-diff", description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)

    c = sub.add_parser("compare", help="compare decisions in two tables (CSV or Parquet)")
    c.add_argument("legacy")
    c.add_argument("new")
    c.add_argument("--key", action="append", required=True,
                   help="key column; repeat for a composite key")
    c.add_argument("--decision", action="append", type=_decision, required=True,
                   help="column[:category|flag|amount[:tolerance]]; repeat")
    c.add_argument("--sum", action="append", help="column to reconcile by total; repeat")
    c.add_argument("--rel-tolerance", type=float, default=0.001,
                   help="relative tolerance on totals (default 0.001)")
    c.add_argument("--out", help="write the changed decisions to this CSV")
    c.add_argument("--markdown", help="write the report to this Markdown file")
    c.add_argument("--fail-on-change", action="store_true",
                   help="exit 1 if any decision changed (for CI)")
    c.set_defaults(func=_cmd_compare)

    s = sub.add_parser("sample", help="choose records to inspect")
    s.add_argument("table")
    s.add_argument("--n", type=int, required=True)
    s.add_argument("--boundary", action="append", type=_boundary,
                   help="column=t1,t2 : sample records closest to these thresholds")
    s.add_argument("--block", action="append",
                   help="spread the sample across this column (alone: block-balanced random)")
    s.add_argument("--seed", type=int)
    s.add_argument("--out")
    s.set_defaults(func=_cmd_sample)

    z = sub.add_parser("sample-size", help="random sample needed to catch a fault")
    z.add_argument("--records", type=int, required=True, help="N, records in the output")
    z.add_argument("--affected", type=int, required=True,
                   help="k, records that differ in any output")
    z.add_argument("--confidence", type=float, default=0.95)
    z.set_defaults(func=_cmd_sample_size)

    o = sub.add_parser("optimal", help="cost-minimising random sample for a fault class")
    o.add_argument("--incidence", type=float, required=True,
                   help="p = k/N, share of records that differ in any output")
    o.add_argument("--decisions", type=float, required=True,
                   help="D, records whose decision changes")
    o.add_argument("--loss-ratio", type=float, required=True,
                   help="cost of a missed decision / cost of inspecting one record")
    o.add_argument("--coverage", type=float, default=0.0,
                   help="pi, share of such faults the existing checks catch")
    o.add_argument("--records", type=int, help="N, to cap the sample")
    o.set_defaults(func=_cmd_optimal)

    t = sub.add_parser("threshold", help="advantage a targeted sample needs to pay")
    t.add_argument("--gain", type=float, default=0.02, help="overall gain wanted (default 0.02)")
    t.add_argument("--coverage", type=float, required=True,
                   help="pi, share of faults the existing check catches")
    t.set_defaults(func=_cmd_threshold)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return args.func(args)
    except (KeyError, ValueError) as exc:
        print(f"decision-diff: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
