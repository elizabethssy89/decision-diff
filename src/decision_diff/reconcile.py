"""Data-level reconciliation: the checks migrations usually run.

These are reported beside the decision comparison so that a team can see the case this
package exists for: every reconciliation check passes, and decisions still changed.
"""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import pandas as pd


@dataclass
class ReconcileResult:
    """One row per check in ``checks``: name, legacy value, new value, passed."""

    checks: pd.DataFrame

    @property
    def passed(self) -> bool:
        return bool(self.checks["passed"].all())

    def to_markdown(self) -> str:
        lines = ["| Check | Legacy | New | Passed |", "|---|---:|---:|---|"]
        for r in self.checks.itertuples():
            lines.append(f"| {r.check} | {r.legacy} | {r.new} | {'yes' if r.passed else 'no'} |")
        return "\n".join(lines)


def _fmt(x) -> str:
    return f"{x:,.2f}" if isinstance(x, float) else f"{x:,}"


def reconcile(
    legacy: pd.DataFrame,
    new: pd.DataFrame,
    key: str | Sequence[str],
    sum_columns: Sequence[str] = (),
    rel_tolerance: float = 0.001,
    not_null: Sequence[str] = (),
) -> ReconcileResult:
    """Row counts, distinct keys, column totals within a relative tolerance, null counts.

    ``rel_tolerance`` is the share of the legacy total that the new total may differ by
    (0.001 = 0.1%, a common setting). Use 0 for an exact comparison.
    """
    key = [key] if isinstance(key, str) else list(key)
    rows = []

    def add(name, a, b, ok):
        rows.append({"check": name, "legacy": _fmt(a), "new": _fmt(b), "passed": bool(ok)})

    add("row count", len(legacy), len(new), len(legacy) == len(new))
    ka = int(legacy[key].drop_duplicates().shape[0])
    kb = int(new[key].drop_duplicates().shape[0])
    add("distinct keys", ka, kb, ka == kb)
    for c in sum_columns:
        a = float(pd.to_numeric(legacy[c]).sum())
        b = float(pd.to_numeric(new[c]).sum())
        add(f"sum of {c}", a, b, abs(a - b) <= rel_tolerance * abs(a) + 1e-9)
    for c in not_null:
        a, b = int(legacy[c].isna().sum()), int(new[c].isna().sum())
        add(f"nulls in {c}", a, b, b == 0)
    return ReconcileResult(pd.DataFrame(rows, columns=["check", "legacy", "new", "passed"]))
