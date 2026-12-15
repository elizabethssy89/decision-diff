"""Decision-level comparison of a legacy and a migrated output table.

A *decision* is a column whose value a business acts on: a price band, an approval
flag, whether a minimum charge applies, the final price rounded to the cent. Two tables
are decision-consistent when, record by record, every decision column agrees.
"""
from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

KINDS = ("category", "flag", "amount")
_TRUE = {"true", "t", "yes", "y", "1"}
_FALSE = {"false", "f", "no", "n", "0"}


@dataclass(frozen=True)
class Decision:
    """One decision column.

    kind:
        ``"category"`` - equal values only (a band, a status, a code);
        ``"flag"`` - booleans, also written as 1/0, Y/N, yes/no, true/false;
        ``"amount"`` - numbers that differ by more than ``tolerance`` count as changed.
    legacy_column / new_column:
        set these when the column is named differently in the two tables.
    """

    column: str
    kind: str = "category"
    tolerance: float = 0.0
    legacy_column: str | None = None
    new_column: str | None = None

    def __post_init__(self):
        if self.kind not in KINDS:
            raise ValueError(f"kind must be one of {KINDS}, not {self.kind!r}")
        if self.tolerance < 0:
            raise ValueError("tolerance must be non-negative")

    @property
    def left(self) -> str:
        return self.legacy_column or self.column

    @property
    def right(self) -> str:
        return self.new_column or self.column


@dataclass
class CompareResult:
    """Outcome of :func:`compare`.

    changes:
        one row per changed decision: key columns, ``decision``, ``legacy``, ``new``.
    summary:
        one row per decision column: records compared, records changed and their share.
    missing_keys / extra_keys:
        keys present only in the legacy table / only in the new table.
    """

    key: list[str]
    n_compared: int
    changes: pd.DataFrame
    summary: pd.DataFrame
    missing_keys: pd.DataFrame
    extra_keys: pd.DataFrame
    decisions: list[Decision] = field(default_factory=list)

    @property
    def changed_records(self) -> int:
        """Records with at least one changed decision."""
        if self.changes.empty:
            return 0
        return int(self.changes[self.key].drop_duplicates().shape[0])

    @property
    def consistent(self) -> bool:
        """True if no decision changed and both tables hold the same keys."""
        return self.changes.empty and self.missing_keys.empty and self.extra_keys.empty

    def to_markdown(self) -> str:
        """A short report, e.g. for a CI job summary."""
        lines = [
            "## decision-diff",
            "",
            f"Records compared: **{self.n_compared:,}**. "
            f"Records with a changed decision: **{self.changed_records:,}**. "
            f"Keys only in legacy: {len(self.missing_keys):,}; "
            f"only in new: {len(self.extra_keys):,}.",
            "",
            "| Decision | Kind | Changed | Share |",
            "|---|---|---:|---:|",
        ]
        for r in self.summary.itertuples():
            lines.append(f"| `{r.decision}` | {r.kind} | {r.changed:,} | {r.share:.2%} |")
        lines.append("")
        lines.append("Consistent." if self.consistent else "**Not consistent.**")
        return "\n".join(lines)


def _as_flag(s: pd.Series) -> pd.Series:
    if pd.api.types.is_bool_dtype(s):
        return s.astype("boolean")
    if pd.api.types.is_numeric_dtype(s):
        out = pd.Series(pd.NA, index=s.index, dtype="boolean")
        ok = s.notna()
        out[ok] = s[ok] != 0
        return out
    text = s.astype("string").str.strip().str.lower()
    out = pd.Series(pd.NA, index=s.index, dtype="boolean")
    out[text.isin(_TRUE)] = True
    out[text.isin(_FALSE)] = False
    bad = text.notna() & ~text.isin(_TRUE | _FALSE)
    if bad.any():
        raise ValueError(f"cannot read {s.name!r} as a flag: {text[bad].iloc[0]!r}")
    return out


def _differs(a: pd.Series, b: pd.Series, d: Decision) -> np.ndarray:
    if d.kind == "flag":
        a, b = _as_flag(a), _as_flag(b)
    if d.kind == "amount":
        a = pd.to_numeric(a, errors="raise").astype(float)
        b = pd.to_numeric(b, errors="raise").astype(float)
        both = a.notna() & b.notna()
        one_missing = a.isna() != b.isna()
        # a small slack so that 0.30 vs 0.31 with tolerance 0.01 is not flagged by float error
        slack = 1e-9 * np.maximum(1.0, np.maximum(a.abs(), b.abs()))
        return (one_missing | (both & ((a - b).abs() > d.tolerance + slack))).to_numpy()
    na_a, na_b = a.isna().to_numpy(), b.isna().to_numpy()
    eq = (a.astype(object).to_numpy() == b.astype(object).to_numpy())
    return np.where(na_a | na_b, na_a != na_b, ~eq)


def _key_list(key: str | Sequence[str]) -> list[str]:
    return [key] if isinstance(key, str) else list(key)


def _check(df: pd.DataFrame, key: list[str], cols: Iterable[str], name: str) -> None:
    missing = [c for c in [*key, *cols] if c not in df.columns]
    if missing:
        raise KeyError(f"{name} table has no column(s) {missing}")
    dup = df.duplicated(key)
    if dup.any():
        raise ValueError(
            f"{name} table has {int(dup.sum())} duplicate key(s), e.g. "
            f"{df.loc[dup, key].iloc[0].tolist()}; decisions are compared per key"
        )


def compare(
    legacy: pd.DataFrame,
    new: pd.DataFrame,
    key: str | Sequence[str],
    decisions: Sequence[Decision | str],
) -> CompareResult:
    """Compare the decision columns of two tables, record by record.

    ``key`` identifies a record in both tables and must be unique in each. If the new
    system issues new identifiers, join a crosswalk to the legacy key first; comparing
    by the new key hides duplicates and flags harmless re-keying as a change.
    """
    key = _key_list(key)
    decs = [Decision(d) if isinstance(d, str) else d for d in decisions]
    if not decs:
        raise ValueError("give at least one decision column")
    _check(legacy, key, [d.left for d in decs], "legacy")
    _check(new, key, [d.right for d in decs], "new")

    lcols = sorted({d.left for d in decs} - set(key))
    rcols = sorted({d.right for d in decs} - set(key))
    left = legacy[key + lcols].rename(columns={c: f"{c}__legacy" for c in lcols})
    right = new[key + rcols].rename(columns={c: f"{c}__new" for c in rcols})
    merged = left.merge(right, on=key, how="outer", indicator=True)
    both = merged[merged["_merge"] == "both"].reset_index(drop=True)

    def col(d: Decision, side: str) -> str:
        name = d.left if side == "legacy" else d.right
        return name if name in key else f"{name}__{side}"

    change_frames, rows = [], []
    for d in decs:
        a, b = both[col(d, "legacy")], both[col(d, "new")]
        mask = _differs(a, b, d)
        n_changed = int(mask.sum())
        rows.append({"decision": d.column, "kind": d.kind, "compared": len(both),
                     "changed": n_changed,
                     "share": n_changed / len(both) if len(both) else 0.0})
        if n_changed:
            f = both.loc[mask, key].copy()
            f["decision"] = d.column
            f["legacy"] = a[mask].to_numpy()
            f["new"] = b[mask].to_numpy()
            change_frames.append(f)

    columns = [*key, "decision", "legacy", "new"]
    changes = (pd.concat(change_frames, ignore_index=True) if change_frames
               else pd.DataFrame(columns=columns))
    return CompareResult(
        key=key,
        n_compared=len(both),
        changes=changes[columns],
        summary=pd.DataFrame(rows, columns=["decision", "kind", "compared", "changed",
                                            "share"]),
        missing_keys=merged.loc[merged["_merge"] == "left_only", key].reset_index(drop=True),
        extra_keys=merged.loc[merged["_merge"] == "right_only", key].reset_index(drop=True),
        decisions=decs,
    )
