"""Choosing records for a quote-level (record-level) check.

Three samplers:

* :func:`random_sample` - the baseline. In two pre-registered studies no hand-built
  score beat it by a useful margin once reconciliation was in place; start here.
* :func:`block_random_sample` - a random sample spread across blocks such as
  market x week: distinct blocks drawn at random, one random record from each. In the
  author's benchmark it did as well as the boundary sample below and needs no
  thresholds; it is the cheapest baseline any targeted design should beat.
* :func:`boundary_sample` - records closest to a decision boundary (a minimum charge,
  an approval threshold, a band edge), spread across blocks such as market x week.
  These are the records where a small numeric fault can change a decision while
  totals still reconcile. Use it beside a random sample, not instead of it, and check
  with :func:`decision_diff.required_advantage` what it would have to achieve.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np
import pandas as pd


def random_sample(df: pd.DataFrame, n: int, seed: int | None = None) -> pd.DataFrame:
    """``n`` records drawn uniformly without replacement (all records if n >= len)."""
    if n < 0:
        raise ValueError("n must be non-negative")
    return df.sample(n=min(n, len(df)), random_state=seed)


def block_random_sample(
    df: pd.DataFrame,
    n: int,
    blocks: Sequence[str],
    seed: int | None = None,
) -> pd.DataFrame:
    """``n`` records spread across ``blocks``, chosen at random.

    Blocks (e.g. ``["market", "week"]``) are visited in a random order, and each gives
    one record drawn at random from it, so the first ``n`` blocks visited are a uniform
    random choice of ``n`` distinct blocks. If ``n`` exceeds the number of blocks, further
    rounds take a second random record from each block, and so on.
    """
    if n < 0:
        raise ValueError("n must be non-negative")
    if not blocks:
        raise ValueError("give at least one block column")
    missing = [b for b in blocks if b not in df.columns]
    if missing:
        raise KeyError(f"no block column(s) {missing}")
    rng = np.random.default_rng(seed)
    work = df.assign(_tie=rng.random(len(df))).sort_values("_tie")
    keys = work.groupby(list(blocks), dropna=False, sort=False).ngroup()
    order = rng.permutation(int(keys.max()) + 1 if len(work) else 0)
    work = work.assign(_round=work.groupby(list(blocks), dropna=False).cumcount(),
                       _block=order[keys.to_numpy()] if len(work) else keys)
    out = work.sort_values(["_round", "_block"]).head(n)
    return out.drop(columns=["_tie", "_round", "_block"])


def boundary_distance(
    df: pd.DataFrame,
    boundaries: Mapping[str, Sequence[float]],
    scale: Mapping[str, float] | None = None,
) -> pd.DataFrame:
    """Distance of each record to its nearest decision boundary.

    For a column x with thresholds t, the distance is |x - t| / s, where s is
    ``scale[column]`` if given, otherwise |t| (relative distance), or 1 when t = 0.
    Returns columns ``distance`` and ``nearest`` (the column whose boundary is nearest);
    records with no value in any boundary column get distance +inf.
    """
    if not boundaries:
        raise ValueError("give at least one boundary column")
    best = pd.Series(np.inf, index=df.index)
    nearest = pd.Series(pd.NA, index=df.index, dtype="string")
    for col, thresholds in boundaries.items():
        if col not in df.columns:
            raise KeyError(f"no column {col!r}")
        x = pd.to_numeric(df[col], errors="coerce").astype(float)
        for t in thresholds:
            s = (scale or {}).get(col, abs(t) if t != 0 else 1.0)
            if s <= 0:
                raise ValueError(f"scale for {col!r} must be positive")
            d = ((x - t).abs() / s).fillna(np.inf)
            closer = d < best
            best = best.where(~closer, d)
            nearest = nearest.where(~closer, col)
    return pd.DataFrame({"distance": best, "nearest": nearest})


def boundary_sample(
    df: pd.DataFrame,
    n: int,
    boundaries: Mapping[str, Sequence[float]],
    blocks: Sequence[str] | None = None,
    scale: Mapping[str, float] | None = None,
    seed: int | None = None,
) -> pd.DataFrame:
    """``n`` records closest to a decision boundary, spread across ``blocks``.

    With blocks (e.g. ``["market", "week"]``), records are taken in rounds: in each round
    the closest remaining record of every block, blocks ordered by that record's
    distance. So every block is visited before any block gives a second record, which
    keeps a fault confined to one block from being missed by a sample that crowds into
    a few blocks. Ties are broken at random with ``seed``.

    The result keeps the input columns and adds ``_distance`` and ``_nearest``.
    """
    if n < 0:
        raise ValueError("n must be non-negative")
    bd = boundary_distance(df, boundaries, scale)
    rng = np.random.default_rng(seed)
    work = df.assign(_distance=bd["distance"], _nearest=bd["nearest"],
                     _tie=rng.random(len(df)))
    work = work[np.isfinite(work["_distance"])]
    if blocks:
        missing = [b for b in blocks if b not in df.columns]
        if missing:
            raise KeyError(f"no block column(s) {missing}")
        work = work.sort_values(["_distance", "_tie"])
        work["_round"] = work.groupby(list(blocks), dropna=False).cumcount()
        work = work.sort_values(["_round", "_distance", "_tie"])
        out = work.head(n).drop(columns=["_round", "_tie"])
    else:
        out = work.sort_values(["_distance", "_tie"]).head(n).drop(columns=["_tie"])
    return out
