"""Write a small synthetic legacy/new pair where every reconciliation check passes and
decisions still change. All data are synthetic (record ids start with SYN-).

    python examples/make_example.py            # writes examples/data/{legacy,new}.csv
    decision-diff compare examples/data/legacy.csv examples/data/new.csv \
        --key quote_id --decision price_band --decision min_charge_applied:flag \
        --decision needs_approval:flag --decision total_price:amount:0.005 \
        --sum total_price
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

MIN_CHARGE = 75.00
APPROVAL_LIMIT = 1_000.00
BANDS = [0, 150, 500, 1_500, np.inf]


def price(base: pd.DataFrame, fuel_rate: float, min_before_fuel: bool = False) -> pd.DataFrame:
    """Legacy rule: the minimum charge applies to the price after the fuel surcharge.
    With ``min_before_fuel`` the test uses the price before it (the migration fault)."""
    pre_fuel = base.units * base.unit_rate
    raw = pre_fuel * (1 + fuel_rate)
    below = (pre_fuel if min_before_fuel else raw) < MIN_CHARGE
    total = raw.where(~below, MIN_CHARGE).round(2)
    return pd.DataFrame({
        "quote_id": base.quote_id,
        "market": base.market,
        "week": base.week,
        "pre_min_price": raw.round(2),
        "total_price": total,
        "min_charge_applied": below,
        "needs_approval": total > APPROVAL_LIMIT,
        "price_band": pd.cut(total, BANDS, labels=["A", "B", "C", "D"], right=False).astype(str),
    })


def main(out: Path = Path(__file__).parent / "data") -> None:
    rng = np.random.default_rng(7)
    n = 5_000
    base = pd.DataFrame({
        "quote_id": [f"SYN-{i:05d}" for i in range(n)],
        "market": rng.choice([f"M{i:02d}" for i in range(1, 9)], n),
        "week": rng.integers(1, 27, n),
        "units": rng.integers(1, 12, n),
        "unit_rate": rng.lognormal(3.2, 0.6, n).round(2),
    })
    legacy = price(base, fuel_rate=0.0475)
    # the migrated model tests the minimum charge before adding the fuel surcharge
    new = price(base, fuel_rate=0.0475, min_before_fuel=True)
    out.mkdir(parents=True, exist_ok=True)
    legacy.to_csv(out / "legacy.csv", index=False)
    new.to_csv(out / "new.csv", index=False)
    print(f"wrote {out / 'legacy.csv'} and {out / 'new.csv'} ({n:,} quotes each)")


if __name__ == "__main__":
    main()
