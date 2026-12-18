"""How many records to check, and whether a targeted sample can pay.

All functions are closed-form or exact; none needs data beyond the counts you pass.

Notation:
    N    records in the output (quotes, invoices, policies ...);
    k    records the fault affects (any output differs, so inspecting one reveals the
         fault), p = k / N;
    D    records whose decision the fault changes (D <= k);
    B    records inspected;
    pi   share of faults that the existing check (reconciliation) already catches;
    lam  cost of one undetected decision change, in units of the cost of inspecting one
         record (if an inspection costs $2 and a wrong decision $500, lam = 250).
"""
from __future__ import annotations

import math
from dataclasses import dataclass


def _log_comb(n: int, r: int) -> float:
    return math.lgamma(n + 1) - math.lgamma(r + 1) - math.lgamma(n - r + 1)


def _check_counts(n_total: int, n_affected: int, sample_size: int) -> None:
    if n_total < 0 or not 0 <= n_affected <= n_total or not 0 <= sample_size <= n_total:
        raise ValueError("need 0 <= n_affected <= n_total and 0 <= sample_size <= n_total")


def detection_probability(n_total: int, n_affected: int, sample_size: int) -> float:
    """P(a random sample of ``sample_size`` records, drawn without replacement, contains
    at least one of the ``n_affected`` changed records). Exact hypergeometric."""
    _check_counts(n_total, n_affected, sample_size)
    if n_affected == 0 or sample_size == 0:
        return 0.0
    if sample_size > n_total - n_affected:
        return 1.0
    log_miss = _log_comb(n_total - n_affected, sample_size) - _log_comb(n_total, sample_size)
    return 1.0 - math.exp(log_miss)


def sample_size_for_detection(n_total: int, n_affected: int, confidence: float = 0.95) -> int:
    """Smallest random sample that contains a changed record with probability at least
    ``confidence``. For small incidence p this is close to ln(1 - confidence) / ln(1 - p),
    about 3 / p at 95%."""
    if not 0 < confidence < 1:
        raise ValueError("confidence must be in (0, 1)")
    if n_affected <= 0:
        raise ValueError("n_affected must be positive: a fault that changes nothing "
                         "cannot be found")
    lo, hi = 0, n_total
    while lo < hi:
        mid = (lo + hi) // 2
        if detection_probability(n_total, n_affected, mid) >= confidence:
            hi = mid
        else:
            lo = mid + 1
    return lo


@dataclass(frozen=True)
class SampleAdvice:
    """Result of :func:`optimal_random_sample`.

    sample_size:   the cost-minimising number of random records, B*;
    pays:          whether any sampling pays for this class of faults;
    value_index:   lam (1 - pi) D (-ln(1 - p)); sampling pays only if it exceeds 1;
    detection:     probability that B* random records catch such a fault, (1 - p)^B* missed.
    """

    sample_size: int
    pays: bool
    value_index: float
    detection: float


def optimal_random_sample(
    incidence: float,
    decisions_changed: float,
    loss_ratio: float,
    coverage: float = 0.0,
    n_total: int | None = None,
) -> SampleAdvice:
    """Cost-minimising random sample size for one class of faults.

    Minimises J(B) = B + lam (1 - pi) D (1 - p)^B, the inspection cost plus the expected
    loss from a fault the existing check misses (probability 1 - pi) and the sample
    misses (about (1 - p)^B). The minimum is

        B* = ln[lam (1 - pi) D (-ln(1 - p))] / (-ln(1 - p)),

    and B* = 0 when the bracket is at most 1. The first inspected record catches the
    fault with probability k / N, and each further record adds no more than the one
    before, so sampling for a class pays at all only if

        lam (1 - pi) D k / N > 1.

    The returned ``value_index`` is lam (1 - pi) D (-ln(1 - p)), the same quantity with
    -ln(1 - p) in place of p. The value of hunting a fault class grows with the product
    of the decisions it changes (the loss) and the share of records it affects (the
    chance of finding it). Only when every affected record also changes a decision
    (D = k = N p) does this become lam (1 - pi) N p^2 > 1.

    incidence:          p = k / N, the share of records the fault affects in any output
                        (0 < p < 1); not the share whose decision changes;
    decisions_changed:  D, the records whose decision it changes;
    loss_ratio:         lam (see the module docstring);
    coverage:           pi, the probability that the existing check catches it;
    n_total:            if given, B* is capped at N.
    """
    if not 0 < incidence < 1:
        raise ValueError("incidence must be in (0, 1)")
    if decisions_changed < 0 or loss_ratio < 0 or not 0 <= coverage <= 1:
        raise ValueError("need decisions_changed >= 0, loss_ratio >= 0, 0 <= coverage <= 1")
    rate = -math.log1p(-incidence)
    index = loss_ratio * (1 - coverage) * decisions_changed * rate
    if index <= 1:
        return SampleAdvice(0, False, index, 0.0)
    b = math.log(index) / rate
    if n_total is not None:
        b = min(b, n_total)
    # J is convex, so the best integer is one of the two neighbours of the real optimum
    def cost(n: int) -> float:
        return n + loss_ratio * (1 - coverage) * decisions_changed * (1 - incidence) ** n
    lo = math.floor(b)
    best = min((n for n in (lo, lo + 1) if n_total is None or n <= n_total), key=cost)
    return SampleAdvice(int(best), best > 0, index, 1 - (1 - incidence) ** best)


def required_advantage(gain: float, coverage: float) -> float:
    """Advantage over a random sample of the same size, on the faults the existing check
    misses, that a targeted sample needs for an overall gain of ``gain``.

    Once the existing check is in place, a second check adds only on the faults the first
    misses:  E[gain] = (1 - pi) * E[advantage | first check misses].  So a gain of delta
    needs an advantage of delta / (1 - pi). With pi = 0.8, a 2-point gain needs a 10-point
    advantage where the first check is blind. Compute this before building a risk score.
    """
    if not 0 <= coverage < 1:
        raise ValueError("coverage must be in [0, 1)")
    return gain / (1 - coverage)


def expected_gain(advantage: float, coverage: float) -> float:
    """Overall gain from a targeted sample's ``advantage`` over random selection on the
    faults the existing check misses: (1 - pi) * advantage. Inverse of
    :func:`required_advantage`."""
    if not 0 <= coverage <= 1:
        raise ValueError("coverage must be in [0, 1]")
    return (1 - coverage) * advantage
