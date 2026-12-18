"""decision-diff: check that a data migration keeps business decisions.

Row counts and column totals can reconcile while prices cross a threshold, approval
flags flip, or a minimum charge starts or stops applying. This package compares the
decisions themselves, sizes a quote-level sample, and tells you whether a targeted
sample is worth building at all.
"""
from decision_diff.budget import (
    detection_probability,
    expected_gain,
    optimal_random_sample,
    required_advantage,
    sample_size_for_detection,
)
from decision_diff.compare import CompareResult, Decision, compare
from decision_diff.reconcile import ReconcileResult, reconcile
from decision_diff.sampling import block_random_sample, boundary_sample, random_sample

__version__ = "0.2.0"

__all__ = [
    "CompareResult",
    "Decision",
    "ReconcileResult",
    "block_random_sample",
    "boundary_sample",
    "compare",
    "detection_probability",
    "expected_gain",
    "optimal_random_sample",
    "random_sample",
    "reconcile",
    "required_advantage",
    "sample_size_for_detection",
]
