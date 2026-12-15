import math

import pytest

from decision_diff import (
    detection_probability,
    expected_gain,
    optimal_random_sample,
    required_advantage,
    sample_size_for_detection,
)


def test_detection_probability_exact_small_case():
    # N = 4, k = 1, B = 2: P(miss) = C(3,2)/C(4,2) = 3/6
    assert detection_probability(4, 1, 2) == pytest.approx(0.5)
    assert detection_probability(10, 0, 5) == 0.0
    assert detection_probability(10, 3, 0) == 0.0
    assert detection_probability(10, 3, 8) == 1.0


def test_detection_probability_matches_product_form():
    n, k, b = 6000, 30, 50
    miss = math.prod((n - k - i) / (n - i) for i in range(b))
    assert detection_probability(n, k, b) == pytest.approx(1 - miss, rel=1e-10)


def test_sample_size_is_smallest_sufficient():
    n, k = 6000, 120  # p = 2%
    b = sample_size_for_detection(n, k, 0.95)
    assert detection_probability(n, k, b) >= 0.95 > detection_probability(n, k, b - 1)
    assert 140 <= b <= 150  # about 3/p


def test_optimal_sample_closed_form():
    # one fault class: p = 1%, D = 60, lam = 10, pi = 0.8
    p, d, lam, pi = 0.01, 60, 10, 0.8
    r = optimal_random_sample(p, d, lam, pi)
    rate = -math.log1p(-p)
    assert r.value_index == pytest.approx(lam * (1 - pi) * d * rate)
    b_star = math.log(r.value_index) / rate
    assert abs(r.sample_size - b_star) <= 1
    def cost(b):
        return b + lam * (1 - pi) * d * (1 - p) ** b
    assert cost(r.sample_size) <= min(cost(r.sample_size - 1), cost(r.sample_size + 1))
    assert r.pays


def test_optimal_sample_zero_when_not_worth_it():
    r = optimal_random_sample(0.001, 6, loss_ratio=1, coverage=0.8)
    assert r.sample_size == 0 and not r.pays and r.value_index <= 1


def test_optimal_sample_capped():
    r = optimal_random_sample(0.0005, 3, loss_ratio=1e6, n_total=1000)
    assert r.sample_size <= 1000


def test_threshold_and_inverse():
    need = required_advantage(0.02, 0.765)
    assert need == pytest.approx(0.085, abs=1e-3)
    assert expected_gain(need, 0.765) == pytest.approx(0.02)
    with pytest.raises(ValueError):
        required_advantage(0.02, 1.0)
