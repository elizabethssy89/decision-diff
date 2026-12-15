import numpy as np
import pandas as pd
import pytest

from decision_diff import boundary_sample, random_sample
from decision_diff.sampling import boundary_distance


def table():
    return pd.DataFrame({
        "id": range(8),
        "block": ["a", "a", "a", "a", "b", "b", "c", "c"],
        "price": [74.0, 76.0, 200.0, 75.05, 300.0, 90.0, 74.9, 500.0],
        "margin": [0.5, 0.5, 0.101, 0.5, 0.5, 0.5, 0.5, np.nan],
    })


def test_distance_relative_to_threshold():
    d = boundary_distance(table(), {"price": [75.0], "margin": [0.10]})
    assert d.distance[3] == pytest.approx(0.05 / 75)
    assert d.nearest[2] == "margin"
    assert d.distance[2] == pytest.approx(0.01)


def test_closest_first_without_blocks():
    out = boundary_sample(table(), 3, {"price": [75.0]}, seed=1)
    assert out.id.tolist() == [3, 6, 0]


def test_blocks_are_visited_before_any_repeats():
    out = boundary_sample(table(), 3, {"price": [75.0]}, blocks=["block"], seed=1)
    assert sorted(out.block) == ["a", "b", "c"]


def test_unknown_column():
    with pytest.raises(KeyError):
        boundary_sample(table(), 2, {"cost": [1.0]})


def test_random_sample_size_and_seed():
    t = table()
    assert len(random_sample(t, 5, seed=3)) == 5
    assert random_sample(t, 5, seed=3).id.tolist() == random_sample(t, 5, seed=3).id.tolist()
    assert len(random_sample(t, 50)) == len(t)
