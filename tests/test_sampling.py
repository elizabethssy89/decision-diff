import numpy as np
import pandas as pd
import pytest

from decision_diff import block_random_sample, boundary_sample, random_sample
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


def test_block_random_takes_distinct_blocks_first():
    out = block_random_sample(table(), 3, ["block"], seed=4)
    assert sorted(out.block) == ["a", "b", "c"]
    assert list(out.columns) == list(table().columns)


def test_block_random_rounds_and_seed():
    t = table()
    out = block_random_sample(t, 5, ["block"], seed=2)
    assert len(out) == 5 and out.id.is_unique
    assert set(out.block) == {"a", "b", "c"}
    assert out.id.tolist() == block_random_sample(t, 5, ["block"], seed=2).id.tolist()
    assert len(block_random_sample(t, 50, ["block"])) == len(t)


def test_block_random_choice_of_blocks_is_uniform():
    t = pd.DataFrame({"id": range(40), "block": [i // 4 for i in range(40)]})
    counts = pd.Series(0, index=range(10))
    for s in range(2000):
        counts[block_random_sample(t, 3, ["block"], seed=s).block.unique()] += 1
    assert (counts / 2000).between(0.25, 0.35).all()      # 3 of 10 blocks: 0.30 each


def test_block_random_needs_blocks():
    with pytest.raises(ValueError):
        block_random_sample(table(), 2, [])
    with pytest.raises(KeyError):
        block_random_sample(table(), 2, ["region"])
