import pandas as pd
import pytest

from decision_diff import Decision, compare, reconcile


def frames():
    legacy = pd.DataFrame({
        "id": ["SYN-1", "SYN-2", "SYN-3", "SYN-4"],
        "band": ["A", "B", "B", None],
        "approve": [True, False, False, True],
        "price": [10.00, 20.00, 30.00, None],
    })
    new = pd.DataFrame({
        "id": ["SYN-1", "SYN-2", "SYN-3", "SYN-5"],
        "band": ["A", "C", "B", "A"],
        "approve": ["Y", "Y", "N", "N"],
        "price": [10.004, 20.00, 30.02, 1.0],
    })
    return legacy, new


def test_changes_by_kind_and_keys():
    legacy, new = frames()
    res = compare(legacy, new, key="id", decisions=[
        "band", Decision("approve", "flag"), Decision("price", "amount", tolerance=0.005)])
    s = res.summary.set_index("decision").changed
    assert s.to_dict() == {"band": 1, "approve": 1, "price": 1}
    assert res.n_compared == 3
    assert res.changed_records == 2
    assert res.missing_keys.id.tolist() == ["SYN-4"]
    assert res.extra_keys.id.tolist() == ["SYN-5"]
    assert not res.consistent
    row = res.changes[res.changes.decision == "price"].iloc[0]
    assert (row.id, row.legacy, row.new) == ("SYN-3", 30.0, 30.02)


def test_identical_tables_are_consistent():
    legacy, _ = frames()
    res = compare(legacy, legacy.copy(), key="id", decisions=["band", "price"])
    assert res.consistent and res.changes.empty
    assert "Consistent." in res.to_markdown()


def test_tolerance_is_not_defeated_by_float_error():
    a = pd.DataFrame({"id": [1], "p": [0.30]})
    b = pd.DataFrame({"id": [1], "p": [0.31]})
    assert compare(a, b, "id", [Decision("p", "amount", 0.01)]).consistent
    assert not compare(a, b, "id", [Decision("p", "amount", 0.0)]).consistent


def test_missing_value_against_value_is_a_change():
    a = pd.DataFrame({"id": [1, 2], "p": [None, None], "c": [None, "x"]})
    b = pd.DataFrame({"id": [1, 2], "p": [None, 1.0], "c": [None, None]})
    res = compare(a, b, "id", [Decision("p", "amount"), "c"])
    assert res.summary.set_index("decision").changed.to_dict() == {"p": 1, "c": 1}


def test_renamed_columns_and_composite_key():
    a = pd.DataFrame({"k1": [1, 1], "k2": ["x", "y"], "flag_old": [1, 0]})
    b = pd.DataFrame({"k1": [1, 1], "k2": ["x", "y"], "flag_new": [True, True]})
    d = Decision("flag", "flag", legacy_column="flag_old", new_column="flag_new")
    res = compare(a, b, ["k1", "k2"], [d])
    assert res.changes[["k1", "k2"]].values.tolist() == [[1, "y"]]


def test_duplicate_keys_are_refused():
    a = pd.DataFrame({"id": [1, 1], "c": ["a", "b"]})
    with pytest.raises(ValueError, match="duplicate key"):
        compare(a, a, "id", ["c"])


def test_bad_flag_value_is_refused():
    a = pd.DataFrame({"id": [1], "f": ["maybe"]})
    with pytest.raises(ValueError, match="flag"):
        compare(a, a, "id", [Decision("f", "flag")])


def test_bad_kind():
    with pytest.raises(ValueError):
        Decision("x", "number")


def test_reconcile_passes_while_decisions_change():
    legacy, new = frames()
    legacy, new = legacy.iloc[:3], new.iloc[:3]
    rec = reconcile(legacy, new, "id", sum_columns=["price"], rel_tolerance=0.001)
    assert rec.passed
    res = compare(legacy, new, "id", ["band"])
    assert not res.consistent


def test_reconcile_flags_total_outside_tolerance():
    a = pd.DataFrame({"id": [1, 2], "v": [100.0, 100.0]})
    b = pd.DataFrame({"id": [1, 2], "v": [100.0, 101.0]})
    rec = reconcile(a, b, "id", sum_columns=["v"], rel_tolerance=0.001)
    assert not rec.passed
    assert reconcile(a, b, "id", sum_columns=["v"], rel_tolerance=0.01).passed
