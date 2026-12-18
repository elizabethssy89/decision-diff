import subprocess
import sys
from pathlib import Path

import pandas as pd

from decision_diff.cli import main

ROOT = Path(__file__).resolve().parents[1]


def example(tmp_path):
    subprocess.run([sys.executable, str(ROOT / "examples" / "make_example.py")], check=True,
                   cwd=tmp_path, capture_output=True)
    return ROOT / "examples" / "data"


def test_compare_example_reconciles_but_decisions_change(tmp_path, capsys):
    data = example(tmp_path)
    code = main(["compare", str(data / "legacy.csv"), str(data / "new.csv"),
                 "--key", "quote_id", "--decision", "price_band",
                 "--decision", "min_charge_applied:flag",
                 "--decision", "total_price:amount:0.005",
                 "--sum", "total_price", "--fail-on-change",
                 "--out", str(tmp_path / "changes.csv")])
    out = capsys.readouterr().out
    assert code == 1
    assert "Reconciliation passed, but decisions changed" in out
    assert (tmp_path / "changes.csv").exists()


def test_calculators(capsys):
    assert main(["sample-size", "--records", "6000", "--affected", "120"]) == 0
    assert main(["threshold", "--coverage", "0.765"]) == 0
    assert main(["optimal", "--incidence", "0.01", "--decisions", "60",
                 "--loss-ratio", "10", "--coverage", "0.8"]) == 0
    out = capsys.readouterr().out
    assert "0.085" in out


def test_bad_input_returns_2(tmp_path, capsys):
    p = tmp_path / "t.csv"
    p.write_text("id,c\n1,a\n1,b\n")
    assert main(["compare", str(p), str(p), "--key", "id", "--decision", "c"]) == 2


def test_sample_with_block_only_is_block_random(tmp_path):
    src = tmp_path / "t.csv"
    pd.DataFrame({"id": range(12), "market": list("aaaabbbbcccc")}).to_csv(src, index=False)
    out = tmp_path / "s.csv"
    assert main(["sample", str(src), "--n", "3", "--block", "market", "--seed", "1",
                 "--out", str(out)]) == 0
    assert sorted(pd.read_csv(out).market) == ["a", "b", "c"]
