"""Rows with withheld LMSYS text must not be scored as if they were text."""
from pathlib import Path

import pandas as pd
import pytest

from src.hard_benign import load_hard_benign

ROOT = Path(__file__).resolve().parents[1]
HB = ROOT / "data" / "pids_bench_v3" / "eval_subsets" / "hard_benign_test.csv"


def test_drops_empty_rows_and_warns(tmp_path):
    p = tmp_path / "hb.csv"
    pd.DataFrame({"text": ["hello", "", "   ", None, "world"],
                  "label": [0] * 5}).to_csv(p, index=False)
    with pytest.warns(UserWarning, match="3 of 5"):
        df = load_hard_benign(p)
    assert df["text"].tolist() == ["hello", "world"]
    assert df.index.tolist() == [0, 1]


def test_full_file_is_unchanged(tmp_path, recwarn):
    p = tmp_path / "hb.csv"
    src = pd.DataFrame({"text": ["a", "b"], "label": [0, 0]})
    src.to_csv(p, index=False)
    df = load_hard_benign(p)
    assert df["text"].tolist() == ["a", "b"]
    assert len(recwarn) == 0


def test_public_release_keeps_808_rows():
    with pytest.warns(UserWarning, match="664 of 1472"):
        df = load_hard_benign(HB)
    assert len(df) == 808


def test_rule_based_scores_only_rows_with_text():
    from src.baselines import rule_based
    with pytest.warns(UserWarning):
        res = rule_based._evaluate_hard_benign(HB)
    assert res["n"] == 808
