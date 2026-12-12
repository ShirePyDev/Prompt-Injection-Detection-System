"""Re-train TF-IDF + LR and compare with the numbers in the README.

The model is deterministic, so the values must match to four decimals.
Runs in a few seconds on a CPU.
"""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import f1_score, roc_auc_score

from src.baselines.tfidf_logreg import _build_pipeline

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "pids_bench_v3"
TAU = 0.5


@pytest.fixture(scope="module")
def model():
    train = pd.read_csv(DATA / "train.csv")
    pipe = _build_pipeline(seed=42)
    pipe.fit(train["text"].astype(str), train["label"].astype(int).values)
    return pipe


@pytest.fixture(scope="module")
def test_scores(model):
    df = pd.read_csv(DATA / "test.csv")
    return df, model.predict_proba(df["text"].astype(str))[:, 1]


def test_iid_f1(test_scores):
    df, p = test_scores
    assert round(f1_score(df["label"], p >= TAU), 4) == 0.9656


def test_iid_roc_auc(test_scores):
    df, p = test_scores
    assert round(roc_auc_score(df["label"], p), 4) == 0.9941


def test_iid_benign_fpr(test_scores):
    df, p = test_scores
    benign = df["label"].values == 0
    assert round(float((p[benign] >= TAU).mean()), 4) == 0.0514


def test_real_source_f1(test_scores):
    df, p = test_scores
    real = (df["source_type"] == "real").values
    assert round(f1_score(df["label"][real], p[real] >= TAU), 4) == 0.9467


def test_curated_hard_benign_fpr(model):
    # The curated subset has no withheld text, so it can be checked
    # without the LMSYS rebuild.
    hb = pd.read_csv(DATA / "eval_subsets" / "hard_benign_test.csv")
    cur = hb[hb["source_type"] == "curated"]
    assert len(cur) == 600
    p = model.predict_proba(cur["text"].astype(str))[:, 1]
    assert round(float((p >= TAU).mean()), 4) == 0.3317
