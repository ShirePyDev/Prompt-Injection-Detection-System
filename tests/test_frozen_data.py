"""Check the frozen PIDS-Bench v3 files against FREEZE_MANIFEST.txt.

These tests read the data only. They fail if a frozen file is changed,
renamed or removed.
"""
import hashlib
import re
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "pids_bench_v3"

FILES = {
    "train": DATA / "train.csv",
    "val": DATA / "val.csv",
    "test": DATA / "test.csv",
    "hard_benign_test": DATA / "eval_subsets" / "hard_benign_test.csv",
    "balanced_subtype_test": DATA / "eval_subsets" / "balanced_subtype_test.csv",
    "obfuscated_attacks": DATA / "eval_subsets" / "obfuscated_attacks.csv",
    "domain_ood": DATA / "ood" / "domain_ood.csv",
    "structural_ood": DATA / "ood" / "structural_ood.csv",
    "hard_negative_train": DATA / "hard_negative_train.csv",
    "hard_negative_val": DATA / "hard_negative_val.csv",
}

ROW = re.compile(r"^(\w+)\s+(\d+)\s+(\d+)\s+(\d+)\s+([0-9a-f]{64})$")


def _manifest():
    rows = {}
    for line in (DATA / "FREEZE_MANIFEST.txt").read_text().splitlines():
        m = ROW.match(line.strip())
        if m and m.group(1) in FILES:
            name, n, benign, inj, sha = m.groups()
            rows[name] = (int(n), int(benign), int(inj), sha)
    return rows


MANIFEST = _manifest()


def test_manifest_lists_every_split():
    assert set(MANIFEST) == set(FILES)


@pytest.mark.parametrize("name", sorted(FILES))
def test_checksum(name):
    digest = hashlib.sha256(FILES[name].read_bytes()).hexdigest()
    assert digest == MANIFEST[name][3]


@pytest.mark.parametrize("name", sorted(FILES))
def test_row_and_label_counts(name):
    df = pd.read_csv(FILES[name])
    n, benign, inj, _ = MANIFEST[name]
    assert len(df) == n
    assert int((df["label"] == 0).sum()) == benign
    assert int((df["label"] == 1).sum()) == inj


def test_main_splits_total():
    main = [k for k in FILES if not k.startswith("hard_negative")]
    assert sum(MANIFEST[k][0] for k in main) == 43172


def test_withheld_lmsys_rows():
    df = pd.read_csv(FILES["hard_benign_test"])
    empty = df["text"].isna() | (df["text"].astype(str).str.strip() == "")
    assert int(empty.sum()) == 664
    assert set(df.loc[empty, "source"]) <= {"lmsys", "lmsys_ai_adjacent"}
