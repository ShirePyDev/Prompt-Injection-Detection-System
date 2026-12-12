"""Load hard_benign_test.csv without scoring withheld text.

In the public release, 664 LMSYS rows of hard_benign_test.csv have an empty
`text` field because the LMSYS-Chat-1M license does not allow redistribution
(see DATA_LICENSES.md). Read with pandas and cast to str, these rows become
the string "nan" and are scored like real prompts, which gives a false
positive rate that is not comparable with the paper.

load_hard_benign() drops rows without text and warns with the count. After
`data_builder/rebuild_restricted.py` has restored the text, no row is dropped
and the result is the full 1,472-row set.
"""
from __future__ import annotations

import warnings
from pathlib import Path

import pandas as pd


def load_hard_benign(path: str | Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    empty = df["text"].isna() | (df["text"].astype(str).str.strip() == "")
    n_empty = int(empty.sum())
    if n_empty:
        warnings.warn(
            f"{Path(path).name}: {n_empty} of {len(df)} rows have no text "
            "(withheld LMSYS rows) and are skipped. Hard-benign FPR is "
            f"computed on {len(df) - n_empty} rows and is not comparable "
            "with the paper. Run data_builder/rebuild_restricted.py to "
            "restore the full set.",
            UserWarning,
            stacklevel=2,
        )
        df = df.loc[~empty].reset_index(drop=True)
    df["text"] = df["text"].astype(str)
    return df
