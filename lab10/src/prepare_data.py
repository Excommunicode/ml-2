"""Download and prepare the Russian toxicity dataset used in Lab 10.

Source: https://huggingface.co/datasets/Mnwa/russian-toxic (parquet mirror of the
Kaggle "Russian Language Toxic Comments" corpus, ~278k VK comments).

In the source file ``label == 0`` marks a toxic comment and ``label == 1`` a clean one
(verified by inspection: profanity/slurs always carry 0).  We flip it so that the
task reads naturally: ``toxic = 1`` is the positive class we want to detect.

The script writes two stratified, de-duplicated CSVs so that the notebook does not
depend on the network:

    data/ru_toxic_train.csv   ~48,000 rows
    data/ru_toxic_test.csv    ~16,000 rows

Usage:
    python src/prepare_data.py
"""

from __future__ import annotations

import io
import socket
import urllib.request
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
BASE = "https://huggingface.co/datasets/Mnwa/russian-toxic/resolve/main/data/"

N_TRAIN = 48_000
N_TEST = 16_000
SEED = 42


def _fetch(name: str) -> pd.DataFrame:
    url = BASE + name
    print(f"downloading {url} ...", flush=True)
    req = urllib.request.Request(url, headers={"User-Agent": "lab10/1.0"})
    with urllib.request.urlopen(req) as response:
        payload = response.read()
    print(f"  {len(payload) / 1e6:.1f} MB")
    return pd.read_parquet(io.BytesIO(payload))


def _clean_frame(df: pd.DataFrame) -> pd.DataFrame:
    df = df.rename(columns={"text": "text", "label": "toxic"})
    # source convention: 0 = toxic, 1 = clean
    df["toxic"] = (df["toxic"] == 0).astype("int8")
    df["text"] = (
        df["text"].astype(str).str.replace("\x00", " ", regex=False).str.strip()
    )
    df = df[df["text"].str.len() > 0]
    before = len(df)
    df = df.drop_duplicates(subset="text", keep="first")
    print(f"  dropped {before - len(df):,} duplicate/empty rows -> {len(df):,}")
    return df[["text", "toxic"]]


def _sample(df: pd.DataFrame, n: int, seed: int) -> pd.DataFrame:
    """Stratified subsample of ``n`` rows (class proportions preserved)."""
    if len(df) <= n:
        return df.sample(frac=1.0, random_state=seed).reset_index(drop=True)
    parts = [
        part.sample(n=int(round(n * len(part) / len(df))), random_state=seed)
        for _, part in df.groupby("toxic")
    ]
    return (
        pd.concat(parts, ignore_index=True)
        .sample(frac=1.0, random_state=seed)
        .reset_index(drop=True)
    )


def main() -> int:
    socket.setdefaulttimeout(120)
    DATA.mkdir(parents=True, exist_ok=True)

    print("== train split ==")
    train = _clean_frame(_fetch("train-00000-of-00001.parquet"))
    print("== test split ==")
    test = _clean_frame(_fetch("test-00000-of-00001.parquet"))

    # keep the official test split disjoint from train on text
    test = test[~test["text"].isin(set(train["text"]))].reset_index(drop=True)

    train = _sample(train, N_TRAIN, SEED)
    test = _sample(test, N_TEST, SEED + 1)

    for name, frame in (("ru_toxic_train.csv", train), ("ru_toxic_test.csv", test)):
        path = DATA / name
        frame.to_csv(path, index=False)
        rate = frame["toxic"].mean()
        print(
            f"{path.relative_to(ROOT)}: {len(frame):,} rows | toxic rate {rate:.3f} | "
            f"median chars {frame['text'].str.len().median():.0f}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
