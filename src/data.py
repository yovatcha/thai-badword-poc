"""Dataset loading and stratified splitting (shared by train + evaluate)."""
from __future__ import annotations

from pathlib import Path
from typing import Tuple

import pandas as pd
from sklearn.model_selection import train_test_split

from src import config


def load_dataset(path: Path | None = None) -> pd.DataFrame:
    path = path or config.DATASET_PATH
    df = pd.read_csv(path)
    if not {"text", "label"} <= set(df.columns):
        raise ValueError(f"{path} must have 'text' and 'label' columns")
    df = df.dropna(subset=["text", "label"]).copy()
    df["text"] = df["text"].astype(str).str.strip()
    df["label"] = df["label"].astype(int)
    df = df[df["text"] != ""].drop_duplicates(subset="text").reset_index(drop=True)
    return df


def split_dataset(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """80/20 stratified split with a fixed seed so train and evaluate agree."""
    train_df, test_df = train_test_split(
        df,
        test_size=config.TEST_SIZE,
        random_state=config.RANDOM_STATE,
        stratify=df["label"],
    )
    return train_df.reset_index(drop=True), test_df.reset_index(drop=True)
