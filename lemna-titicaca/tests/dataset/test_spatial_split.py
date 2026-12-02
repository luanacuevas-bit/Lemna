"""Tests críticos de partición anti-fuga por bloques espaciales y fechas reservadas."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from lemna.dataset.spatial_split import build_split, load_split, save_split


def test_build_split_has_zero_block_or_date_leakage(
    synthetic_pixels_df: pd.DataFrame,
    tmp_path: Path,
):
    split_df, spatial_split = build_split(
        synthetic_pixels_df,
        block_size_m=1000.0,
        holdout_test_dates=["2026-06-20"],
        random_seed=42,
    )

    # 1. Toda la fecha reservada va exclusivamente a test
    assert set(split_df.loc[split_df["date"] == "2026-06-20", "split"]) == {"test"}

    # 2. En las demás fechas, ningún block_id se repite entre train, val y test
    non_holdout = split_df[split_df["date"] != "2026-06-20"]
    train_blocks = set(non_holdout.loc[non_holdout["split"] == "train", "block_id"])
    val_blocks = set(non_holdout.loc[non_holdout["split"] == "val", "block_id"])
    test_blocks = set(non_holdout.loc[non_holdout["split"] == "test", "block_id"])
    assert train_blocks.isdisjoint(val_blocks)
    assert train_blocks.isdisjoint(test_blocks)
    assert val_blocks.isdisjoint(test_blocks)

    # 3. Persistencia y recarga de split.json con split_hash idéntico
    split_path = save_split(spatial_split, tmp_path / "split.json")
    reloaded = load_split(split_path)
    assert reloaded.split_hash == spatial_split.split_hash

    train_df, test_df = reloaded.apply(split_df)
    assert "2026-06-20" not in set(train_df["date"])
    assert "2026-06-20" in set(test_df["date"])
