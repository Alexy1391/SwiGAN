"""Tests of the year-based splits and of the export of the selected checkpoint.

``dataset.split_years`` cuts the train/val/test files into train / val / test along calendar
years rather than along the file boundaries. The files here deliberately break at other years
than the splits, so the tests pin that each split holds exactly its years whatever the files
hold, that the context carried into a split comes from the split before it and is never scored,
that the standardization statistics only see the training years, and that ``best.ckpt`` is the
checkpoint ModelCheckpoint ranked first.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
from lightning.pytorch.callbacks import ModelCheckpoint
from omegaconf import OmegaConf

from swigan.train import (
    BEST_CHECKPOINT_NAME,
    BEST_CHECKPOINT_SUMMARY,
    build_splits,
    export_best_checkpoint,
    parse_split_years,
)

HEIGHT, WIDTH, INPUT_STEPS = 2, 3, 8
SPLIT_YEARS = {
    "train": [None, 2021],
    "val": [2022, 2023],
    "test": [2024, 2025],
}
# Files that break one year off the splits: the year cut, not the file, must decide.
SHIPPED = {"train": (2014, 2020), "val": (2021, 2023), "test": (2024, 2025)}


def _frame(first_year: int, last_year: int) -> pd.DataFrame:
    """One row per cell and month. The target is the calendar year, so a split's years can be
    read back from its targets; the covariate is the month."""
    rows = []
    for year in range(first_year, last_year + 1):
        for month in range(1, 13):
            for y in range(HEIGHT):
                for x in range(WIDTH):
                    rows.append(
                        {
                            "x": float(x),
                            "y": float(y),
                            "year": float(year),
                            "month": float(month),
                            "scenario": 1.0,
                            "feat": float(month),
                            "swi_u": float(year),
                        }
                    )
    return pd.DataFrame(rows)


def _configs(tmp_path: Path, split_years: dict | None) -> tuple:
    paths = {}
    for name, (first, last) in SHIPPED.items():
        paths[name] = tmp_path / f"data_{name}.csv"
        _frame(first, last).to_csv(paths[name], index=False)
    dataset_cfg = OmegaConf.create(
        {
            "filepath": str(paths["train"]),
            "val_filepath": str(paths["val"]),
            "test_filepath": str(paths["test"]),
            "split_years": split_years,
            "carry_context_across_splits": True,
            "fill_missing_pixels": True,
            "input_columns": ["feat"],
            "target_column": "swi_u",
            "map_dimensions": f"({HEIGHT}, {WIDTH})",
            "x_dim_column": None,
            "y_dim_column": None,
        }
    )
    train_cfg = OmegaConf.create({"input_steps": INPUT_STEPS})
    return dataset_cfg, train_cfg


def _target_years(dataset, statistics) -> np.ndarray:
    """The calendar year of every scored sample, undoing the standardization."""
    standardized = np.stack([dataset[i]["target_maps"].numpy() for i in range(len(dataset))])
    mean = statistics["targets_mean"].reshape(-1)
    raw = standardized * statistics["targets_std"].reshape(-1) + mean
    return np.round(raw[:, 0, 0, 0]).astype(int)


def test_split_years_cut_the_record_into_contiguous_splits(tmp_path: Path) -> None:
    splits, statistics, _, _ = build_splits(*_configs(tmp_path, SPLIT_YEARS))

    assert set(splits) == {"train", "val", "test"}
    for name, (first, last) in SPLIT_YEARS.items():
        years = _target_years(splits[name], statistics)
        first = 2014 if first is None else first
        if name == "train":
            # The first INPUT_STEPS months of the record are history only.
            assert len(splits[name]) == (last - first + 1) * 12 - INPUT_STEPS
        else:
            # The carried context buys every later split all of its months.
            assert len(splits[name]) == (last - first + 1) * 12
        assert years.min() == first and years.max() == last, name


def test_carried_context_is_the_previous_split_and_is_never_scored(tmp_path: Path) -> None:
    splits, statistics, _, _ = build_splits(*_configs(tmp_path, SPLIT_YEARS))
    mean = statistics["targets_mean"].reshape(-1)
    std = statistics["targets_std"].reshape(-1)
    for name, previous_last in (("val", 2021), ("test", 2023)):
        first = splits[name][0]
        history = first["input_maps"][-INPUT_STEPS:].numpy() * std + mean
        # The eight months before the split's first target: May-December of the year before.
        assert np.allclose(history[:, 0, 0], previous_last), name
        assert round(float(first["target_maps"][0, 0, 0] * std[0] + mean[0])) == previous_last + 1


def test_statistics_only_see_the_training_years(tmp_path: Path) -> None:
    _, statistics, _, _ = build_splits(*_configs(tmp_path, SPLIT_YEARS))
    # Targets are the year, every year weighted by its 12 months: the mean of 2014..2021,
    # although the training file stops in 2020 and the validation file holds 2021.
    assert float(statistics["targets_mean"].reshape(-1)[0]) == pytest.approx(2017.5)


def test_without_split_years_the_files_are_used_as_shipped(tmp_path: Path) -> None:
    splits, statistics, _, _ = build_splits(*_configs(tmp_path, None))
    assert set(splits) == {"train", "val", "test"}
    assert _target_years(splits["val"], statistics).min() == SHIPPED["val"][0]
    assert _target_years(splits["test"], statistics).min() == 2024


@pytest.mark.parametrize(
    "split_years, message",
    [
        ({**SPLIT_YEARS, "val": [2023, 2023]}, "contiguous"),
        ({**SPLIT_YEARS, "calibration": [2026, 2027]}, "exactly"),
        ({"val": [2022, 2023], "train": [None, 2021], "test": [2024, 2025]}, "exactly"),
        ({**SPLIT_YEARS, "val": [None, 2023]}, "open start"),
        ({**SPLIT_YEARS, "val": [2022, None]}, "open end"),
        ({**SPLIT_YEARS, "val": [2023, 2022]}, "starts after"),
    ],
)
def test_invalid_split_years_are_refused(split_years: dict, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        parse_split_years(OmegaConf.create(split_years))


def test_best_checkpoint_is_the_top_ranked_one(tmp_path: Path) -> None:
    callback = ModelCheckpoint(dirpath=str(tmp_path), monitor="val/rollout_rmse", save_top_k=3)
    scores = {
        "epoch=4-step=50.ckpt": 0.31,
        "epoch=9-step=100.ckpt": 0.27,
        "epoch=14-step=150.ckpt": 0.29,
    }
    for name, score in scores.items():
        torch.save({"epoch": name}, tmp_path / name)
    callback.best_k_models = {str(tmp_path / n): torch.tensor(s) for n, s in scores.items()}
    callback.best_model_path = str(tmp_path / "epoch=9-step=100.ckpt")
    callback.best_model_score = torch.tensor(0.27)

    exported = export_best_checkpoint(callback)

    assert exported == str(tmp_path / BEST_CHECKPOINT_NAME)
    assert torch.load(exported, weights_only=False) == {"epoch": "epoch=9-step=100.ckpt"}
    summary = json.loads((tmp_path / BEST_CHECKPOINT_SUMMARY).read_text())
    assert summary["epoch"] == 9
    assert summary["monitor"] == "val/rollout_rmse"
    assert summary["score"] == pytest.approx(0.27)
    assert list(summary["candidates"]) == [
        "epoch=9-step=100.ckpt",
        "epoch=14-step=150.ckpt",
        "epoch=4-step=50.ckpt",
    ]


def test_no_ranked_checkpoint_exports_nothing(tmp_path: Path) -> None:
    callback = ModelCheckpoint(dirpath=str(tmp_path), monitor="val/rollout_rmse")
    assert export_best_checkpoint(callback) is None
    assert not (tmp_path / BEST_CHECKPOINT_NAME).exists()
