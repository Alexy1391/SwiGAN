"""Build SIM2 train/val/test parquets from a SIM2 covariate table and the DRIAS splits.

The SIM2 covariates (from ``utils/sim2_to_monthly.py --points ...``) carry no target. The
observed ``swi_u`` is taken from the existing DRIAS splits, which hold the same observed SWI in
rcp_4.5 and rcp_8.5, and the DRIAS covariates are dropped. Each split keeps exactly the
(year, month, x, y) rows of the DRIAS split it comes from, so the SIM2 run trains, validates
and tests on the same cell-months as the DRIAS run.

    python utils/sim2_build_splits.py \
        --covariates Outputs/sim2/Grand_Est/covariates.parquet \
        --splits-dir "Outputs/rcp_8.5/Grand Est" \
        --output-dir Outputs/sim2/Grand_Est
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

KEYS = ["year", "month", "x", "y"]
TARGET = "swi_u"
SPLITS = ("train", "val", "test")


def build_split(cov: pd.DataFrame, split_path: Path) -> pd.DataFrame:
    swi = pd.read_parquet(split_path, columns=KEYS + [TARGET])
    if swi.duplicated(KEYS).any():
        raise ValueError(f"{split_path}: duplicated (year, month, x, y) rows.")
    swi[KEYS] = swi[KEYS].astype("int64")
    out = cov.merge(swi, on=KEYS, how="inner", validate="one_to_one")
    if len(out) != len(swi):
        missing = swi.merge(cov[KEYS], on=KEYS, how="left", indicator=True)
        missing = missing[missing["_merge"] == "left_only"]
        months = sorted(set(zip(missing["year"], missing["month"])))
        raise ValueError(
            f"{split_path.name}: {len(missing)} cell-months missing in SIM2, "
            f"first months {months[:5]}"
        )
    if out[TARGET].isna().any():
        raise ValueError(f"{split_path.name}: NaN in {TARGET}.")
    return out.sort_values(["year", "month", "y", "x"]).reset_index(drop=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--covariates", type=Path, required=True)
    parser.add_argument("--splits-dir", type=Path, required=True,
                        help="Directory holding data_{train,val,test}.parquet with swi_u.")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    cov = pd.read_parquet(args.covariates)
    if TARGET in cov:
        cov = cov.drop(columns=TARGET)
    cov[KEYS] = cov[KEYS].astype("int64")
    if cov.duplicated(KEYS).any():
        raise ValueError("The covariate table has duplicated (year, month, x, y) rows.")
    features = [c for c in cov.columns if c.endswith("Adjust") or "Adjust_" in c]
    if cov[features].isna().any().any():
        raise ValueError("The covariate table has NaN features.")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    for split in SPLITS:
        out = build_split(cov, args.splits_dir / f"data_{split}.parquet")
        path = args.output_dir / f"data_{split}.parquet"
        out.to_parquet(path, index=False)
        cells = out[["x", "y"]].drop_duplicates()
        print(f"{split}: {len(out):,} rows, {out['year'].min()}-{out['year'].max()}, "
              f"{len(cells)} cells, grid ({cells['y'].nunique()}, {cells['x'].nunique()}) "
              f"-> {path}")


if __name__ == "__main__":
    main()
