"""Make a small, representative validation subset of the Online-Mind2Web test set.

The full OM2W test set is 300 tasks; validating on all 300 every test_freq is
slow (and burns browser/judge quota). This carves out a fixed, stratified
subset (default 24) so RL eval is fast but still spans difficulty levels.

Input/output are the *raw* OM2W parquet schema (task_id, confirmed_task,
website, reference_length, level) so the result feeds prepare_dataset.py
unchanged.

  python openforgeenvs/onlinem2w-molmo/make_val_subset.py \
      --input openforgeenvs/onlinem2w-molmo/om2w_data/test.parquet \
      --output openforgeenvs/onlinem2w-molmo/om2w_data/test_val24.parquet \
      --n 24 --seed 42
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd


def stratified_sample(df: pd.DataFrame, n: int, seed: int, stratify_col: str = "level") -> pd.DataFrame:
    n = min(n, len(df))
    if stratify_col not in df.columns or df[stratify_col].isna().all():
        return df.sample(n=n, random_state=seed).reset_index(drop=True)

    # Proportional allocation across strata, with largest-remainder rounding so
    # the parts sum exactly to n and every non-empty stratum gets >=1 slot.
    groups = {k: g for k, g in df.groupby(df[stratify_col].astype(str))}
    total = len(df)
    raw = {k: len(g) / total * n for k, g in groups.items()}
    alloc = {k: max(1, int(v)) for k, v in raw.items()}
    # Fix rounding drift to hit exactly n.
    while sum(alloc.values()) > n:  # remove from the largest-allocated stratum
        k = max(alloc, key=lambda k: (alloc[k], len(groups[k])))
        if alloc[k] > 1:
            alloc[k] -= 1
        else:
            break
    while sum(alloc.values()) < n:  # add to the stratum with most headroom
        k = max(groups, key=lambda k: len(groups[k]) - alloc[k])
        alloc[k] += 1

    parts = []
    for k, g in groups.items():
        take = min(alloc[k], len(g))
        parts.append(g.sample(n=take, random_state=seed))
    out = pd.concat(parts).sample(frac=1.0, random_state=seed).reset_index(drop=True)
    return out.iloc[:n].reset_index(drop=True)


def main() -> None:
    ap = argparse.ArgumentParser(description="Stratified val subset of OM2W test parquet.")
    ap.add_argument("--input", default="openforgeenvs/onlinem2w-molmo/om2w_data/test.parquet")
    ap.add_argument("--output", default="openforgeenvs/onlinem2w-molmo/om2w_data/test_val24.parquet")
    ap.add_argument("--n", type=int, default=24)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--stratify-col", default="level")
    args = ap.parse_args()

    df = pd.read_parquet(args.input)
    sub = stratified_sample(df, args.n, args.seed, args.stratify_col)

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    sub.to_parquet(out, index=False)

    by_level = (
        sub[args.stratify_col].astype(str).value_counts().to_dict()
        if args.stratify_col in sub.columns else {}
    )
    print(json.dumps({
        "input": args.input,
        "output": str(out),
        "n_in": len(df),
        "n_out": len(sub),
        "by_level": by_level,
        "task_ids": [str(t) for t in sub["task_id"].tolist()],
    }, indent=2))


if __name__ == "__main__":
    main()
