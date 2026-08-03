"""Convert an SFT-style task jsonl into the raw Online-Mind2Web parquet schema.

The molmo inference/training pipeline starts from a *raw* parquet with exactly
these columns (see openforgeenvs/onlinem2w-molmo/om2w_data/test.parquet):

    task_id (str), confirmed_task (str), website (str),
    reference_length (int64), level (str)

prepare_dataset.py then turns that raw parquet into the rollout parquet that
inference_async_streaming.py consumes. This converter only produces the *raw*
parquet so the existing prepare_dataset.py step works unchanged.

Input jsonl rows (e.g. data/onlinem2w_train/sft_pae_webvoyager_filtered.jsonl)
look like:

    {"task_id": "213974", "task_name": "...", "website": "https://espn.com/",
     "difficulty": 1, "evaluator_reference": [...], ...}

Field mapping:
    confirmed_task  <- task_name
    website         <- website
    task_id         <- task_id (stringified)
    reference_length<- difficulty (int proxy for human step count; the SFT data
                       carries no real reference length, and reference_length is
                       only metadata used for efficiency scoring downstream)
    level           <- bucketed from difficulty: <=2 easy, 3-4 medium, >=5 hard
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd


def _difficulty_to_level(difficulty: int) -> str:
    if difficulty <= 2:
        return "easy"
    if difficulty <= 4:
        return "medium"
    return "hard"


def convert(input_path: Path, output_path: Path) -> pd.DataFrame:
    rows = []
    skipped = 0
    with input_path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)

            task_name = (rec.get("task_name") or rec.get("confirmed_task") or "").strip()
            website = (rec.get("website") or "").strip()
            task_id = rec.get("task_id")
            if not task_name or not website or task_id is None:
                skipped += 1
                continue

            try:
                difficulty = int(rec.get("difficulty", 0) or 0)
            except (TypeError, ValueError):
                difficulty = 0
            # reference_length must be a positive int; difficulty is the best
            # available proxy. Fall back to 1 when unknown.
            reference_length = difficulty if difficulty > 0 else 1

            rows.append(
                {
                    "task_id": str(task_id),
                    "confirmed_task": task_name,
                    "website": website,
                    "reference_length": int(reference_length),
                    "level": _difficulty_to_level(difficulty if difficulty > 0 else 1),
                }
            )

    df = pd.DataFrame(rows, columns=["task_id", "confirmed_task", "website", "reference_length", "level"])
    df["reference_length"] = df["reference_length"].astype("int64")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(output_path, index=False)

    print(json.dumps({
        "input": str(input_path),
        "output": str(output_path),
        "rows_in": len(rows) + skipped,
        "rows_out": len(df),
        "skipped": skipped,
        "preview": df.iloc[0].to_dict() if len(df) else {},
    }, indent=2))
    return df


def main() -> None:
    parser = argparse.ArgumentParser(description="Convert SFT task jsonl into raw Online-Mind2Web parquet.")
    parser.add_argument("--input", required=True, help="Path to SFT jsonl (one JSON object per line).")
    parser.add_argument("--output", required=True, help="Path to output raw parquet.")
    args = parser.parse_args()
    convert(Path(args.input), Path(args.output))


if __name__ == "__main__":
    main()
