"""Convert WebVoyager (FARA-595) jsonl -> the raw Online-Mind2Web parquet schema.

WebVoyager rows look like:
    {"web_name": "Allrecipes", "id": "Allrecipes--0",
     "ques": "Provide a recipe ...", "web": "https://www.allrecipes.com/"}

prepare_dataset.py expects columns {task_id, confirmed_task, website,
reference_length} (+ optional level). We map id->task_id, ques->confirmed_task,
web->website, reference_length=0 so the EXISTING onlinem2w-molmo
prepare_dataset.py + inference pipeline runs WebVoyager with NO env / pipeline
changes — only the dataset is swapped. WebVoyager success is scored separately,
after inference, by examples/inference/score_webvoyager_official.py (GPT-4o,
canonical auto_eval) — NOT by the in-env reward.

  python openforgeenvs/onlinem2w-molmo/convert_webvoyager_jsonl_to_parquet.py \
      --input local_infer/OpenWebRL/openwebrl/data/webvoyager_fara595.jsonl \
      --output data/tmp/onlinem2w_molmo/webvoyager_fara595_raw.parquet
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd


def convert(input_path: Path, output_path: Path) -> pd.DataFrame:
    rows = []
    skipped = 0
    for line in input_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        rec = json.loads(line)
        task_id = rec.get("id")
        ques = (rec.get("ques") or rec.get("confirmed_task") or "").strip()
        web = (rec.get("web") or rec.get("website") or "").strip()
        if task_id is None or not ques or not web:
            skipped += 1
            continue
        rows.append({
            "task_id": str(task_id),
            "confirmed_task": ques,
            "website": web,
            "reference_length": 0,          # WebVoyager has no reference length
            "level": rec.get("web_name") or "webvoyager",
        })

    df = pd.DataFrame(rows, columns=["task_id", "confirmed_task", "website", "reference_length", "level"])
    df["reference_length"] = df["reference_length"].astype("int64")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(output_path, index=False)
    print(json.dumps({
        "input": str(input_path),
        "output": str(output_path),
        "rows_out": len(df),
        "skipped": skipped,
        "preview": df.iloc[0].to_dict() if len(df) else {},
    }, indent=2))
    return df


def main() -> None:
    ap = argparse.ArgumentParser(description="WebVoyager FARA-595 jsonl -> raw OM2W parquet schema.")
    ap.add_argument("--input", default="local_infer/OpenWebRL/openwebrl/data/webvoyager_fara595.jsonl")
    ap.add_argument("--output", required=True)
    args = ap.parse_args()
    convert(Path(args.input), Path(args.output))


if __name__ == "__main__":
    main()
