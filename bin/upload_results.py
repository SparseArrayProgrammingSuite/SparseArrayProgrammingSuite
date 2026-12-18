#!/usr/bin/env python3
"""Upload a competition run's combined results to S3 and record where they are.

history.json lists every uploaded competition, oldest first, with public URLs
for its results.json and machines.json.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import boto3

from saps.storage import DEFAULT_REMOTE_STORAGE_BUCKET, normalize_storage_bucket

REPO_ROOT = Path(__file__).resolve().parents[1]


def upload_results(run_directory: Path, bucket: str, history_path: Path) -> dict:
    s3 = boto3.client("s3")
    record = {"name": run_directory.name}
    for name in ("results", "machines"):
        key = f"competition/{run_directory.name}/{name}.json"
        s3.upload_file(
            str(run_directory / f"{name}.json"),
            bucket,
            key,
            ExtraArgs={"ContentType": "application/json"},
        )
        record[name] = f"https://{bucket}.s3.amazonaws.com/{key}"
    history = (
        json.loads(history_path.read_text(encoding="utf-8"))
        if history_path.exists()
        else []
    )
    # Uploading a run again replaces its entry.
    history = [entry for entry in history if entry["name"] != record["name"]]
    history.append(record)
    history_path.write_text(json.dumps(history, indent=2) + "\n", encoding="utf-8")
    return record


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Upload competition results to S3 and record their URLs in "
        "history.json"
    )
    parser.add_argument(
        "--run-directory",
        type=Path,
        help="Run directory (default: highest numbered competition/run_<job-id>)",
    )
    parser.add_argument(
        "--bucket",
        default=os.getenv("REMOTE_STORAGE_BUCKET") or DEFAULT_REMOTE_STORAGE_BUCKET,
        help="S3 bucket (default: $REMOTE_STORAGE_BUCKET or "
        f"{DEFAULT_REMOTE_STORAGE_BUCKET})",
    )
    parser.add_argument(
        "--history",
        type=Path,
        default=REPO_ROOT / "history.json",
        help="History file to update (default: history.json)",
    )
    args = parser.parse_args(argv)
    if args.run_directory is None:
        runs = [
            path
            for path in (REPO_ROOT / "competition").glob("run_*")
            if path.is_dir() and path.name.removeprefix("run_").isdigit()
        ]
        if not runs:
            parser.error("No numbered run directories found in competition/.")
        args.run_directory = max(runs, key=lambda path: int(path.name[4:]))
    run_directory = args.run_directory.resolve()
    for name in ("results.json", "machines.json"):
        if not (run_directory / name).is_file():
            parser.error(
                f"{run_directory / name} does not exist; run "
                "scripts/combine_competition_results.py first"
            )
    record = upload_results(
        run_directory, normalize_storage_bucket(args.bucket), args.history
    )
    print(f"uploaded {record['name']} to {record['results']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
