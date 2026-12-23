#!/usr/bin/env python3
"""Upload combined competition results to remote storage, or download them.

Git tracks only history.json; see saps.competition_results.

    # After a run finishes (needs upload credentials, e.g. AWS_PROFILE):
    pixi run ./scripts/competition_results.py upload competition/run_12345
    git add history.json

    # Fetch every run the history lists (no credentials needed):
    pixi run ./scripts/competition_results.py download
"""

from __future__ import annotations

import argparse
from pathlib import Path

from saps.competition_results import (
    download_run,
    read_history,
    results_backend,
    upload_run,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--root",
        type=Path,
        default=REPO_ROOT / "competition",
        help="Directory holding the run directories (default: competition)",
    )
    parser.add_argument(
        "--history",
        type=Path,
        default=REPO_ROOT / "history.json",
        help="File listing the uploaded runs (default: history.json)",
    )
    parser.add_argument(
        "--remote-storage-backend",
        help="s3 or local (default: $REMOTE_STORAGE_BACKEND, else s3)",
    )
    parser.add_argument(
        "--remote-storage-bucket",
        help="Bucket, or directory for local (default: $REMOTE_STORAGE_BUCKET, "
        "else the dataset bucket)",
    )
    commands = parser.add_subparsers(dest="command", required=True)
    upload = commands.add_parser(
        "upload", help="Upload runs' results.json and machines.json"
    )
    upload.add_argument(
        "run_directories",
        nargs="*",
        type=Path,
        help="Run directories (default: the highest numbered run_<job-id>)",
    )
    download = commands.add_parser(
        "download", help="Download runs listed in history.json"
    )
    download.add_argument(
        "runs", nargs="*", help="Run names, e.g. run_12345 (default: all)"
    )
    args = parser.parse_args(argv)
    root = args.root.resolve()
    history = args.history.resolve()
    storage = results_backend(
        root, args.remote_storage_backend, args.remote_storage_bucket
    )

    if args.command == "upload":
        run_directories = args.run_directories
        if not run_directories:
            runs = [
                path
                for path in root.glob("run_*")
                if path.is_dir() and path.name.removeprefix("run_").isdigit()
            ]
            if not runs:
                parser.error(f"No numbered run directories found in {root}.")
            run_directories = [max(runs, key=lambda path: int(path.name[4:]))]
        for run_directory in run_directories:
            entries = upload_run(run_directory.resolve(), storage, history)
            sizes = ", ".join(
                f"{name} ({entry['size']:,} bytes)" for name, entry in entries.items()
            )
            print(f"uploaded {run_directory.resolve().name}: {sizes}")
        print(f"commit {history} to publish the new entries")
    else:
        runs = args.runs or sorted(read_history(history))
        for run in runs:
            print(f"{run}: {download_run(run, storage, root, history)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
