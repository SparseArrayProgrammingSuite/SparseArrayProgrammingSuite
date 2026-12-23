"""Keep combined competition results in remote storage instead of git.

`scripts/combine_competition_results.py` writes `results.json` and
`machines.json` into each run directory, `competition/run_<job-id>/`. Those
files are too large for git, so they live in the dataset bucket under
`competition/<run>/<sha256>/<file>`, and git tracks only `history.json`, which
records each run's files by SHA-256 and size:

    {"run_12345": {"machines.json": {"sha256": "...", "size": 37264},
                   "results.json": {"sha256": "...", "size": 389696633}}}

A file's key includes its digest, so uploading a newer combination never
replaces the version an older commit's history names. Reads need no
credentials; uploads use the AWS profile in the environment.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

from filelock import FileLock

from saps.storage import StorageBackend, build_storage_backend, sha256_file

COMBINED_FILES = ("results.json", "machines.json")


def read_history(history: Path) -> dict[str, dict[str, dict]]:
    history = Path(history)
    if not history.exists():
        return {}
    return json.loads(history.read_text(encoding="utf-8"))


def remote_key(run: str, name: str, digest: str) -> str:
    return f"competition/{run}/{digest}/{name}"


def results_backend(
    root: Path, backend: str | None = None, bucket: str | None = None
) -> StorageBackend:
    # The backend's dataset manifest and cache go unused here; point them at
    # the results root, which already exists, so building it creates nothing.
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    # Results live in s3, not in the read-only zenodo dataset backend.
    backend = backend or os.getenv("REMOTE_STORAGE_BACKEND") or "s3"
    return build_storage_backend(
        backend,
        bucket,
        manifest_path=root / "unused-dataset-manifest.json",
        cache_dir=root,
    )


def upload_run(run_directory: Path, storage: StorageBackend, history: Path) -> dict:
    """Upload a run's combined files and record them in the history."""
    run_directory = Path(run_directory)
    run = run_directory.name
    entries = {}
    for name in COMBINED_FILES:
        path = run_directory / name
        if not path.is_file():
            raise FileNotFoundError(
                f"{path} is missing; run scripts/combine_competition_results.py "
                f"--run-directory {run_directory} first"
            )
        digest = sha256_file(path)
        key = remote_key(run, name, digest)
        if not storage.file_exists(key) and not storage.upload_file(path, key):
            raise RuntimeError(
                f"Failed to upload {path} to {storage.uri_for_prefix(key)}"
            )
        entries[name] = {"sha256": digest, "size": path.stat().st_size}
    _update_history(history, run, entries)
    return entries


def download_run(run: str, storage: StorageBackend, root: Path, history: Path) -> Path:
    """Fetch a run's combined files into `root/run`, unless they're current."""
    root = Path(root)
    runs = read_history(history)
    if run not in runs:
        raise KeyError(f"{run} is not listed in {history}")
    run_directory = root / run
    run_directory.mkdir(parents=True, exist_ok=True)
    for name, entry in sorted(runs[run].items()):
        path = run_directory / name
        if path.is_file() and sha256_file(path) == entry["sha256"]:
            continue
        key = remote_key(run, name, entry["sha256"])
        temporary = path.with_name(path.name + ".tmp")
        try:
            if not storage.download_file(key, temporary):
                raise RuntimeError(
                    f"Failed to download {storage.uri_for_prefix(key)}; was "
                    f"`scripts/competition_results.py upload` run for {run}?"
                )
            if sha256_file(temporary) != entry["sha256"]:
                raise RuntimeError(
                    f"{storage.uri_for_prefix(key)} does not match its digest "
                    f"in {history}"
                )
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)
    return run_directory


def _update_history(history: Path, run: str, entries: dict) -> None:
    path = Path(history)
    with FileLock(path.with_name(path.name + ".lock")):
        runs = read_history(path)
        runs[run] = entries
        temporary = path.with_name(f"{path.name}.{os.getpid()}.tmp")
        temporary.write_text(
            json.dumps(dict(sorted(runs.items())), indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        temporary.replace(path)
