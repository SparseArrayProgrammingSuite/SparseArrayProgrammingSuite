from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

from saps.competition_results import (
    download_run,
    read_manifest,
    remote_key,
    results_backend,
    upload_run,
)
from saps.storage import S3StorageBackend, sha256_file

REPO_ROOT = Path(__file__).resolve().parents[1]


def _load_script(name):
    spec = importlib.util.spec_from_file_location(
        name, REPO_ROOT / f"scripts/{name}.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def run(tmp_path):
    run = tmp_path / "competition" / "run_12"
    run.mkdir(parents=True)
    (run / "results.json").write_text('{"benchmarks": []}\n')
    (run / "machines.json").write_text('{"m": {}}\n')
    return run


def test_upload_records_digests_and_download_restores_files(run, tmp_path):
    root = run.parent
    storage = results_backend(root, "local", str(tmp_path / "bucket"))

    entries = upload_run(run, storage, root)

    digest = sha256_file(run / "results.json")
    assert entries["results.json"] == {
        "sha256": digest,
        "size": (run / "results.json").stat().st_size,
    }
    assert read_manifest(root) == {"run_12": entries}
    assert (tmp_path / "bucket" / remote_key("run_12", "results.json", digest)).exists()

    # A fresh checkout has only the manifest.
    checkout = tmp_path / "checkout"
    checkout.mkdir()
    (checkout / "manifest.json").write_text((root / "manifest.json").read_text())
    restored = download_run("run_12", storage, checkout)

    for name in ("results.json", "machines.json"):
        assert (restored / name).read_bytes() == (run / name).read_bytes()


def test_download_replaces_stale_files_and_keeps_current_ones(run, tmp_path):
    root = run.parent
    storage = results_backend(root, "local", str(tmp_path / "bucket"))
    upload_run(run, storage, root)
    original = (run / "results.json").read_text()
    (run / "results.json").write_text("stale")
    machines_mtime = (run / "machines.json").stat().st_mtime_ns

    download_run("run_12", storage, root)

    assert (run / "results.json").read_text() == original
    assert (run / "machines.json").stat().st_mtime_ns == machines_mtime


def test_reupload_keeps_the_previous_version(run, tmp_path):
    root = run.parent
    storage = results_backend(root, "local", str(tmp_path / "bucket"))
    first = upload_run(run, storage, root)["results.json"]["sha256"]
    (run / "results.json").write_text('{"benchmarks": [1]}\n')

    second = upload_run(run, storage, root)["results.json"]["sha256"]

    assert first != second
    assert read_manifest(root)["run_12"]["results.json"]["sha256"] == second
    for digest in (first, second):
        key = remote_key("run_12", "results.json", digest)
        assert (tmp_path / "bucket" / key).exists()


def test_upload_requires_combined_files(run, tmp_path):
    (run / "machines.json").unlink()
    storage = results_backend(run.parent, "local", str(tmp_path / "bucket"))

    with pytest.raises(FileNotFoundError, match="combine_competition_results"):
        upload_run(run, storage, run.parent)

    assert read_manifest(run.parent) == {}


def test_download_rejects_missing_and_corrupt_remote_files(run, tmp_path):
    root = run.parent
    storage = results_backend(root, "local", str(tmp_path / "bucket"))
    entries = upload_run(run, storage, root)
    checkout = tmp_path / "checkout"
    checkout.mkdir()
    (checkout / "manifest.json").write_text((root / "manifest.json").read_text())
    remote = (
        tmp_path
        / "bucket"
        / remote_key("run_12", "results.json", entries["results.json"]["sha256"])
    )

    remote.write_text("tampered")
    with pytest.raises(RuntimeError, match="does not match"):
        download_run("run_12", storage, checkout)
    assert not (checkout / "run_12" / "results.json").exists()

    remote.unlink()
    with pytest.raises(RuntimeError, match="upload"):
        download_run("run_12", storage, checkout)
    with pytest.raises(KeyError, match="run_99"):
        download_run("run_99", storage, checkout)


def test_cli_uploads_the_highest_numbered_run_and_downloads_all(run, tmp_path):
    root = run.parent
    (root / "run_9").mkdir()
    (root / "run_local").mkdir()
    script = _load_script("competition_results")
    bucket = ["--remote-storage-backend", "local"]
    bucket += ["--remote-storage-bucket", str(tmp_path / "bucket")]

    assert script.main(["--root", str(root), *bucket, "upload"]) == 0
    assert list(read_manifest(root)) == ["run_12"]

    checkout = tmp_path / "checkout"
    checkout.mkdir()
    (checkout / "manifest.json").write_text((root / "manifest.json").read_text())
    assert script.main(["--root", str(checkout), *bucket, "download"]) == 0
    assert json.loads((checkout / "run_12" / "results.json").read_text()) == {
        "benchmarks": []
    }


def test_repository_manifest_lists_combined_files():
    manifest = read_manifest(REPO_ROOT / "competition")
    assert manifest
    for run, entries in manifest.items():
        assert run.startswith("run_")
        assert set(entries) == {"results.json", "machines.json"}
        for entry in entries.values():
            assert len(entry["sha256"]) == 64 and entry["size"] > 0


def test_results_default_to_s3_not_the_read_only_dataset_backend(
    tmp_path, monkeypatch
):
    monkeypatch.delenv("REMOTE_STORAGE_BACKEND", raising=False)
    assert isinstance(results_backend(tmp_path), S3StorageBackend)
