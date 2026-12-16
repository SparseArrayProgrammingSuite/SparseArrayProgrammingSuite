from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

import boto3


@pytest.fixture
def uploader():
    script = Path(__file__).resolve().parents[1] / "bin/upload_results.py"
    spec = importlib.util.spec_from_file_location("upload_results", script)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def uploads(monkeypatch):
    calls = []

    class FakeS3Client:
        def upload_file(self, filename, bucket, key, ExtraArgs=None):
            calls.append((Path(filename).read_text(), bucket, key, ExtraArgs))

    def fake_client(service_name):
        assert service_name == "s3"
        return FakeS3Client()

    monkeypatch.setattr(boto3, "client", fake_client)
    return calls


def make_run(root: Path, name: str) -> Path:
    run = root / "competition" / name
    run.mkdir(parents=True)
    (run / "results.json").write_text("results")
    (run / "machines.json").write_text("machines")
    return run


def test_upload_records_urls_in_history(uploader, uploads, tmp_path):
    run = make_run(tmp_path, "run_12")
    history = tmp_path / "history.json"
    older = {"name": "run_5", "results": "old", "machines": "old"}
    history.write_text(json.dumps([older, {"name": "run_12", "results": "stale"}]))

    uploader.main(
        [
            "--run-directory",
            str(run),
            "--bucket",
            "s3://example-bucket",
            "--history",
            str(history),
        ]
    )

    content_type = {"ContentType": "application/json"}
    assert uploads == [
        ("results", "example-bucket", "competition/run_12/results.json", content_type),
        (
            "machines",
            "example-bucket",
            "competition/run_12/machines.json",
            content_type,
        ),
    ]
    url = "https://example-bucket.s3.amazonaws.com/competition/run_12"
    assert json.loads(history.read_text()) == [
        older,
        {
            "name": "run_12",
            "results": f"{url}/results.json",
            "machines": f"{url}/machines.json",
        },
    ]


def test_upload_defaults_to_highest_numbered_run(
    uploader, uploads, monkeypatch, tmp_path
):
    monkeypatch.setattr(uploader, "REPO_ROOT", tmp_path)
    for name in ("run_9", "run_10", "run_local"):
        make_run(tmp_path, name)

    uploader.main(["--bucket", "example-bucket"])

    assert [key for _, _, key, _ in uploads] == [
        "competition/run_10/results.json",
        "competition/run_10/machines.json",
    ]
    assert [
        entry["name"] for entry in json.loads((tmp_path / "history.json").read_text())
    ] == ["run_10"]


def test_upload_requires_combined_results(uploader, uploads, tmp_path):
    run = make_run(tmp_path, "run_3")
    (run / "machines.json").unlink()

    with pytest.raises(SystemExit):
        uploader.main(
            ["--run-directory", str(run), "--history", str(tmp_path / "h.json")]
        )

    assert uploads == []
    assert not (tmp_path / "h.json").exists()
