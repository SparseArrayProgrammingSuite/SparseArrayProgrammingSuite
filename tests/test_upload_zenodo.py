from __future__ import annotations

import hashlib
import importlib.util
import io
import json
import re
import zipfile
from pathlib import Path

import pytest

from saps.storage import build_storage_backend

SERVER = "https://zenodo.test"
COMMUNITY_ID = "fe6adb7d-0000-0000-0000-000000000000"
MIT = {
    "date_accessed": "2026-11-18",
    "notes": "",
    "redistributable": True,
    "ref": "SAPS LICENSE",
    "spdx": "MIT",
}


@pytest.fixture(scope="module")
def uploader():
    script = Path(__file__).resolve().parents[1] / "bin/upload_zenodo.py"
    spec = importlib.util.spec_from_file_location("upload_zenodo", script)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def generator_metadata(name, pretty_name, datasets, *, license=MIT, cacheable=True):
    return {
        "ai_disclosure": "",
        "authors": [],
        "cacheable": cacheable,
        "datasets": datasets,
        "description": f"Data of {pretty_name}.",
        "license": license,
        "name": name,
        "notes": "",
        "pretty_name": pretty_name,
        "references": [],
    }


def dataset_metadata(name, tags, **overrides):
    return {
        "file": "src/saps/benchmarks/example.py",
        "freshness": "fresh",
        "name": name,
        "tags": tags,
        **overrides,
    }


class FakeZenodo:
    """Answers the InvenioRDM calls the uploader makes, from memory.

    Its one community, ``array``, includes the records its curator adds while
    ``accepts`` is true; otherwise inclusion awaits review.
    """

    server = SERVER

    def __init__(self):
        self.drafts: dict[str, dict[str, bytes]] = {}
        self.published: dict[str, dict[str, bytes]] = {}
        self.metadata: dict[str, dict] = {}
        # Versions share a parent, which holds their communities.
        self.parents: dict[str, str] = {}
        self.communities: dict[str, list[str]] = {}
        self.accepts = True
        self.writes: list[tuple[str, str]] = []
        self.last_id = 100

    def record(self, record_id):
        parent = self.parents[record_id]
        return {
            "id": record_id,
            "metadata": self.metadata[record_id],
            "parent": {"id": parent, "communities": {"ids": self.communities[parent]}},
        }

    def request(self, method, path, *, json_body=None, upload=None):
        if method != "GET":
            self.writes.append((method, path))
        if path == "/communities/array":
            return {"id": COMMUNITY_ID}
        if match := re.fullmatch(
            r"/communities/array/records\?size=25&page=(\d+)", path
        ):
            latest = {}
            for record_id in sorted(self.published, key=int):
                if COMMUNITY_ID in self.communities[self.parents[record_id]]:
                    latest[self.parents[record_id]] = self.record(record_id)
            hits = list(latest.values())
            page = int(match[1])
            return {
                "hits": {"hits": hits[(page - 1) * 25 : page * 25], "total": len(hits)}
            }
        if path == "/records" or re.fullmatch(r"/records/\d+/versions", path):
            self.last_id += 1
            record_id = str(self.last_id)
            self.drafts[record_id] = {}
            if path == "/records":
                self.parents[record_id] = record_id
                self.communities[record_id] = []
            else:
                self.parents[record_id] = self.parents[path.split("/")[2]]
            return {"id": record_id}
        if match := re.fullmatch(r"/records/(\d+)/communities", path):
            if not self.accepts:
                return {"processed": [{"request": {"status": "submitted"}}]}
            self.communities[self.parents[match[1]]].append(
                json_body["communities"][0]["id"]
            )
            return {"processed": [{"request": {"status": "accepted"}}], "errors": []}
        record_id, rest = re.fullmatch(r"/records/(\d+)/draft(.*)", path).groups()
        files = self.drafts[record_id]
        if rest == "":
            self.metadata[record_id] = json_body["metadata"]
            return {"id": record_id}
        if rest == "/actions/publish":
            self.published[record_id] = self.drafts.pop(record_id)
            return self.record(record_id)
        if rest == "/files":
            if method == "GET":
                return {"entries": [{"key": key} for key in files]}
            for entry in json_body:
                files[entry["key"]] = b""
            return {}
        key, action = re.fullmatch(r"/files/([^/]+)(/content|/commit)?", rest).groups()
        if method == "DELETE":
            del files[key]
            return {}
        if action == "/content":
            files[key] = upload.read_bytes()
            return {}
        return {"checksum": f"md5:{hashlib.md5(files[key]).hexdigest()}"}

    def read(self, record, key, offset=None, size=0):
        data = self.published[record][key]
        return data if offset is None else data[offset : offset + size]


@pytest.fixture
def repository(tmp_path, monkeypatch):
    remote = tmp_path / "remote"
    monkeypatch.setenv("REMOTE_STORAGE_BACKEND", "local")
    monkeypatch.setenv("REMOTE_STORAGE_BUCKET", str(remote))
    metadata = {
        "benchmarks": [
            {
                "generators": [
                    generator_metadata(
                        "graphs",
                        "Graphs",
                        [
                            dataset_metadata("SNAP/small", ["suite-shell"]),
                            dataset_metadata(
                                "SNAP/huge", ["suite-shell", "suite-standard-long"]
                            ),
                        ],
                    )
                ]
            },
            {
                "generators": [
                    generator_metadata(
                        "ode",
                        "ODE",
                        [dataset_metadata("brusselator", ["suite-standard"])],
                    )
                ]
            },
        ]
    }
    (tmp_path / "metadata.json").write_text(json.dumps(metadata))
    (tmp_path / "manifest.json").write_text("{}")
    store(tmp_path, "graphs.SNAP/small", b"small graph")
    store(tmp_path, "graphs.SNAP/huge", b"huge graph")
    store(tmp_path, "ode.brusselator", b"ode data")
    return tmp_path


def store(root: Path, key: str, data: bytes) -> None:
    """Put data in the remote store and point its manifest record at it."""
    digest = hashlib.sha256(data).hexdigest()
    generator_name, dataset_name = key.split(".", 1)
    path = root / "remote" / generator_name / dataset_name / f"{digest}.bsp.h5"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    manifest = json.loads((root / "manifest.json").read_text())
    manifest[key] = {
        "digest": digest,
        "file": "src/saps/benchmarks/example.py",
        "freshness": "fresh",
    }
    (root / "manifest.json").write_text(json.dumps(manifest))


def arguments(root: Path, *extra: str) -> list[str]:
    return [
        "--server",
        SERVER,
        "--metadata",
        str(root / "metadata.json"),
        "--manifest",
        str(root / "manifest.json"),
        "--cache-dir",
        str(root / "cache"),
        "--work-dir",
        str(root / "work"),
        *extra,
    ]


def unpublished(uploader, zenodo: FakeZenodo, root: Path) -> list[str]:
    """What the freshness check would report for the repository at root."""
    return uploader.unpublished(
        uploader.select_datasets(json.loads((root / "metadata.json").read_text())),
        json.loads((root / "manifest.json").read_text()),
        uploader.community_records(zenodo, "array"),
        build_storage_backend(
            manifest_path=root / "manifest.json", cache_dir=root / "cache"
        ),
    )


def test_selects_standard_and_shell_datasets_except_standard_long(uploader):
    metadata = {
        "benchmarks": [
            {
                "generators": [
                    generator_metadata(
                        "graphs",
                        "Graphs",
                        [
                            dataset_metadata("small", ["suite-shell"]),
                            dataset_metadata(
                                "huge", ["suite-shell", "suite-standard-long"]
                            ),
                        ],
                    ),
                    generator_metadata(
                        "ode",
                        "ODE",
                        [
                            dataset_metadata("standard", ["suite-standard"]),
                            dataset_metadata("test_only", ["suite-test"]),
                            dataset_metadata("de_listed", []),
                        ],
                    ),
                    generator_metadata(
                        "triangles",
                        "Triangles",
                        [dataset_metadata("small", ["suite-standard"])],
                        cacheable=False,
                    ),
                ]
            }
        ]
    }

    selected = uploader.select_datasets(metadata)

    assert {name: sorted(entry["datasets"]) for name, entry in selected.items()} == {
        "graphs": ["graphs.small"],
        "ode": ["ode.standard"],
    }


def test_refuses_datasets_whose_licenses_forbid_redistribution(uploader):
    closed = {**MIT, "redistributable": False, "spdx": "LicenseRef-Closed"}
    metadata = {
        "benchmarks": [
            {
                "generators": [
                    generator_metadata(
                        "graphs",
                        "Graphs",
                        [
                            dataset_metadata("open", ["suite-shell"]),
                            dataset_metadata(
                                "unlicensed", ["suite-shell"], license=None
                            ),
                            dataset_metadata("closed", ["suite-shell"], license=closed),
                        ],
                    ),
                    generator_metadata(
                        "tensors",
                        "Tensors",
                        [
                            dataset_metadata("inherited", ["suite-shell"]),
                            dataset_metadata("open", ["suite-shell"], license=MIT),
                        ],
                        license=None,
                    ),
                ]
            }
        ]
    }

    with pytest.raises(ValueError, match="no license") as error:
        uploader.check_redistributable(uploader.select_datasets(metadata))

    listed = str(error.value).splitlines()[1:]
    assert listed == ["graphs.closed", "graphs.unlicensed", "tensors.inherited"]


def test_zip_is_reproducible_and_ranges_hold_each_file(uploader, tmp_path):
    contents = {
        "graphs/SNAP/small/aa.bsp.h5": b"small graph",
        "graphs/ring/bb.bsp.h5": b"ring" * 1000,
    }
    files = {}
    for member, data in contents.items():
        path = tmp_path / "cache" / member
        path.parent.mkdir(parents=True)
        path.write_bytes(data)
        files[member] = (path, hashlib.sha256(data).hexdigest())

    ranges = uploader.write_zip(tmp_path / "first.zip", files)
    again = uploader.write_zip(tmp_path / "second.zip", files)

    archive = (tmp_path / "first.zip").read_bytes()
    assert archive == (tmp_path / "second.zip").read_bytes()
    assert ranges == again
    for member, data in contents.items():
        offset, size = ranges[member]["offset"], ranges[member]["size"]
        assert archive[offset : offset + size] == data
    with zipfile.ZipFile(tmp_path / "first.zip") as unzipped:
        assert {name: unzipped.read(name) for name in unzipped.namelist()} == contents


def test_zip_refuses_a_file_that_does_not_match_its_digest(uploader, tmp_path):
    path = tmp_path / "data.bsp.h5"
    path.write_bytes(b"corrupt")

    with pytest.raises(RuntimeError, match="does not match its digest"):
        uploader.write_zip(tmp_path / "out.zip", {"g/d/aa.bsp.h5": (path, "aa")})


def test_publish_adds_a_zip_and_index_per_generator_to_the_community(
    uploader, repository
):
    manifest = (repository / "manifest.json").read_text()
    zenodo = FakeZenodo()

    assert uploader.main(arguments(repository, "--publish"), zenodo) == 0

    assert (repository / "manifest.json").read_text() == manifest
    assert sorted(path.name for path in repository.iterdir()) == [
        "cache",
        "manifest.json",
        "metadata.json",
        "remote",
        "work",
    ]
    records = uploader.community_records(zenodo, "array")
    assert sorted(records) == ["graphs", "ode"]
    for name, record in records.items():
        assert record["metadata"]["subjects"] == [{"subject": f"saps-generator:{name}"}]
        files = zenodo.published[record["id"]]
        assert set(files) == {f"{name}.zip", f"{name}.index.json"}
        index = json.loads(files[f"{name}.index.json"])
        with zipfile.ZipFile(io.BytesIO(files[f"{name}.zip"])) as archive:
            assert sorted(index) == sorted(archive.namelist())
            # The version is the SHA-256 of `unzip -Z1 <zip> | LC_ALL=C sort`.
            listing = "".join(f"{path}\n" for path in sorted(archive.namelist()))
        version = hashlib.sha256(listing.encode()).hexdigest()
        assert record["metadata"]["version"] == version
        for path, location in index.items():
            data = files[f"{name}.zip"][
                location["offset"] : location["offset"] + location["size"]
            ]
            assert hashlib.sha256(data).hexdigest() == path.split("/")[-1][:64]
        assert uploader.verify_record(zenodo, name, record) == []
    # Standard-long datasets stay out of the records.
    graphs = zenodo.published[records["graphs"]["id"]]
    assert [
        path.split("/")[1:3] for path in json.loads(graphs["graphs.index.json"])
    ] == [["SNAP", "small"]]
    assert unpublished(uploader, zenodo, repository) == []

    writes = len(zenodo.writes)
    assert uploader.main(arguments(repository, "--publish"), zenodo) == 0
    assert len(zenodo.writes) == writes


def test_republishes_only_generators_whose_data_changed(uploader, repository):
    zenodo = FakeZenodo()
    uploader.main(arguments(repository, "--publish"), zenodo)
    first = uploader.community_records(zenodo, "array")
    store(repository, "graphs.SNAP/small", b"small graph, regenerated")
    assert unpublished(uploader, zenodo, repository) == [
        f"graphs: record {first['graphs']['id']} holds other data"
    ]
    zenodo.writes.clear()

    assert uploader.main(arguments(repository, "--publish"), zenodo) == 0

    assert ("POST", f"/records/{first['graphs']['id']}/versions") in zenodo.writes
    assert not any("ode" in path for _, path in zenodo.writes)
    # New versions inherit their record's communities.
    assert not any(path.endswith("/communities") for _, path in zenodo.writes)
    records = uploader.community_records(zenodo, "array")
    assert records["ode"] == first["ode"]
    graphs = records["graphs"]["id"]
    [(path, location)] = json.loads(zenodo.read(graphs, "graphs.index.json")).items()
    data = zenodo.read(graphs, "graphs.zip", location["offset"], location["size"])
    assert data == b"small graph, regenerated"
    assert unpublished(uploader, zenodo, repository) == []


def test_verify_record_catches_a_record_with_the_wrong_bytes(uploader, repository):
    zenodo = FakeZenodo()
    uploader.main(arguments(repository, "--publish"), zenodo)
    record = uploader.community_records(zenodo, "array")["ode"]
    assert uploader.verify_record(zenodo, "ode", record) == []

    files = zenodo.published[record["id"]]
    files["ode.zip"] = files["ode.zip"].replace(b"ode data", b"ODE DATA")

    assert uploader.verify_record(zenodo, "ode", record) == [
        f"ode: record {record['id']} holds the wrong bytes for "
        + next(iter(json.loads(files["ode.index.json"])))
    ]


def test_publish_stops_when_a_new_record_awaits_review(uploader, repository):
    zenodo = FakeZenodo()
    zenodo.accepts = False

    with pytest.raises(RuntimeError, match="Have a curator accept it"):
        uploader.main(arguments(repository, "--publish"), zenodo)

    assert len(zenodo.published) == 1
    assert uploader.community_records(zenodo, "array") == {}


def test_never_published_generators_are_reported(uploader, repository):
    assert unpublished(uploader, FakeZenodo(), repository) == [
        "graphs: never published",
        "ode: never published",
    ]


def test_plan_skips_stale_generators_and_writes_nothing(uploader, repository, capsys):
    manifest = json.loads((repository / "manifest.json").read_text())
    manifest["ode.brusselator"]["freshness"] = "stale"
    (repository / "manifest.json").write_text(json.dumps(manifest))
    zenodo = FakeZenodo()

    assert uploader.main(arguments(repository), zenodo) == 1

    output = capsys.readouterr().out
    assert "graphs: 1 datasets, new record" in output
    assert "ode: not ready" in output
    assert zenodo.writes == []
    assert json.loads((repository / "manifest.json").read_text()) == manifest


class DroppingSession:
    """Drops the first ``drops`` requests' connections, then answers 200."""

    def __init__(self, drops):
        self.drops = drops
        self.calls = 0

    def request(self, method, url, **kwargs):
        import requests

        self.calls += 1
        if self.calls <= self.drops:
            raise requests.ConnectionError("Connection aborted.")
        response = requests.Response()
        response.status_code = 200
        return response


def test_send_retries_dropped_uploads_but_not_posts(uploader, tmp_path, monkeypatch):
    import requests

    monkeypatch.setattr(uploader.time, "sleep", lambda seconds: None)
    zenodo = uploader.Zenodo(SERVER)
    upload = tmp_path / "data.zip"
    upload.write_bytes(b"data")

    session = DroppingSession(drops=2)
    assert zenodo._send(session, "PUT", SERVER, upload=upload).status_code == 200
    assert session.calls == 3

    with pytest.raises(requests.ConnectionError):
        zenodo._send(DroppingSession(drops=4), "PUT", SERVER, upload=upload)
    session = DroppingSession(drops=1)
    with pytest.raises(requests.ConnectionError):
        zenodo._send(session, "POST", SERVER)
    assert session.calls == 1


def test_payload_credits_generator_authors_and_inherits_source_references(uploader):
    source = generator_metadata("bfs_toy", "BFS Toy", [])
    source["authors"] = ["Ada Lovelace <ada@example.com>"]
    source["references"] = ["A. Source. Graphs."]
    reference = generator_metadata(
        "bfs_toy_reference", "BFS Toy Reference", [dataset_metadata("g", [])]
    )
    reference["references"] = ["R. Algorithm. BFS."]
    metadata = {
        "benchmarks": [
            {"generators": [source]},
            {
                "generators": [
                    {**reference, "datasets": [dataset_metadata("g", ["suite-shell"])]}
                ]
            },
        ]
    }

    entry = uploader.select_datasets(metadata)["bfs_toy_reference"]
    assert entry["source"] is source
    payload = uploader.record_payload(entry, ["p"], ["Willow Ahrens"])["metadata"]

    assert payload["creators"] == [
        {
            "person_or_org": {
                "type": "personal",
                "given_name": "Willow",
                "family_name": "Ahrens",
            }
        }
    ]
    assert payload["references"] == [
        {"reference": "R. Algorithm. BFS."},
        {"reference": "A. Source. Graphs."},
    ]
    description = payload["description"]
    assert "<h2>Attribution</h2>" in description
    assert "License MIT: SAPS LICENSE" in description
    assert "written by Ada Lovelace for the Sparse Array" in description
    assert "ada@example.com" not in description
    assert "<h2>Related references</h2><ul><li>R. Algorithm. BFS.</li>" in description
