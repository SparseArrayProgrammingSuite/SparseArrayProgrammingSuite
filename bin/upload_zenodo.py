#!/usr/bin/env python3
"""Publish cached SAPS datasets to Zenodo, one record per generator.

A dataset is published when its generator is cacheable and its tags name the
standard or shell suite but not standard-long. Each generator's record holds
one uncompressed zip of its cached HDF5 files, each at its storage prefix
``<generator>/<dataset>/<digest>.bsp.h5``, so unzipping every record into the
cache directory fills the cache. For each generator, the uploader:

1. Asserts that every selected dataset's license allows redistribution.
2. Skips the generator unless every selected dataset has a manifest record
   that is fresh against metadata.json.
3. Skips the generator if its published zip already holds the manifest's
   digests.
4. Otherwise finds each cached file, downloading it through the storage
   backend if needed, writes the zip, and publishes it as a new version of the
   generator's record, or as a new record.
5. Writes each dataset's zip URL and byte range into its manifest record as a
   ``zenodo`` location, and the published records into zenodo.json.

Without --publish it only prints the plan.
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import html
import json
import os
import struct
import subprocess
import tempfile
import time
import tomllib
import zipfile
from pathlib import Path
from typing import Any

import requests
from filelock import FileLock

from saps.freshness import repo_root
from saps.storage import (
    DEFAULT_CACHE_DIR,
    StorageBackend,
    build_storage_backend,
    sha256_file,
)

ZENODO_SERVER = "https://zenodo.org"
PROJECT_URL = (
    "https://github.com/SparseArrayProgrammingSuite/SparseArrayProgrammingSuite"
)


def select_datasets(metadata: dict) -> dict[str, dict[str, Any]]:
    """Group the datasets to publish by generator name.

    Returns ``{generator name: {"generator": ..., "datasets": {key: ...}}}``,
    where each key is the dataset's manifest key. A dataset's tags include the
    suites it inherits from its generator and benchmark.
    """
    selected: dict[str, dict[str, Any]] = {}
    for benchmark in metadata["benchmarks"]:
        for generator in benchmark["generators"]:
            if not generator["cacheable"]:
                continue
            for dataset in generator["datasets"]:
                tags = set(dataset["tags"])
                if "suite-standard-long" in tags:
                    continue
                if tags.isdisjoint({"suite-standard", "suite-shell"}):
                    continue
                entry = selected.setdefault(
                    generator["name"], {"generator": generator, "datasets": {}}
                )
                entry["datasets"][f"{generator['name']}.{dataset['name']}"] = dataset
    return selected


def dataset_license(generator: dict, dataset: dict) -> dict | None:
    # A dataset's metadata has a license only when it overrides its generator's.
    return dataset["license"] if "license" in dataset else generator["license"]


def check_redistributable(selected: dict[str, dict[str, Any]]) -> None:
    """Raise unless every selected dataset's license allows redistribution."""
    blocked = sorted(
        key
        for entry in selected.values()
        for key, dataset in entry["datasets"].items()
        if not (dataset_license(entry["generator"], dataset) or {}).get(
            "redistributable"
        )
    )
    if blocked:
        raise ValueError(
            "These standard or shell datasets have no license that allows "
            "redistribution. De-list them or fix their licenses:\n" + "\n".join(blocked)
        )


def unready_keys(datasets: dict[str, dict], manifest: dict) -> list[str]:
    """Selected datasets whose manifest records are missing or stale."""
    return sorted(
        key
        for key, dataset in datasets.items()
        if "digest" not in manifest.get(key, {})
        or manifest[key].get("file") != dataset["file"]
        or manifest[key].get("freshness") != dataset["freshness"]
    )


def cached_file(backend: StorageBackend, key: str, record: dict) -> Path:
    """Return a manifest record's cached HDF5 file, downloading it if needed."""
    prefix = backend.manifest_record_prefix(key, record)
    cache_path = backend.cache_dir / prefix
    if cache_path.exists():
        return cache_path
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    with FileLock(cache_path.with_suffix(".lock")):
        # Another worker may have filled the cache while we waited.
        if not cache_path.exists():
            with tempfile.TemporaryDirectory(
                prefix=".saps-", dir=cache_path.parent
            ) as staging:
                staging_path = Path(staging) / "data.bsp.h5"
                if not backend.download_file(prefix, staging_path):
                    raise RuntimeError(
                        f"Could not download {key} from "
                        f"{backend.uri_for_prefix(prefix)}"
                    )
                if sha256_file(staging_path) != record["digest"]:
                    raise RuntimeError(f"Downloaded {key} does not match its digest")
                staging_path.replace(cache_path)
    return cache_path


def write_zip(
    zip_path: Path, files: dict[str, tuple[Path, str]]
) -> dict[str, dict[str, int]]:
    """Write ``{member name: (path, sha256)}`` into an uncompressed zip.

    Returns each member's byte range in the zip as ``{"offset", "size"}``.
    Members are sorted and carry a fixed timestamp, so the same files always
    give the same zip.
    """
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_STORED) as archive:
        for name in sorted(files):
            path, digest = files[name]
            info = zipfile.ZipInfo(name, date_time=(1980, 1, 1, 0, 0, 0))
            info.external_attr = 0o644 << 16
            # zipfile picks Zip64 headers from the size declared before writing.
            info.file_size = path.stat().st_size
            hasher = hashlib.sha256()
            with path.open("rb") as source, archive.open(info, "w") as target:
                while chunk := source.read(1 << 20):
                    hasher.update(chunk)
                    target.write(chunk)
            if hasher.hexdigest() != digest:
                raise RuntimeError(f"{path} does not match its digest {digest}")
    with zipfile.ZipFile(zip_path) as archive:
        infos = archive.infolist()
    ranges = {}
    with zip_path.open("rb") as raw:
        for info in infos:
            # A member's data follows its 30-byte local header, name, and extra
            # field, whose lengths are the header's last two fields.
            raw.seek(info.header_offset)
            name_length, extra_length = struct.unpack("<HH", raw.read(30)[26:30])
            ranges[info.filename] = {
                "offset": info.header_offset + 30 + name_length + extra_length,
                "size": info.file_size,
            }
    return ranges


def write_json(path: Path, document: dict) -> None:
    with tempfile.TemporaryDirectory(prefix=".saps-", dir=path.parent) as staging:
        staging_path = Path(staging) / path.name
        staging_path.write_text(
            json.dumps(document, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        staging_path.replace(path)


class Zenodo:
    """A minimal client for Zenodo's InvenioRDM REST API."""

    def __init__(self, server: str, token: str):
        self.server = server
        self.session = requests.Session()
        self.session.headers["Authorization"] = f"Bearer {token}"
        # Zenodo asks API clients to send an identifiable User-Agent.
        self.session.headers["User-Agent"] = "saps-upload-zenodo"

    def _send(self, session, method: str, url: str, upload=None, **kwargs):
        for _attempt in range(10):
            if upload is None:
                response = session.request(method, url, **kwargs)
            else:
                with upload.open("rb") as body:
                    response = session.request(method, url, data=body, **kwargs)
            # Zenodo answers 429 when a client exceeds its rate limit.
            if response.status_code != 429:
                return response
            time.sleep(int(response.headers.get("Retry-After", "60")))
        return response

    def request(
        self,
        method: str,
        path: str,
        *,
        json_body: Any = None,
        upload: Path | None = None,
        missing_ok: bool = False,
    ) -> dict | None:
        url = f"{self.server}/api{path}"
        if upload is None:
            response = self._send(
                self.session, method, url, json=json_body, timeout=300
            )
        else:
            response = self._send(
                self.session,
                method,
                url,
                upload=upload,
                headers={"Content-Type": "application/octet-stream"},
                timeout=(60, 3600),
            )
        if missing_ok and response.status_code == 404:
            return None
        if not response.ok:
            raise RuntimeError(
                f"Zenodo {method} {url} failed ({response.status_code}): "
                f"{response.text}"
            )
        return response.json() if response.content else {}

    def read_range(self, url: str, offset: int, size: int) -> bytes:
        """Read part of a public file without credentials, as benchmarks will."""
        response = self._send(
            requests,
            "GET",
            url,
            headers={
                "Range": f"bytes={offset}-{offset + size - 1}",
                "User-Agent": "saps-upload-zenodo",
            },
            timeout=300,
        )
        if response.status_code != 206:
            raise RuntimeError(
                f"Range read of {url} returned {response.status_code}, not 206"
            )
        return response.content


def record_payload(
    generator: dict, datasets: dict[str, dict], commit: str, fallback_creators: list
) -> dict:
    """Build a generator's Zenodo record from its metadata.json entry."""
    creators = []
    for author in generator["authors"] or fallback_creators:
        # Authors read "Name <email>"; Zenodo wants the name in parts.
        given_name, _, family_name = author.split(" <", 1)[0].rpartition(" ")
        person = {"type": "personal", "family_name": family_name}
        if given_name:
            person["given_name"] = given_name
        creators.append({"person_or_org": person})
    licenses = {}
    for dataset in datasets.values():
        license = dataset_license(generator, dataset)
        licenses[license["spdx"]] = license
    rights: list[dict] = []
    for spdx, license in sorted(licenses.items()):
        for identifier in spdx.split(" AND "):
            # Zenodo's license vocabulary uses lowercase SPDX identifiers.
            if identifier.startswith("LicenseRef-"):
                right = {
                    "title": {"en": identifier},
                    "description": {"en": license["ref"]},
                }
            else:
                right = {"id": identifier.lower()}
            if right not in rights:
                rights.append(right)
    name = generator["name"]
    paragraphs = [
        generator["description"],
        generator["notes"],
        (
            f"This record holds the cached datasets of the {name} generator of "
            f"the Sparse Array Programming Suite ({PROJECT_URL}), prepared at "
            f"commit {commit}. {name}.zip holds {len(datasets)} files, each at "
            f"{name}/<dataset>/<sha256>.bsp.h5: a binsparse HDF5 file whose "
            "inputs and ref_outputs groups hold the dataset's tensors. The zip "
            "is uncompressed, so each file is a contiguous byte range of it."
        ),
        *(
            f"License {spdx}: {license['ref']} {license['notes']}"
            for spdx, license in sorted(licenses.items())
        ),
        f"AI disclosure: {generator['ai_disclosure']}"
        if generator.get("ai_disclosure")
        else "",
    ]
    return {
        "access": {"record": "public", "files": "public"},
        "files": {"enabled": True},
        "metadata": {
            "resource_type": {"id": "dataset"},
            "title": f"Sparse Array Programming Suite: {generator['pretty_name']}",
            "publication_date": dt.date.today().isoformat(),
            "publisher": "Zenodo",
            "creators": creators,
            "description": "".join(
                f"<p>{html.escape(paragraph)}</p>"
                for paragraph in paragraphs
                if paragraph
            ),
            "rights": rights,
            "references": [
                {"reference": reference} for reference in generator["references"]
            ],
            "related_identifiers": [
                {
                    "identifier": PROJECT_URL,
                    "scheme": "url",
                    "relation_type": {"id": "issupplementto"},
                    "resource_type": {"id": "software"},
                }
            ],
        },
    }


def publish_generator(
    zenodo: Zenodo,
    backend: StorageBackend,
    entry: dict[str, Any],
    manifest: dict,
    records: dict,
    records_path: Path,
    work_dir: Path,
    payload: dict,
) -> dict:
    """Publish one generator's zip and return its zenodo.json record."""
    name = entry["generator"]["name"]
    zip_name = f"{name}.zip"
    files = {}
    keys = {}
    for key in entry["datasets"]:
        record = manifest[key]
        member = backend.manifest_record_prefix(key, record)
        files[member] = (cached_file(backend, key, record), record["digest"])
        keys[member] = key
    work_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".saps-", dir=work_dir) as staging:
        zip_path = Path(staging) / zip_name
        ranges = write_zip(zip_path, files)
        with zip_path.open("rb") as zip_file:
            md5 = hashlib.file_digest(zip_file, "md5").hexdigest()

        published = records["generators"].get(name, {})
        # Reuse a draft that an interrupted run left behind.
        draft_id = published.get("draft")
        if (
            draft_id is not None
            and zenodo.request("GET", f"/records/{draft_id}/draft", missing_ok=True)
            is None
        ):
            draft_id = None
        if draft_id is None:
            if "record" in published:
                draft = zenodo.request(
                    "POST", f"/records/{published['record']}/versions"
                )
            else:
                draft = zenodo.request("POST", "/records", json_body=payload)
            draft_id = draft["id"]
            records["generators"][name] = {**published, "draft": draft_id}
            write_json(records_path, records)
        zenodo.request("PUT", f"/records/{draft_id}/draft", json_body=payload)
        listing = zenodo.request("GET", f"/records/{draft_id}/draft/files")
        if any(file["key"] == zip_name for file in listing["entries"]):
            zenodo.request("DELETE", f"/records/{draft_id}/draft/files/{zip_name}")
        zenodo.request(
            "POST", f"/records/{draft_id}/draft/files", json_body=[{"key": zip_name}]
        )
        zenodo.request(
            "PUT",
            f"/records/{draft_id}/draft/files/{zip_name}/content",
            upload=zip_path,
        )
        committed = zenodo.request(
            "POST", f"/records/{draft_id}/draft/files/{zip_name}/commit"
        )
        if committed["checksum"] != f"md5:{md5}":
            raise RuntimeError(
                f"Zenodo holds {zip_name} with checksum {committed['checksum']}, "
                f"but the local zip has md5:{md5}"
            )
        record_id = zenodo.request(
            "POST", f"/records/{draft_id}/draft/actions/publish"
        )["id"]

    published = {
        "record": record_id,
        "url": f"{zenodo.server}/api/records/{record_id}/files/{zip_name}/content",
        "datasets": {
            keys[member]: {"digest": files[member][1], **ranges[member]}
            for member in ranges
        },
    }
    records["generators"][name] = published
    write_json(records_path, records)
    return published


def write_locations(
    zenodo: Zenodo, manifest_path: Path, name: str, published: dict
) -> int:
    """Point the generator's manifest records at its published zip.

    A record gets a location only while its digest matches the published file;
    the generator's other records lose theirs. Returns how many records changed.
    """
    with FileLock(manifest_path.with_suffix(".lock")):
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        changed = {}
        for key, record in manifest.items():
            if not key.startswith(f"{name}."):
                continue
            file = published["datasets"].get(key)
            location = None
            if file is not None and record.get("digest") == file["digest"]:
                location = {
                    "url": published["url"],
                    "offset": file["offset"],
                    "size": file["size"],
                }
            if record.get("zenodo") != location:
                changed[key] = location
        if not changed:
            return 0
        # Check one file of the zip before pointing benchmarks at it.
        file = min(published["datasets"].values(), key=lambda file: file["size"])
        data = zenodo.read_range(published["url"], file["offset"], file["size"])
        if hashlib.sha256(data).hexdigest() != file["digest"]:
            raise RuntimeError(f"{published['url']} does not hold the files it should")
        for key, location in changed.items():
            if location is None:
                manifest[key].pop("zenodo", None)
            else:
                manifest[key]["zenodo"] = location
        write_json(manifest_path, manifest)
        return len(changed)


def main(argv: list[str] | None = None, zenodo: Zenodo | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Publish the cached standard and shell datasets to Zenodo, one record "
            "per generator, and point manifest.json at them. Prints the plan "
            "unless --publish is given."
        )
    )
    parser.add_argument(
        "--publish",
        action="store_true",
        help="Upload and publish, then update the manifest. Needs ZENODO_TOKEN.",
    )
    parser.add_argument(
        "--generator",
        action="append",
        default=[],
        help="Only consider this generator (can be passed more than once).",
    )
    parser.add_argument(
        "--server",
        default=ZENODO_SERVER,
        help=(
            f"Zenodo server (default: {ZENODO_SERVER}). To test, use "
            "https://sandbox.zenodo.org with its own token, --manifest and --records."
        ),
    )
    parser.add_argument(
        "--metadata",
        type=Path,
        default=Path("metadata.json"),
        help="Metadata input path (default: metadata.json).",
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        help="Manifest to read and update (default: SAPS_MANIFEST_PATH or "
        "manifest.json; required with another --server).",
    )
    parser.add_argument(
        "--records",
        type=Path,
        help="Published Zenodo records (default: zenodo.json; required with "
        "another --server).",
    )
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=Path(os.environ.get("SAPS_CACHE_DIR") or DEFAULT_CACHE_DIR),
        help=f"Dataset cache (default: SAPS_CACHE_DIR or {DEFAULT_CACHE_DIR}).",
    )
    parser.add_argument(
        "--work-dir",
        type=Path,
        default=Path(".saps/outputs/zenodo"),
        help="Where to write zips before upload (default: .saps/outputs/zenodo).",
    )
    args = parser.parse_args(argv)

    # Keep test uploads from writing sandbox URLs into the committed files.
    if args.server != ZENODO_SERVER and (args.manifest is None or args.records is None):
        parser.error(
            f"--manifest and --records are required with --server {args.server}"
        )
    manifest_path = args.manifest or Path(
        os.environ.get("SAPS_MANIFEST_PATH") or "manifest.json"
    )
    records_path = args.records or Path("zenodo.json")
    records = (
        json.loads(records_path.read_text(encoding="utf-8"))
        if records_path.exists()
        else {"server": args.server, "generators": {}}
    )
    if records["server"] != args.server:
        parser.error(f"{records_path} lists records of {records['server']}")
    metadata = json.loads(args.metadata.read_text(encoding="utf-8"))
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    selected = select_datasets(metadata)
    unknown = sorted(set(args.generator) - selected.keys())
    if unknown:
        parser.error(f"no standard or shell datasets to publish for {unknown}")
    if args.generator:
        selected = {name: selected[name] for name in args.generator}
    check_redistributable(selected)

    if args.publish and zenodo is None:
        token = os.environ.get("ZENODO_TOKEN")
        if not token:
            parser.error("--publish needs a Zenodo access token in ZENODO_TOKEN")
        zenodo = Zenodo(args.server, token)
    backend = build_storage_backend(
        manifest_path=manifest_path, cache_dir=args.cache_dir
    )
    commit = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=repo_root(),
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    pyproject = tomllib.loads((repo_root() / "pyproject.toml").read_text())
    # Records of generators that list no authors credit the project's authors.
    fallback_creators = [author["name"] for author in pyproject["project"]["authors"]]

    not_ready = 0
    for name in sorted(selected):
        entry = selected[name]
        datasets = entry["datasets"]
        unready = unready_keys(datasets, manifest)
        if unready:
            not_ready += 1
            print(
                f"{name}: not ready; {len(unready)} of {len(datasets)} datasets "
                f"are missing from the manifest or stale, such as {unready[0]}"
            )
            continue
        published = records["generators"].get(name, {})
        digests = {key: manifest[key]["digest"] for key in datasets}
        if {
            key: file["digest"] for key, file in published.get("datasets", {}).items()
        } == digests:
            print(f"{name}: up to date in record {published['record']}")
        else:
            action = (
                f"new version of record {published['record']}"
                if "record" in published
                else "new record"
            )
            print(f"{name}: {len(datasets)} datasets, {action}")
            if not args.publish:
                continue
            payload = record_payload(
                entry["generator"], datasets, commit, fallback_creators
            )
            published = publish_generator(
                zenodo,
                backend,
                entry,
                manifest,
                records,
                records_path,
                args.work_dir,
                payload,
            )
            print(f"{name}: published record {published['record']}")
        if args.publish:
            changed = write_locations(zenodo, manifest_path, name, published)
            if changed:
                print(f"{name}: updated {changed} manifest locations")
    if not_ready:
        print(
            f"{not_ready} generators are not ready; refresh the cache with "
            "./bin/run_benchmark.py --cache-datasets first."
        )
    return 1 if not_ready else 0


if __name__ == "__main__":
    raise SystemExit(main())
