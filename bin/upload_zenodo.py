#!/usr/bin/env python3
"""Publish cached SAPS datasets to Zenodo, one record per generator.

A dataset is published when its generator is cacheable and its tags name the
standard or shell suite but not standard-long. Each generator's record holds:

- ``<generator>.zip``: the generator's cached HDF5 files, uncompressed, each at
  its storage path ``<generator>/<dataset>/<sha256>.bsp.h5``, so unzipping every
  record into the cache directory fills the cache.
- ``<generator>.index.json``: each storage path's byte range in the zip, as
  ``{"offset", "size"}``, so one dataset can be read without the whole zip.

Records belong to the Zenodo community https://zenodo.org/communities/array/,
which is where the uploader and the freshness tests find them: each record's
keyword ``saps-generator:<generator>`` names its generator. A record's version
is the SHA-256 of its storage paths, sorted and each followed by a newline. The
paths hold the SHA-256 of each file, so the manifest determines each
generator's version, and the version changes exactly when the data does. The
manifest is only read.

For each generator, the uploader:

1. Asserts that every selected dataset's license allows redistribution.
2. Skips the generator unless every selected dataset has a manifest record
   that is fresh against metadata.json.
3. Skips the generator if the latest version of its record in the community
   has the version of its datasets.
4. Otherwise finds each cached file, downloading it through the storage
   backend if needed, writes the zip and index, publishes them as a new
   version of the generator's record (or as a new record in the community),
   and reads them back.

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
from saps.zenodo import ZENODO_COMMUNITY, ZENODO_SERVER

# Records belong to this community, https://zenodo.org/communities/array/.
COMMUNITY = ZENODO_COMMUNITY
PROJECT_URL = (
    "https://github.com/SparseArrayProgrammingSuite/SparseArrayProgrammingSuite"
)


def select_datasets(metadata: dict) -> dict[str, dict[str, Any]]:
    """Group the datasets to publish by generator name.

    Returns ``{generator name: {"generator": ..., "source": ..., "datasets":
    {key: ...}}}``, where each key is the dataset's manifest key, and
    ``source`` is the generator whose datasets a reference generator
    ``<source>_reference`` wraps, or None. A dataset's tags include the suites
    it inherits from its generator and benchmark.
    """
    generators = {
        generator["name"]: generator
        for benchmark in metadata["benchmarks"]
        for generator in benchmark["generators"]
    }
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
                name = generator["name"]
                source = None
                if name.endswith("_reference"):
                    source = generators.get(name.removesuffix("_reference"))
                entry = selected.setdefault(
                    name, {"generator": generator, "source": source, "datasets": {}}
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


def record_version(paths: list[str]) -> str:
    """The SHA-256 of storage paths, sorted and each followed by a newline.

    For a record, this is what ``unzip -Z1 <zip> | LC_ALL=C sort | sha256sum``
    prints.
    """
    listing = "".join(f"{path}\n" for path in sorted(paths))
    return hashlib.sha256(listing.encode()).hexdigest()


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

    def __init__(self, server: str, token: str | None = None):
        """Without a token, the client can only read public records."""
        self.server = server
        self.session = requests.Session()
        if token is not None:
            self.session.headers["Authorization"] = f"Bearer {token}"
        # Zenodo asks API clients to send an identifiable User-Agent.
        self.session.headers["User-Agent"] = "saps-upload-zenodo"
        # Without this, Zenodo describes records in its legacy format, which
        # lacks their communities.
        self.session.headers["Accept"] = "application/vnd.inveniordm.v1+json"

    def _send(self, session, method: str, url: str, upload=None, **kwargs):
        dropped = 0
        for _attempt in range(10):
            try:
                if upload is None:
                    response = session.request(method, url, **kwargs)
                else:
                    with upload.open("rb") as body:
                        response = session.request(method, url, data=body, **kwargs)
            except requests.ConnectionError:
                # Zenodo can drop a connection, as during an upload of tens of
                # GB. Only a POST, which could create a second draft, is not
                # safe to repeat.
                dropped += 1
                if method == "POST" or dropped > 3:
                    raise
                time.sleep(60 * dropped)
                continue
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
    ) -> dict:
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
        if not response.ok:
            raise RuntimeError(
                f"Zenodo {method} {url} failed ({response.status_code}): "
                f"{response.text}"
            )
        return response.json() if response.content else {}

    def read(
        self, record: str, key: str, offset: int | None = None, size: int = 0
    ) -> bytes:
        """Read a public file of a record, or ``size`` bytes of it from ``offset``.

        Reads without credentials, as benchmarks will.
        """
        url = f"{self.server}/api/records/{record}/files/{key}/content"
        headers = {"User-Agent": "saps-upload-zenodo"}
        if offset is not None:
            headers["Range"] = f"bytes={offset}-{offset + size - 1}"
        response = self._send(requests, "GET", url, headers=headers, timeout=300)
        expected = 200 if offset is None else 206
        if response.status_code != expected:
            raise RuntimeError(
                f"GET {url} returned {response.status_code}, not {expected}"
            )
        return response.content


def community_records(zenodo: Zenodo, community: str) -> dict[str, dict]:
    """Map each generator to the latest version of its record in the community.

    A record names its generator with the keyword ``saps-generator:<generator>``.
    """
    records: dict[str, dict] = {}
    page = 1
    while True:
        # Zenodo serves at most 25 records a page without a token.
        response = zenodo.request(
            "GET", f"/communities/{community}/records?size=25&page={page}"
        )
        hits = response["hits"]["hits"]
        for hit in hits:
            for subject in hit["metadata"].get("subjects", []):
                prefix, _, name = subject["subject"].partition(":")
                if prefix != "saps-generator":
                    continue
                if name in records:
                    raise RuntimeError(
                        f"Records {records[name]['id']} and {hit['id']} of "
                        f"community {community} both hold {name}"
                    )
                records[name] = hit
        if not hits or page * 25 >= response["hits"]["total"]:
            return records
        page += 1


def unpublished(
    selected: dict[str, dict[str, Any]],
    manifest: dict,
    published: dict[str, dict],
    backend: StorageBackend,
) -> list[str]:
    """Describe the generators whose data their Zenodo records lack.

    ``published`` is what `community_records` returns. Empty when the latest
    version of every selected generator's record has the version of its
    datasets' current files, as after a successful --publish.
    """
    problems = []
    for name, entry in sorted(selected.items()):
        if unready_keys(entry["datasets"], manifest):
            problems.append(f"{name}: datasets are missing from the manifest or stale")
            continue
        paths = [
            backend.manifest_record_prefix(key, manifest[key])
            for key in entry["datasets"]
        ]
        if name not in published:
            problems.append(f"{name}: never published")
        elif published[name]["metadata"].get("version") != record_version(paths):
            problems.append(f"{name}: record {published[name]['id']} holds other data")
    return problems


def verify_record(zenodo: Zenodo, name: str, record: dict) -> list[str]:
    """Read a published record back and describe what is wrong with it.

    ``record`` is the record as Zenodo describes it. Checks that the record's
    index lists the files of its version, and that one file in its zip
    matches the digest in its path.
    """
    version = record["metadata"].get("version")
    index = json.loads(zenodo.read(record["id"], f"{name}.index.json"))
    if record_version(list(index)) != version:
        return [f"{name}: the index of record {record['id']} lists other files"]
    path, location = min(index.items(), key=lambda item: item[1]["size"])
    data = zenodo.read(
        record["id"], f"{name}.zip", location["offset"], location["size"]
    )
    # Storage paths end in "<sha256>.bsp.h5".
    if hashlib.sha256(data).hexdigest() != path.rsplit("/", 1)[1].split(".", 1)[0]:
        return [f"{name}: record {record['id']} holds the wrong bytes for {path}"]
    return []


def _html_paragraphs(paragraphs: list[str]) -> str:
    return "".join(f"<p>{html.escape(text)}</p>" for text in paragraphs if text)


def record_payload(
    entry: dict[str, Any],
    paths: list[str],
    creators: list[str],
) -> dict:
    """Build a generator's Zenodo record from its `select_datasets` entry.

    ``paths`` are the storage paths of the files in the generator's zip, and
    ``creators`` the names of the record's creators. The authors of the
    generator, and of the generator a reference generator wraps, are credited
    in the record's attribution, and their references are its references.
    """
    generator, datasets = entry["generator"], entry["datasets"]
    generators = [generator, *([entry["source"]] if entry.get("source") else [])]
    people = []
    for creator in creators:
        given_name, _, family_name = creator.rpartition(" ")
        person = {"type": "personal", "family_name": family_name}
        if given_name:
            person["given_name"] = given_name
        people.append({"person_or_org": person})
    # Authors read "Name <email>"; the record names them without their email.
    authors = list(
        dict.fromkeys(
            author.split(" <", 1)[0]
            for each in generators
            for author in each["authors"]
        )
    )
    references = list(
        dict.fromkeys(
            reference for each in generators for reference in each["references"]
        )
    )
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
    about = [
        generator["description"],
        generator["notes"],
        (
            f"This record holds the cached datasets of the {name} generator of "
            f"the Sparse Array Programming Suite ({PROJECT_URL}). {name}.zip "
            f"holds {len(datasets)} files, each at "
            f"{name}/<dataset>/<sha256>.bsp.h5: a binsparse HDF5 file whose "
            "inputs and ref_outputs groups hold the dataset's tensors. The zip "
            f"is uncompressed, and {name}.index.json gives each file's offset "
            "and size in it, so one dataset can be read without the whole zip."
        ),
        (
            "The record's version is the SHA-256 of the zip's file names, "
            "sorted and each followed by a newline "
            f"(unzip -Z1 {name}.zip | LC_ALL=C sort | sha256sum). The names hold "
            "the SHA-256 of each file's contents, so the version changes exactly "
            "when a file does."
        ),
    ]
    attribution = [
        *(
            f"License {spdx}: {license['ref']} {license['notes']}"
            for spdx, license in sorted(licenses.items())
        ),
        (
            f"The code that generated this data was written by {', '.join(authors)} "
            "for the Sparse Array Programming Suite."
            if authors
            else ""
        ),
        (
            "When you use this data, follow the attribution terms of its "
            "licenses above"
            + (" and cite the related references below." if references else ".")
        ),
    ]
    description = (
        _html_paragraphs(about) + "<h2>Attribution</h2>" + _html_paragraphs(attribution)
    )
    if references:
        description += (
            "<h2>Related references</h2><ul>"
            + "".join(f"<li>{html.escape(reference)}</li>" for reference in references)
            + "</ul>"
        )
    if generator.get("ai_disclosure"):
        description += _html_paragraphs(
            [f"AI disclosure: {generator['ai_disclosure']}"]
        )
    return {
        "access": {"record": "public", "files": "public"},
        "files": {"enabled": True},
        "metadata": {
            "resource_type": {"id": "dataset"},
            "title": f"Sparse Array Programming Suite: {generator['pretty_name']}",
            # Versions are content hashes, not saps releases: a generator's
            # record gets a new version only when its data changes.
            "version": record_version(paths),
            "publication_date": dt.date.today().isoformat(),
            "publisher": "Zenodo",
            "creators": people,
            "description": description,
            "rights": rights,
            # The uploader finds a generator's record by this keyword.
            "subjects": [{"subject": f"saps-generator:{name}"}],
            "references": [{"reference": reference} for reference in references],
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
    latest: dict | None,
    community: str,
    work_dir: Path,
    payload: dict,
) -> dict:
    """Publish one generator's zip and index; return the published record.

    The record becomes a new version of ``latest``, the generator's record in
    the community, or else a new record that joins the community with ID
    ``community``.
    """
    name = entry["generator"]["name"]
    files = {}
    for key in entry["datasets"]:
        record = manifest[key]
        path = backend.manifest_record_prefix(key, record)
        files[path] = (cached_file(backend, key, record), record["digest"])
    work_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".saps-", dir=work_dir) as staging:
        uploads = {
            f"{name}.zip": Path(staging) / f"{name}.zip",
            f"{name}.index.json": Path(staging) / f"{name}.index.json",
        }
        ranges = write_zip(uploads[f"{name}.zip"], files)
        write_json(uploads[f"{name}.index.json"], ranges)

        if latest is None:
            draft_id = zenodo.request("POST", "/records", json_body=payload)["id"]
        else:
            # Zenodo returns the pending draft of a new version, if an
            # interrupted run left one.
            draft_id = zenodo.request("POST", f"/records/{latest['id']}/versions")["id"]
        zenodo.request("PUT", f"/records/{draft_id}/draft", json_body=payload)
        listing = zenodo.request("GET", f"/records/{draft_id}/draft/files")
        for file in listing["entries"]:
            if file["key"] in uploads:
                zenodo.request(
                    "DELETE", f"/records/{draft_id}/draft/files/{file['key']}"
                )
        zenodo.request(
            "POST",
            f"/records/{draft_id}/draft/files",
            json_body=[{"key": key} for key in uploads],
        )
        for key, path in uploads.items():
            started = time.monotonic()
            zenodo.request(
                "PUT", f"/records/{draft_id}/draft/files/{key}/content", upload=path
            )
            elapsed = time.monotonic() - started
            size = path.stat().st_size
            print(
                f"{name}: uploaded {key}, {size / 1e9:.2f} GB in {elapsed / 60:.1f} "
                f"minutes ({size / 1e6 / max(elapsed, 1e-9):.1f} MB/s)",
                flush=True,
            )
            committed = zenodo.request(
                "POST", f"/records/{draft_id}/draft/files/{key}/commit"
            )
            with path.open("rb") as file:
                md5 = hashlib.file_digest(file, "md5").hexdigest()
            if committed["checksum"] != f"md5:{md5}":
                raise RuntimeError(
                    f"Zenodo holds {key} with checksum {committed['checksum']}, "
                    f"but the local file has md5:{md5}"
                )
        record = zenodo.request("POST", f"/records/{draft_id}/draft/actions/publish")

    problems = verify_record(zenodo, name, record)
    if problems:
        raise RuntimeError("\n".join(problems))
    # New versions inherit their record's communities; a new record must join,
    # or the next run would not find it and would publish a second one.
    if latest is None:
        response = zenodo.request(
            "POST",
            f"/records/{record['id']}/communities",
            json_body={"communities": [{"id": community}]},
        )
        statuses = [
            processed.get("request", {}).get("status")
            for processed in response.get("processed", [])
        ]
        if statuses != ["accepted"]:
            raise RuntimeError(
                f"{name}: record {record['id']} is published, but its inclusion "
                f"in the community is {statuses or response.get('errors')}. "
                "Have a curator accept it before running again."
            )
    return record


def main(argv: list[str] | None = None, zenodo: Zenodo | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Publish the cached standard and shell datasets to a Zenodo community, "
            "one record per generator. Prints the plan unless --publish is given."
        )
    )
    parser.add_argument(
        "--publish",
        action="store_true",
        help="Upload and publish. Needs ZENODO_TOKEN.",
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
            "https://sandbox.zenodo.org with its own token and --community."
        ),
    )
    parser.add_argument(
        "--community",
        default=COMMUNITY,
        help=f"Zenodo community that holds the records (default: {COMMUNITY}).",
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
        default=Path(os.environ.get("SAPS_MANIFEST_PATH") or "manifest.json"),
        help="Manifest to read (default: SAPS_MANIFEST_PATH or manifest.json).",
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

    metadata = json.loads(args.metadata.read_text(encoding="utf-8"))
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    selected = select_datasets(metadata)
    unknown = sorted(set(args.generator) - selected.keys())
    if unknown:
        parser.error(f"no standard or shell datasets to publish for {unknown}")
    if args.generator:
        selected = {name: selected[name] for name in args.generator}
    check_redistributable(selected)

    if zenodo is None:
        token = os.environ.get("ZENODO_TOKEN")
        if args.publish and not token:
            parser.error("--publish needs a Zenodo access token in ZENODO_TOKEN")
        zenodo = Zenodo(args.server, token)
    community = zenodo.request("GET", f"/communities/{args.community}")["id"]
    published = community_records(zenodo, args.community)
    # The records are made from the datasets' uploads, never from Zenodo.
    backend = build_storage_backend(
        os.getenv("REMOTE_STORAGE_BACKEND") or "s3",
        manifest_path=args.manifest,
        cache_dir=args.cache_dir,
    )
    pyproject = tomllib.loads((repo_root() / "pyproject.toml").read_text())
    # The project's authors create every record; the generators' authors are
    # credited in each record's attribution.
    creators = [author["name"] for author in pyproject["project"]["authors"]]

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
        paths = [backend.manifest_record_prefix(key, manifest[key]) for key in datasets]
        latest = published.get(name)
        if latest is not None and latest["metadata"].get("version") == record_version(
            paths
        ):
            print(f"{name}: up to date in record {latest['id']}")
            continue
        action = (
            f"new version of record {latest['id']}"
            if latest is not None
            else "new record"
        )
        print(f"{name}: {len(datasets)} datasets, {action}")
        if not args.publish:
            continue
        payload = record_payload(entry, paths, creators)
        record = publish_generator(
            zenodo,
            backend,
            entry,
            manifest,
            latest,
            community,
            args.work_dir,
            payload,
        )
        print(f"{name}: published record {record['id']}")
    if not_ready:
        print(
            f"{not_ready} generators are not ready; refresh the cache with "
            "./bin/run_benchmark.py --cache-datasets first."
        )
    return 1 if not_ready else 0


if __name__ == "__main__":
    raise SystemExit(main())
