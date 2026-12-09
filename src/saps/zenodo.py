"""Read the dataset records that bin/upload_zenodo.py publishes to Zenodo.

Each generator's record holds ``<generator>.zip``, an uncompressed zip of its
datasets at their storage paths, and ``<generator>.index.json``, which gives
each storage path's ``{"offset", "size"}`` in the zip, so one dataset can be
read with a range request. A record names its generator with the keyword
``saps-generator:<generator>``, and belongs to the community. This module uses
only the standard library, so it adds no dependency to dataset freshness.
"""

from __future__ import annotations

import json
import shutil
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

ZENODO_SERVER = "https://zenodo.org"
# Records belong to this community, https://zenodo.org/communities/array/.
ZENODO_COMMUNITY = "array"


def _open(url: str, headers: dict[str, str] | None = None):
    request = urllib.request.Request(
        url,
        # Zenodo asks API clients to send an identifiable User-Agent.
        headers={"User-Agent": "saps-zenodo-storage", **(headers or {})},
    )
    for _attempt in range(5):
        try:
            return urllib.request.urlopen(request, timeout=300)
        except urllib.error.HTTPError as error:
            # Zenodo answers 429 when a client exceeds its rate limit.
            if error.code != 429:
                raise
            time.sleep(int(error.headers.get("Retry-After", "60")))
    return urllib.request.urlopen(request, timeout=300)


def generator_records(server: str, community: str, generator: str) -> list[dict]:
    """Every version of a generator's record in the community, newest first."""
    query = urllib.parse.urlencode(
        {
            "q": f'metadata.subjects.subject:"saps-generator:{generator}"',
            "allversions": "true",
            "sort": "newest",
            # Zenodo serves at most 25 records a page without a token.
            "size": 25,
        }
    )
    records: list[dict] = []
    url: str | None = f"{server}/api/communities/{community}/records?{query}"
    while url:
        # Without this, Zenodo describes records in its legacy format, which
        # lacks their keywords. File downloads must not send it.
        with _open(url, {"Accept": "application/vnd.inveniordm.v1+json"}) as response:
            page = json.load(response)
        records.extend(
            hit
            for hit in page["hits"]["hits"]
            if any(
                subject["subject"] == f"saps-generator:{generator}"
                for subject in hit["metadata"].get("subjects", [])
            )
        )
        url = page.get("links", {}).get("next")
    return records


def read_index(server: str, record_id: str, generator: str) -> dict[str, Any]:
    """A record's map from storage path to byte range in its zip."""
    url = f"{server}/api/records/{record_id}/files/{generator}.index.json/content"
    with _open(url) as response:
        return json.load(response)


def download_range(
    server: str, record_id: str, key: str, offset: int, size: int, path: Path
) -> None:
    """Write ``size`` bytes of a record's file ``key``, from ``offset``, to ``path``."""
    url = f"{server}/api/records/{record_id}/files/{key}/content"
    headers = {"Range": f"bytes={offset}-{offset + size - 1}"}
    with _open(url, headers) as response, path.open("wb") as file:
        if response.status != 206:
            raise OSError(f"GET {url} returned {response.status}, not 206")
        shutil.copyfileobj(response, file, 1024 * 1024)
    if path.stat().st_size != size:
        raise OSError(f"GET {url} returned {path.stat().st_size} bytes, not {size}")
