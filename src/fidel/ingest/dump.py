"""Find, download and read a dated Wikipedia dump.

We never use "latest": the newest dated dump whose pages-articles job is done is resolved
once, and its date, URL, size and SHA-1 (as published by the dumps site in dumpstatus.json)
are recorded, so the corpus can be rebuilt byte for byte.
"""

from __future__ import annotations

import bz2
import hashlib
import json
import re
import urllib.request
from collections.abc import Iterator
from dataclasses import asdict, dataclass
from pathlib import Path
from xml.etree import ElementTree

DUMPS = "https://dumps.wikimedia.org"
# A generic client name: no personal contact details in requests to outside services.
USER_AGENT = "fidel-wiki-fetch/0.1 (Amharic search research)"
JOB = "articlesdump"


@dataclass(frozen=True)
class DumpInfo:
    wiki: str
    date: str  # YYYYMMDD
    file: str
    url: str
    size: int
    sha1: str  # from the dumps site's dumpstatus.json

    def to_dict(self) -> dict:
        return asdict(self)


def _get(url: str) -> bytes:
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(request, timeout=60) as response:
        return response.read()


def dump_dates(index_html: str) -> list[str]:
    """Dated dump folders (YYYYMMDD) listed on a wiki's dump index page, newest first."""
    return sorted(set(re.findall(r'href="(\d{8})/"', index_html)), reverse=True)


def articles_file(wiki: str, date: str, status: dict) -> DumpInfo | None:
    """The pages-articles file of one dated dump, if that job is done."""
    job = status.get("jobs", {}).get(JOB, {})
    if job.get("status") != "done":
        return None
    name = f"{wiki}-{date}-pages-articles.xml.bz2"
    meta = job.get("files", {}).get(name)
    if not meta or not meta.get("sha1"):
        return None
    return DumpInfo(wiki, date, name, DUMPS + meta["url"], int(meta["size"]), meta["sha1"])


def resolve_dump(wiki: str = "amwiki", date: str | None = None) -> DumpInfo:
    """The given dated dump, or the newest one whose pages-articles file is complete."""
    dates = [date] if date else dump_dates(_get(f"{DUMPS}/{wiki}/").decode("utf-8"))
    for candidate in dates:
        status = json.loads(_get(f"{DUMPS}/{wiki}/{candidate}/dumpstatus.json"))
        info = articles_file(wiki, candidate, status)
        if info:
            return info
        if date:
            raise SystemExit(f"{wiki} {date}: pages-articles dump is not complete")
    raise SystemExit(f"no complete pages-articles dump found for {wiki}")


def file_hash(path: Path, algorithm: str) -> str:
    digest = hashlib.new(algorithm)
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def download(info: DumpInfo, directory: Path) -> Path:
    """Download the dump into directory (skipped if a verified copy is there); check SHA-1."""
    from tqdm import tqdm

    directory.mkdir(parents=True, exist_ok=True)
    path = directory / info.file
    if path.exists() and path.stat().st_size == info.size and file_hash(path, "sha1") == info.sha1:
        print(f"{path.name}: already downloaded, SHA-1 verified")
        return path
    partial = path.with_suffix(path.suffix + ".part")
    request = urllib.request.Request(info.url, headers={"User-Agent": USER_AGENT})
    with (
        urllib.request.urlopen(request, timeout=60) as response,
        partial.open("wb") as out,
        tqdm(total=info.size, unit="B", unit_scale=True, desc=info.file) as bar,
    ):
        for block in iter(lambda: response.read(1 << 16), b""):
            out.write(block)
            bar.update(len(block))
    actual = file_hash(partial, "sha1")
    if actual != info.sha1:
        partial.unlink()
        raise SystemExit(f"{info.file}: SHA-1 {actual} does not match published {info.sha1}")
    partial.replace(path)
    print(f"{path.name}: downloaded, SHA-1 verified")
    return path


@dataclass
class Page:
    page_id: int
    title: str
    namespace: int
    redirect: bool
    revision_id: int
    timestamp: str
    text: str


def _local(tag: str) -> str:
    return tag.rsplit("}", 1)[-1]


def iter_pages(path: Path) -> Iterator[Page]:
    """Stream every page of a pages-articles XML dump (.xml or .xml.bz2)."""
    opener = bz2.open if path.suffix == ".bz2" else open
    with opener(path, "rb") as f:
        for _, element in ElementTree.iterparse(f, events=("end",)):
            if _local(element.tag) != "page":
                continue
            fields = {"redirect": False}
            for child in element:
                name = _local(child.tag)
                if name in ("title", "ns", "id"):
                    fields[name] = child.text or ""
                elif name == "redirect":
                    fields["redirect"] = True
                elif name == "revision":
                    for part in child:
                        part_name = _local(part.tag)
                        if part_name in ("id", "timestamp", "text"):
                            fields["rev_" + part_name] = part.text or ""
            yield Page(
                page_id=int(fields["id"]),
                title=fields["title"],
                namespace=int(fields["ns"]),
                redirect=fields["redirect"],
                revision_id=int(fields.get("rev_id") or 0),
                timestamp=fields.get("rev_timestamp", ""),
                text=fields.get("rev_text", ""),
            )
            element.clear()
