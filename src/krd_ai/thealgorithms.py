"""Collect a pinned, MIT-governed Python algorithm repository as provenance JSONL."""
from __future__ import annotations

import argparse
import io
import json
import re
import urllib.request
import zipfile
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
from typing import Any

REPOSITORY = "TheAlgorithms/Python"
PINNED_COMMIT = "9059f70e80e3be3c987b9e7c20d63f5053b0d440"
ARCHIVE_URL = f"https://codeload.github.com/{REPOSITORY}/zip/{PINNED_COMMIT}"
RAW_BASE_URL = f"https://raw.githubusercontent.com/{REPOSITORY}/{PINNED_COMMIT}"
MAX_ARCHIVE_BYTES = 30 * 1024 * 1024
MAX_SOURCE_FILE_BYTES = 200_000
EXCLUDED_PARTS = {"tests", "scripts", "docs", ".github", ".devcontainer"}


def _license_header_is_mit(source: str) -> bool:
    """Reject explicit SPDX headers that conflict with the repository MIT grant."""
    header = "\n".join(source.splitlines()[:40])
    identifiers = re.findall(
        r"SPDX-License-Identifier:\s*([^\r\n*]+)", header, flags=re.IGNORECASE
    )
    return all(identifier.strip() == "MIT" for identifier in identifiers)


def collect_archive_records(
    archive_bytes: bytes, retrieved_at: str | None = None
) -> tuple[list[dict[str, Any]], bytes, bytes]:
    """Extract eligible Python sources and return records plus the two license documents."""
    if len(archive_bytes) > MAX_ARCHIVE_BYTES:
        raise ValueError("Repository archive exceeds the 30 MiB safety limit")
    try:
        archive = zipfile.ZipFile(io.BytesIO(archive_bytes))
    except zipfile.BadZipFile as error:
        raise ValueError("Downloaded repository is not a valid ZIP archive") from error

    with archive:
        bad_member = archive.testzip()
        if bad_member:
            raise ValueError(f"Repository ZIP CRC check failed: {bad_member}")
        members: dict[str, zipfile.ZipInfo] = {}
        for info in archive.infolist():
            if info.is_dir():
                continue
            path = PurePosixPath(info.filename)
            if path.is_absolute() or ".." in path.parts:
                raise ValueError(f"Unsafe archive path: {info.filename}")
            if info.file_size > MAX_SOURCE_FILE_BYTES and path.suffix == ".py":
                continue
            members[str(path)] = info

        license_paths = [name for name in members if name.endswith("/LICENSE.md")]
        contribution_paths = [name for name in members if name.endswith("/CONTRIBUTING.md")]
        if len(license_paths) != 1 or len(contribution_paths) != 1:
            raise ValueError("Expected exactly one repository LICENSE.md and CONTRIBUTING.md")
        license_text = archive.read(members[license_paths[0]]).decode("utf-8")
        contribution_text = archive.read(members[contribution_paths[0]]).decode("utf-8")
        if "MIT License" not in license_text:
            raise ValueError("Pinned repository LICENSE.md does not declare MIT")
        if not re.search(r"distributed under the \\[?MIT License", contribution_text, flags=re.IGNORECASE):
            raise ValueError("Contribution terms do not confirm merged work is MIT-licensed")

        timestamp = retrieved_at or datetime.now(timezone.utc).isoformat()
        records: list[dict[str, Any]] = []
        root_prefix = license_paths[0].split("/", 1)[0] + "/"
        for name, info in sorted(members.items()):
            if not name.startswith(root_prefix) or not name.endswith(".py"):
                continue
            path = PurePosixPath(name[len(root_prefix):])
            if not path.parts or any(part in EXCLUDED_PARTS for part in path.parts):
                continue
            if path.name == "__init__.py" or info.file_size == 0:
                continue
            if info.file_size > MAX_SOURCE_FILE_BYTES:
                continue
            try:
                source = archive.read(info).decode("utf-8")
            except UnicodeDecodeError:
                continue
            if not source.strip() or not _license_header_is_mit(source):
                continue
            source_url = f"{RAW_BASE_URL}/{path.as_posix()}"
            records.append({
                "text": source,
                "source_url": source_url,
                "license": "MIT",
                "language": "python",
                "source_name": "TheAlgorithms/Python",
                "retrieved_at": timestamp,
                "repository_commit": PINNED_COMMIT,
                "repository_path": path.as_posix(),
            })

    if not records:
        raise ValueError("No eligible Python source files were found in the pinned archive")
    return records, license_text.encode("utf-8"), contribution_text.encode("utf-8")


def download_archive(timeout: int = 45) -> bytes:
    """Download only the fixed commit archive; refuse redirects outside GitHub."""
    request = urllib.request.Request(
        ARCHIVE_URL,
        headers={"User-Agent": "KRD-AI-Dataset-Collector/0.1"},
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        final_url = response.geturl()
        if not final_url.startswith("https://codeload.github.com/"):
            raise ValueError(f"Unexpected archive redirect destination: {final_url}")
        data = response.read(MAX_ARCHIVE_BYTES + 1)
    if len(data) > MAX_ARCHIVE_BYTES:
        raise ValueError("Downloaded repository archive exceeds the 30 MiB safety limit")
    return data


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default="data/raw/thealgorithms_python.jsonl")
    parser.add_argument("--evidence-dir", default="data/raw/thealgorithms_evidence")
    args = parser.parse_args()

    records, license_text, contribution_text = collect_archive_records(download_archive())
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        "".join(json.dumps(item, ensure_ascii=False) + "\n" for item in records),
        encoding="utf-8",
    )
    evidence = Path(args.evidence_dir)
    evidence.mkdir(parents=True, exist_ok=True)
    (evidence / "LICENSE.md").write_bytes(license_text)
    (evidence / "CONTRIBUTING.md").write_bytes(contribution_text)
    summary = {
        "repository": REPOSITORY,
        "commit": PINNED_COMMIT,
        "accepted_python_files": len(records),
        "license": "MIT",
        "raw_jsonl": str(output),
        "evidence_directory": str(evidence),
        "note": "MIT is based on the pinned repository license and contribution terms; explicit non-MIT SPDX headers are rejected.",
    }
    (evidence / "collection_report.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
