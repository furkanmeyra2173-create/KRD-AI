"""Validate the four-file Python documentation corpus ZIP before training."""
from __future__ import annotations

import argparse
import hashlib
import json
import zipfile
from pathlib import Path, PurePosixPath
from typing import Any

REQUIRED_FILES = {
    "python_docs.jsonl",
    "python_docs_corpus.txt",
    "python_docs_report.json",
    "python_docs_manifest.jsonl",
}
OFFICIAL_DOCS_PREFIX = "https://docs.python.org/3/"


def _read_jsonl(data: bytes, filename: str) -> list[dict[str, Any]]:
    try:
        lines = data.decode("utf-8").splitlines()
    except UnicodeDecodeError as error:
        raise ValueError(f"{filename} is not valid UTF-8") from error
    records: list[dict[str, Any]] = []
    for line_number, line in enumerate(lines, start=1):
        if not line.strip():
            raise ValueError(f"{filename}:{line_number} is blank")
        try:
            item = json.loads(line)
        except json.JSONDecodeError as error:
            raise ValueError(f"{filename}:{line_number} is invalid JSON") from error
        if not isinstance(item, dict):
            raise ValueError(f"{filename}:{line_number} must be a JSON object")
        records.append(item)
    return records


def validate_archive(archive_path: str | Path) -> dict[str, Any]:
    """Check ZIP integrity, exact file set, provenance, hashes and corpus consistency."""
    path = Path(archive_path)
    if not path.is_file():
        raise ValueError(f"Archive does not exist: {path}")

    try:
        archive = zipfile.ZipFile(path)
    except (OSError, zipfile.BadZipFile) as error:
        raise ValueError(f"Not a readable ZIP archive: {path}") from error

    with archive:
        bad_member = archive.testzip()
        if bad_member:
            raise ValueError(f"ZIP CRC check failed for: {bad_member}")

        infos = [item for item in archive.infolist() if not item.is_dir()]
        names = [item.filename for item in infos]
        if len(names) != len(set(names)):
            raise ValueError("ZIP contains duplicate file names")
        for name in names:
            member_path = PurePosixPath(name)
            if member_path.is_absolute() or ".." in member_path.parts or len(member_path.parts) != 1:
                raise ValueError(f"Unsafe or nested ZIP path: {name}")
        if set(names) != REQUIRED_FILES:
            missing = sorted(REQUIRED_FILES - set(names))
            extra = sorted(set(names) - REQUIRED_FILES)
            raise ValueError(f"Unexpected ZIP contents; missing={missing}, extra={extra}")

        payloads = {name: archive.read(name) for name in names}

    raw_records = _read_jsonl(payloads["python_docs.jsonl"], "python_docs.jsonl")
    manifest = _read_jsonl(payloads["python_docs_manifest.jsonl"], "python_docs_manifest.jsonl")
    try:
        report = json.loads(payloads["python_docs_report.json"].decode("utf-8"))
        corpus = payloads["python_docs_corpus.txt"].decode("utf-8")
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ValueError("Report or corpus is not valid UTF-8/JSON") from error
    if not isinstance(report, dict):
        raise ValueError("python_docs_report.json must contain a JSON object")
    if not raw_records:
        raise ValueError("Raw dataset contains no records")
    if len(manifest) != len(raw_records):
        raise ValueError("Manifest row count does not match raw JSONL row count")

    unique_texts: list[str] = []
    first_index_by_hash: dict[str, int] = {}
    license_counts: dict[str, int] = {}
    for index, (record, provenance) in enumerate(zip(raw_records, manifest)):
        text = record.get("text")
        source_url = record.get("source_url")
        license_id = record.get("license")
        if not isinstance(text, str) or not text.strip():
            raise ValueError(f"Raw record {index + 1} has empty text")
        if license_id != "0BSD":
            raise ValueError(f"Raw record {index + 1} has unexpected license: {license_id!r}")
        if not isinstance(source_url, str) or not source_url.startswith(OFFICIAL_DOCS_PREFIX):
            raise ValueError(f"Raw record {index + 1} is not from official Python 3 docs")
        if record.get("language") != "python":
            raise ValueError(f"Raw record {index + 1} is not marked as Python")
        if not record.get("retrieved_at"):
            raise ValueError(f"Raw record {index + 1} has no retrieval timestamp")

        normalized = text.strip()
        digest = hashlib.sha256(normalized.encode("utf-8")).hexdigest()
        duplicate = digest in first_index_by_hash
        if duplicate:
            corpus_index = first_index_by_hash[digest]
        else:
            corpus_index = len(unique_texts)
            first_index_by_hash[digest] = corpus_index
            unique_texts.append(normalized)

        expected = {
            "corpus_index": corpus_index,
            "sha256": digest,
            "source_url": source_url,
            "license": license_id,
            "language": record.get("language"),
            "source_name": record.get("source_name"),
            "retrieved_at": record.get("retrieved_at"),
            "source_line": index + 1,
            "characters": len(normalized),
            "duplicate": duplicate,
        }
        for key, expected_value in expected.items():
            if provenance.get(key) != expected_value:
                raise ValueError(
                    f"Manifest mismatch at row {index + 1}: {key} "
                    f"(expected {expected_value!r}, got {provenance.get(key)!r})"
                )
        license_counts[license_id] = license_counts.get(license_id, 0) + 1

    expected_corpus = "\\n\\n".join(unique_texts) + "\\n"
    if corpus != expected_corpus:
        raise ValueError("Corpus text does not match the deduplicated raw JSONL records")

    expected_counts = {
        "source_records": len(raw_records),
        "accepted_records": len(unique_texts),
        "unique_content_sha256": len(unique_texts),
        "licenses": license_counts,
    }
    for key, value in expected_counts.items():
        if report.get(key) != value:
            raise ValueError(
                f"Report mismatch for {key}: expected {value!r}, got {report.get(key)!r}"
            )

    return {
        "status": "valid",
        "archive": str(path),
        "source_records": len(raw_records),
        "unique_records": len(unique_texts),
        "duplicate_records": len(raw_records) - len(unique_texts),
        "licenses": license_counts,
        "files": sorted(REQUIRED_FILES),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", required=True, help="Four-file Python docs corpus ZIP")
    args = parser.parse_args()
    try:
        result = validate_archive(args.archive)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
