"""Provenance-aware JSONL corpus validation and preparation."""
from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

ALLOWED_LICENSES = {
    "MIT", "BSD-2-Clause", "BSD-3-Clause", "Apache-2.0",
    "ISC", "0BSD", "Unlicense", "CC0-1.0", "LicenseRef-PG-US-PD",
}
MAX_RECORD_CHARS = 200_000


def validate_record(record: Any) -> tuple[str | None, str | None]:
    """Validate one record without guessing its license or provenance."""
    if not isinstance(record, dict):
        return None, "not_object"
    text = record.get("text")
    source_url = record.get("source_url")
    license_id = record.get("license")
    if not isinstance(text, str) or not text.strip():
        return None, "empty_text"
    if len(text) > MAX_RECORD_CHARS:
        return None, "too_large"
    if not isinstance(source_url, str):
        return None, "missing_or_invalid_source_url"
    parsed = urlparse(source_url)
    if parsed.scheme != "https" or not parsed.netloc:
        return None, "missing_or_invalid_source_url"
    if not isinstance(license_id, str) or license_id not in ALLOWED_LICENSES:
        return None, "license_not_allowlisted"
    if license_id == "LicenseRef-PG-US-PD":
        if "gutenberg.org" not in parsed.hostname.lower():
            return None, "invalid_gutenberg_source"
        death_year = record.get("author_death_year")
        if not isinstance(death_year, int) or death_year > 1955:
            return None, "missing_or_ineligible_author_death_year"
        if not isinstance(record.get("rights_basis"), str) or not record["rights_basis"].strip():
            return None, "missing_rights_basis"
    return text.strip(), None


def build_corpus(
    input_path: str | Path,
    output_path: str | Path,
    report_path: str | Path,
    manifest_path: str | Path | None = None,
) -> dict[str, Any]:
    """Build a deduplicated text corpus and an optional row-level provenance manifest."""
    counts: Counter[str] = Counter()
    licenses: Counter[str] = Counter()
    index_by_hash: dict[str, int] = {}
    accepted: list[str] = []
    manifest: list[dict[str, Any]] = []

    with Path(input_path).open("r", encoding="utf-8") as source:
        for line_number, line in enumerate(source, start=1):
            if not line.strip():
                counts["blank_line"] += 1
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                counts["invalid_json"] += 1
                continue
            text, reason = validate_record(record)
            if reason:
                counts[reason] += 1
                continue
            digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
            is_duplicate = digest in index_by_hash
            if is_duplicate:
                counts["duplicate"] += 1
                corpus_index = index_by_hash[digest]
            else:
                corpus_index = len(accepted)
                index_by_hash[digest] = corpus_index
                accepted.append(text)
                counts["accepted"] += 1
            licenses[record["license"]] += 1
            manifest.append({
                "corpus_index": corpus_index,
                "sha256": digest,
                "source_url": record["source_url"],
                "license": record["license"],
                "language": record.get("language"),
                "source_name": record.get("source_name"),
                "retrieved_at": record.get("retrieved_at"),
                "author_death_year": record.get("author_death_year"),
                "rights_basis": record.get("rights_basis"),
                "source_record": record.get("source_record"),
                "source_line": line_number,
                "characters": len(text),
                "duplicate": is_duplicate,
            })

    if not accepted:
        raise ValueError("No usable records. Check JSONL format, source URLs, and SPDX licenses.")

    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text("\n\n".join(accepted) + "\n", encoding="utf-8")

    report = {
        "input": str(input_path),
        "output": str(output_path),
        "accepted_records": len(accepted),
        "unique_content_sha256": len(index_by_hash),
        "source_records": len(manifest),
        "counts": dict(sorted(counts.items())),
        "licenses": dict(sorted(licenses.items())),
        "allowlist": sorted(ALLOWED_LICENSES),
        "max_record_chars": MAX_RECORD_CHARS,
        "manifest": str(manifest_path) if manifest_path else None,
        "note": "Declared licenses and source URLs are not independently verified by this script. LicenseRef-PG-US-PD is a project-specific marker requiring a Project Gutenberg source, an explicit rights basis, and an author death year no later than 1955; check local law before redistribution.",
    }
    report_file = Path(report_path)
    report_file.parent.mkdir(parents=True, exist_ok=True)
    report_file.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    if manifest_path:
        manifest_file = Path(manifest_path)
        manifest_file.parent.mkdir(parents=True, exist_ok=True)
        manifest_file.write_text(
            "".join(json.dumps(item, ensure_ascii=False) + "\n" for item in manifest),
            encoding="utf-8",
        )
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, help="Input UTF-8 JSONL records")
    parser.add_argument("--output", default="data/processed/corpus.txt")
    parser.add_argument("--report", default="data/processed/data_report.json")
    parser.add_argument("--manifest", default="data/processed/corpus_manifest.jsonl")
    args = parser.parse_args()
    report = build_corpus(args.input, args.output, args.report, args.manifest)
    print(f"Accepted {report['accepted_records']} unique records.")
    print(f"Corpus: {args.output}")
    print(f"Report: {args.report}")
    print(f"Provenance manifest: {args.manifest}")


if __name__ == "__main__":
    main()
