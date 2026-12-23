"""Build a deduplicated UTF-8 corpus from provenance-bearing JSONL records."""
from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Any

ALLOWED_LICENSES = {
    "MIT",
    "BSD-2-Clause",
    "BSD-3-Clause",
    "Apache-2.0",
    "ISC",
    "0BSD",
    "Unlicense",
    "CC0-1.0",
}
MAX_RECORD_CHARS = 200_000


def validate_record(record: Any) -> tuple[str | None, str | None]:
    """Return (text, rejection_reason); never infer missing provenance."""
    if not isinstance(record, dict):
        return None, "not_object"
    text = record.get("text")
    source_url = record.get("source_url")
    license_id = record.get("license")
    if not isinstance(text, str) or not text.strip():
        return None, "empty_text"
    if len(text) > MAX_RECORD_CHARS:
        return None, "too_large"
    if not isinstance(source_url, str) or not source_url.startswith(("https://", "http://")):
        return None, "missing_or_invalid_source_url"
    if not isinstance(license_id, str) or license_id not in ALLOWED_LICENSES:
        return None, "license_not_allowlisted"
    return text.strip(), None


def build_corpus(input_path: str | Path, output_path: str | Path, report_path: str | Path) -> dict[str, Any]:
    counts: Counter[str] = Counter()
    licenses: Counter[str] = Counter()
    seen: set[str] = set()
    accepted: list[str] = []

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
            if digest in seen:
                counts["duplicate"] += 1
                continue

            seen.add(digest)
            accepted.append(text)
            licenses[record["license"]] += 1
            counts["accepted"] += 1

    if not accepted:
        raise ValueError("No usable records. Check JSONL format, source URLs, and SPDX licenses.")

    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text("\n\n".join(accepted) + "\n", encoding="utf-8")

    report = {
        "input": str(input_path),
        "output": str(output_path),
        "accepted_records": len(accepted),
        "unique_content_sha256": len(seen),
        "counts": dict(sorted(counts.items())),
        "licenses": dict(sorted(licenses.items())),
        "allowlist": sorted(ALLOWED_LICENSES),
        "max_record_chars": MAX_RECORD_CHARS,
        "note": "Declared licenses and source URLs are not independently verified by this script.",
    }
    report_file = Path(report_path)
    report_file.parent.mkdir(parents=True, exist_ok=True)
    report_file.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, help="Input UTF-8 JSONL records")
    parser.add_argument("--output", default="data/processed/corpus.txt")
    parser.add_argument("--report", default="data/processed/data_report.json")
    args = parser.parse_args()
    report = build_corpus(args.input, args.output, args.report)
    print(f"Accepted {report['accepted_records']} unique records.")
    print(f"Corpus: {args.output}")
    print(f"Report: {args.report}")


if __name__ == "__main__":
    main()
