import json

import pytest

from krd_ai.corpus import build_corpus, validate_record


def test_validate_record_requires_exact_allowlisted_license():
    base = {"text": "print('hello')", "source_url": "https://example.com/code.py", "license": "MIT"}
    assert validate_record(base) == ("print('hello')", None)
    rejected, reason = validate_record({**base, "license": "MIT OR GPL-3.0"})
    assert rejected is None
    assert reason == "license_not_allowlisted"


def test_validate_record_rejects_missing_provenance():
    text, reason = validate_record({"text": "x = 1", "license": "MIT"})
    assert text is None
    assert reason == "missing_or_invalid_source_url"


def test_build_corpus_deduplicates_and_reports_rejections(tmp_path):
    source, output, report_path = tmp_path / "records.jsonl", tmp_path / "corpus.txt", tmp_path / "report.json"
    records = [
        {"text": "print('one')", "source_url": "https://a.test/1.py", "license": "MIT"},
        {"text": "print('one')", "source_url": "https://b.test/1.py", "license": "Apache-2.0"},
        {"text": "print('two')", "source_url": "https://a.test/2.py", "license": "GPL-3.0"},
    ]
    source.write_text("\n".join(json.dumps(item) for item in records) + "\n", encoding="utf-8")
    report = build_corpus(source, output, report_path)
    assert report["accepted_records"] == 1
    assert report["counts"]["duplicate"] == 1
    assert report["counts"]["license_not_allowlisted"] == 1
    assert output.read_text(encoding="utf-8") == "print('one')\n"
    assert json.loads(report_path.read_text(encoding="utf-8"))["licenses"] == {"Apache-2.0": 1, "MIT": 1}


def test_build_corpus_writes_row_level_provenance_manifest(tmp_path):
    source = tmp_path / "records.jsonl"
    output = tmp_path / "corpus.txt"
    report_path = tmp_path / "report.json"
    manifest_path = tmp_path / "manifest.jsonl"
    record = {
        "text": "def square(x):\n    return x * x",
        "source_url": "https://example.com/square.py",
        "license": "CC0-1.0",
        "language": "python",
        "source_name": "test-source",
        "retrieved_at": "2026-12-23T12:00:00+00:00",
    }
    source.write_text(json.dumps(record) + "\n", encoding="utf-8")

    report = build_corpus(source, output, report_path, manifest_path)
    manifest = [json.loads(line) for line in manifest_path.read_text(encoding="utf-8").splitlines()]

    assert report["accepted_records"] == 1
    assert report["manifest"] == str(manifest_path)
    assert manifest[0]["corpus_index"] == 0
    assert manifest[0]["source_url"] == record["source_url"]
    assert manifest[0]["license"] == "CC0-1.0"
    assert manifest[0]["retrieved_at"] == record["retrieved_at"]
    assert len(manifest[0]["sha256"]) == 64


def test_validate_record_requires_https():
    base = {"text": "x = 1", "source_url": "http://example.com/x.py", "license": "MIT"}
    text, reason = validate_record(base)
    assert text is None
    assert reason == "missing_or_invalid_source_url"


def test_build_corpus_fails_when_nothing_is_usable(tmp_path):
    source = tmp_path / "empty.jsonl"
    source.write_text("", encoding="utf-8")
    with pytest.raises(ValueError, match="No usable records"):
        build_corpus(source, tmp_path / "out.txt", tmp_path / "report.json")



def test_project_gutenberg_custom_license_requires_verified_provenance():
    from krd_ai.corpus import validate_record

    base = {
        "text": "A sufficiently long sample paragraph for provenance validation.",
        "source_url": "https://www.gutenberg.org/cache/epub/1342/pg1342.txt",
        "license": "LicenseRef-PG-US-PD",
        "author_death_year": 1817,
        "rights_basis": "Project Gutenberg header states public domain in the USA.",
    }
    assert validate_record(base)[1] is None
    assert validate_record({**base, "author_death_year": 1960})[1] == "missing_or_ineligible_author_death_year"
    assert validate_record({**base, "source_url": "https://example.com/book.txt"})[1] == "invalid_gutenberg_source"
