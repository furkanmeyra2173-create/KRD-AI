import json

import pytest

from scripts.build_corpus import build_corpus, validate_record


def test_validate_record_requires_exact_allowlisted_license():
    base = {
        "text": "print('hello')",
        "source_url": "https://example.com/code.py",
        "license": "MIT",
    }
    assert validate_record(base) == ("print('hello')", None)
    rejected, reason = validate_record({**base, "license": "MIT OR GPL-3.0"})
    assert rejected is None
    assert reason == "license_not_allowlisted"


def test_validate_record_rejects_missing_provenance():
    text, reason = validate_record({"text": "x = 1", "license": "MIT"})
    assert text is None
    assert reason == "missing_or_invalid_source_url"


def test_build_corpus_deduplicates_and_reports_rejections(tmp_path):
    source = tmp_path / "records.jsonl"
    output = tmp_path / "corpus.txt"
    report_path = tmp_path / "report.json"
    records = [
        {"text": "print('one')", "source_url": "https://a.test/1.py", "license": "MIT"},
        {"text": "print('one')", "source_url": "https://b.test/1.py", "license": "MIT"},
        {"text": "print('two')", "source_url": "https://a.test/2.py", "license": "GPL-3.0"},
    ]
    source.write_text("\n".join(json.dumps(item) for item in records) + "\n", encoding="utf-8")

    report = build_corpus(source, output, report_path)

    assert report["accepted_records"] == 1
    assert report["counts"]["duplicate"] == 1
    assert report["counts"]["license_not_allowlisted"] == 1
    assert output.read_text(encoding="utf-8") == "print('one')\n"
    assert json.loads(report_path.read_text(encoding="utf-8"))["licenses"] == {"MIT": 1}


def test_build_corpus_fails_when_nothing_is_usable(tmp_path):
    source = tmp_path / "empty.jsonl"
    source.write_text("", encoding="utf-8")
    with pytest.raises(ValueError, match="No usable records"):
        build_corpus(source, tmp_path / "out.txt", tmp_path / "report.json")
