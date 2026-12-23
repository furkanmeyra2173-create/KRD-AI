import hashlib
import json
import zipfile

import pytest

from krd_ai.archive import validate_archive


def _write_valid_archive(path):
    records = [
        {
            "text": "def square(x):\n    return x * x",
            "source_url": "https://docs.python.org/3/tutorial/example.html",
            "license": "0BSD",
            "language": "python",
            "source_name": "Python official documentation",
            "retrieved_at": "2026-12-23T12:00:00+00:00",
        },
        {
            "text": "print('hello')",
            "source_url": "https://docs.python.org/3/library/example.html",
            "license": "0BSD",
            "language": "python",
            "source_name": "Python official documentation",
            "retrieved_at": "2026-12-23T12:00:00+00:00",
        },
    ]
    texts = [row["text"] for row in records]
    manifest = []
    for index, row in enumerate(records):
        manifest.append({
            "corpus_index": index,
            "sha256": hashlib.sha256(row["text"].encode()).hexdigest(),
            "source_url": row["source_url"],
            "license": row["license"],
            "language": row["language"],
            "source_name": row["source_name"],
            "retrieved_at": row["retrieved_at"],
            "source_line": index + 1,
            "characters": len(row["text"]),
            "duplicate": False,
        })
    report = {
        "source_records": len(records),
        "accepted_records": len(records),
        "unique_content_sha256": len(records),
        "licenses": {"0BSD": len(records)},
    }
    contents = {
        "python_docs.jsonl": "".join(json.dumps(row) + "\n" for row in records),
        "python_docs_corpus.txt": "\n\n".join(texts) + "\n",
        "python_docs_report.json": json.dumps(report),
        "python_docs_manifest.jsonl": "".join(json.dumps(row) + "\n" for row in manifest),
    }
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for name, value in contents.items():
            archive.writestr(name, value)


def test_validate_archive_accepts_consistent_four_file_bundle(tmp_path):
    archive = tmp_path / "corpus.zip"
    _write_valid_archive(archive)

    result = validate_archive(archive)

    assert result["status"] == "valid"
    assert result["source_records"] == 2
    assert result["unique_records"] == 2
    assert result["licenses"] == {"0BSD": 2}


def test_validate_archive_rejects_missing_file(tmp_path):
    archive = tmp_path / "incomplete.zip"
    with zipfile.ZipFile(archive, "w") as bundle:
        bundle.writestr("python_docs.jsonl", "{}\n")

    with pytest.raises(ValueError, match="Unexpected ZIP contents"):
        validate_archive(archive)


def test_validate_archive_rejects_tampered_corpus_text(tmp_path):
    archive = tmp_path / "tampered.zip"
    _write_valid_archive(archive)
    with zipfile.ZipFile(archive, "a") as bundle:
        bundle.writestr("python_docs_corpus.txt", "tampered\n")

    with pytest.raises(ValueError, match="duplicate file names|Corpus text"):
        validate_archive(archive)


def test_validate_archive_rejects_non_official_source(tmp_path):
    archive = tmp_path / "bad-source.zip"
    _write_valid_archive(archive)
    with zipfile.ZipFile(archive, "r") as source:
        contents = {name: source.read(name) for name in source.namelist()}
    records = [json.loads(line) for line in contents["python_docs.jsonl"].decode().splitlines()]
    records[0]["source_url"] = "https://example.com/copied.py"
    contents["python_docs.jsonl"] = "".join(json.dumps(row) + "\n" for row in records).encode()
    with zipfile.ZipFile(archive, "w") as bundle:
        for name, data in contents.items():
            bundle.writestr(name, data)

    with pytest.raises(ValueError, match="official Python 3 docs"):
        validate_archive(archive)
