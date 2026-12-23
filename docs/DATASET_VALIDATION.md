# Dataset archive validation

The Python documentation collector produces a four-file bundle:

| File | Purpose |
|---|---|
| `python_docs.jsonl` | Raw extracted examples with source URL, declared license, language and retrieval timestamp |
| `python_docs_corpus.txt` | Deduplicated text that can be used to train the tokenizer |
| `python_docs_report.json` | Counts, license totals and validation summary |
| `python_docs_manifest.jsonl` | One provenance row per raw record, including SHA-256 and corpus index |

## What the validator checks

Run the validator before training:

```bash
PYTHONPATH=src python scripts/validate_corpus_archive.py \
  --archive krd-ai-python-docs-corpus.zip
```

It verifies ZIP CRC integrity, the exact four-file layout, UTF-8/JSONL validity, official Python 3 documentation URLs, the declared `0BSD` license, timestamps, manifest hashes and row mappings, report counts, and that the corpus text exactly matches the deduplicated raw examples.

The collector workflow runs this check on a staged ZIP before publishing its GitHub Actions artifact. The workflow artifact itself still contains the four individual files so they can be inspected without extracting a nested archive.

## Important limitation

A passing archive check proves internal consistency and that the records claim the expected source and license metadata. It does **not** independently audit the legal status of every code example or prove that the examples are high quality. The current Python documentation sample is a small bootstrap corpus, not enough data for meaningful pretraining or a competitive coding model.
