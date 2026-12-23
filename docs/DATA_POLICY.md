# KRD AI data policy

KRD AI uses a provenance-first dataset pipeline. Every training record must retain its source URL, repository/file identity where available, and an exact SPDX license identifier.

## Initial allowlist

The first importer accepts only these exact identifiers:

- MIT
- BSD-2-Clause
- BSD-3-Clause
- Apache-2.0
- ISC
- 0BSD
- Unlicense
- CC0-1.0

This is a conservative project policy, not legal advice. License compatibility and obligations must still be reviewed before redistribution or commercial use. Records with missing, ambiguous, compound, or unrecognized licenses are rejected rather than guessed.

## Input format

Create a UTF-8 JSON Lines file. Each line is one JSON object:

```json
{"text":"def add(a, b):\n    return a + b","source_url":"https://example.com/repo/file.py","license":"MIT","language":"python","source_name":"example/repo"}
```

Required fields: `text`, `source_url`, `license`. Optional fields: `language`, `source_name`.

The importer requires HTTPS source URLs. Do not put private code, secrets, credentials, personal data, malware, or code without permission into the corpus. Keep original license notices and attribution records where required. The importer does not independently verify that a declared license is accurate.

## Build a corpus and provenance manifest

```bash
python scripts/build_corpus.py --input data/raw/records.jsonl --output data/processed/corpus.txt --report data/processed/data_report.json --manifest data/processed/corpus_manifest.jsonl
```

The importer rejects invalid records, non-allowlisted licenses, empty text, and oversized examples. Exact duplicate content is included only once. The report records accepted/rejected counts by reason and license. The JSONL manifest preserves each accepted row's SHA-256, source URL, declared license, language, source name, original line number, and corpus index.

Raw and processed datasets are ignored by Git. Do not commit downloaded corpora or model checkpoints.

## Original seed examples

`data/seed/krd_seed.jsonl` contains 30 original Python examples declared under CC0-1.0. It is only a smoke-test fixture for the data pipeline; it is not large or diverse enough for useful model training. See [the seed dataset notes](../data/seed/README.md).
