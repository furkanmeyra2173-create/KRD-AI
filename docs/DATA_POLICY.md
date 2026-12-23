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

Do not put private code, secrets, credentials, personal data, malware, or code without permission into the corpus. Keep original license notices and attribution records where required. The importer does not independently verify that a declared license is accurate.

## Build a corpus

```bash
python scripts/build_corpus.py --input data/raw/records.jsonl --output data/processed/corpus.txt --report data/processed/data_report.json
```

The importer rejects invalid records, non-allowlisted licenses, empty text, and oversized examples. Exact duplicate content is included only once. The report records accepted/rejected counts by reason and the licenses represented.

Raw and processed datasets are ignored by Git. Do not commit downloaded corpora or model checkpoints.
