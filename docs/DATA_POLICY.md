# KRD AI data policy

KRD AI uses a provenance-first dataset pipeline. Every training record must retain its source URL, exact license identifier, language, and relevant rights evidence.

## Accepted license identifiers

The conservative SPDX allowlist is:

- MIT
- BSD-2-Clause
- BSD-3-Clause
- Apache-2.0
- ISC
- 0BSD
- Unlicense
- CC0-1.0

One project-specific identifier is also accepted: `LicenseRef-PG-US-PD`. It is only valid for a Project Gutenberg source hosted on `gutenberg.org), with an explicit rights-basis note and an original author death year no later than 1955. This cutoff is selected so the curated original works are beyond Germany's ordinary life-plus-70-year term as of 2026; it is a conservative screening rule, not legal advice. Project Gutenberg itself warns that its catalog copyright status is US-specific. Do not assume that every item in its catalog is reusable in every country. See [Project Gutenberg's license explanation](https://www.gutenberg.org/policy/license) and [permission guidance](https://www.gutenberg.org/policy/permission).

The importer does not independently verify every legal claim. The collector separately checks that the downloaded Gutenberg header explicitly states US public-domain status and stores the header excerpt and author death year in its evidence report. Selected works are original-language classics by authors who died before 1956; do not silently add translations or modern editorial content.

## Multilingual collection

Run:

```bash
python scripts/collect_multilingual_text.py \
  --turkish-seed data/seed/turkish_original.txt \
  --output data/raw/multilingual_records.jsonl \
  --evidence data/raw/multilingual_evidence.json
```

The first multilingual collection uses curated English and German Project Gutenberg classics plus a small original Turkish seed written for KRD AI and dedicated to CC0-1.0. The Turkish seed is intentionally described as small; it is not a representative Turkish corpus. All downloaded text is split into paragraph-sized records with language and provenance metadata.

## Input format

Each UTF-8 JSONL line is one record:

```json
{"text":"def add(a, b):\n    return a + b","source_url":"https://example.com/repo/file.py","license":"MIT","language":"python","source_name":"example/repo"}
```

Required fields: `text`, `source_url`, `license`. Optional fields include `language`, `source_name`, `retrieved_at`, `rights_basis`, and `author_death_year`.

## Build a corpus and provenance manifest

```bash
python scripts/build_corpus.py --input data/raw/records.jsonl --output data/processed/corpus.txt --report data/processed/data_report.json --manifest data/processed/corpus_manifest.jsonl
```

The importer rejects invalid records, non-allowlisted licenses, empty text, and oversized examples. Exact duplicate content is included only once. The manifest preserves source URLs, licenses, language, retrieval time, rights evidence, SHA-256, source line, and corpus index.

Raw and processed datasets are ignored by Git. Do not commit downloaded corpora, checkpoints, or secrets.
