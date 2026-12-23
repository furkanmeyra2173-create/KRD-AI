# KRD AI — Initial coding-data acquisition plan

Review date: 2026-12-23

## Objective

Build a small, auditable first corpus for the from-scratch KRD AI pretraining pipeline. The first corpus is a pipeline and tokenizer validation set, not enough data to produce a capable coding model.

## Candidate review

### Python documentation examples — ACCEPT AS A SMALL STARTER SOURCE

Official Python documentation states that Python documentation examples, recipes, and other code examples are dual licensed under the Python Software Foundation License Version 2 and the Zero-Clause BSD license (0BSD), starting with Python 3.8.6.

Sources:
- https://docs.python.org/3/copyright.html
- https://docs.python.org/3/license.html
- https://github.com/python/cpython/blob/main/Doc/license.rst

Acquisition rules:
1. Collect only code examples explicitly presented as Python documentation examples; do not treat arbitrary page prose or third-party embedded code as covered.
2. Record the exact documentation page URL for every extracted example.
3. Declare the 0BSD option for those documentation examples and preserve source attribution/provenance in the manifest.
4. Keep a retrieval date, page URL, content hash, and language for every record.
5. Review and filter interactive prompts, expected output, incomplete fragments, and duplicate examples before tokenizer training.
6. Re-check the current documentation license before each new dataset release.

This is a low-risk starter source for validating the acquisition pipeline. It is not a substitute for a large pretraining corpus.

### The Stack v2 — NOT FOR THE FIRST RUN

The dataset is gated; bulk download requires an agreement with Software Heritage and INRIA. Its files represent code under many original licenses, and users must comply with those original terms and training principles. The v2 ID tables do not themselves contain source text. Do not ingest without approved access, current terms review, and file-level provenance handling.

References:
- https://huggingface.co/datasets/bigcode/the-stack-v2
- https://www.bigcode-project.org/docs/about/the-stack/

### Third-party CodeSearchNet MIT-only mirror — REJECT FOR NOW

A recently published mirror advertises MIT-only rows, but its own visible row metadata says the license basis is a dataset-level permissive-repository filter and explicitly notes that per-row license is absent. A repository-level MIT label is not sufficient proof that each source file is MIT-licensed. Do not ingest unless file-level license evidence is independently recovered and checked.

Reference:
- https://huggingface.co/datasets/PiotrSty/code-search-net-mit

### CodeAlpaca — REJECT FOR THE BASE CORPUS

The original CodeAlpaca project has a separate data license; a mirror documents CC BY-NC 4.0 for the 20K data. That is non-commercial and does not fit a future unrestricted/commercial-use goal. Its outputs also originate from another model, so it is not suitable for our from-scratch base-pretraining corpus.

References:
- https://github.com/sahil280114/codealpaca
- https://huggingface.co/datasets/Archangel-system/codealpaca-openai-native

## Immediate implementation sequence

1. Add a controlled Python-documentation example collector with an explicit page allowlist, low request rate, and built-in HTML parsing.
2. Emit the existing JSONL schema: `text`, `source_url`, `license` (`0BSD`), `language`, and `source_name`.
3. Run the existing `scripts/build_corpus.py` validator to produce corpus, report, and provenance manifest.
4. Add tests using saved HTML fixtures; CI must not depend on live website availability.
5. Inspect corpus statistics and examples manually before training SentencePiece.
6. Expand to additional independently verified permissive sources only after the pipeline is proven.

## Non-goals

- Do not download The Stack v2 without permission.
- Do not assume a dataset card's MIT tag proves every embedded file is MIT-licensed.
- Do not commit large raw corpora or model checkpoints to Git.
- Do not start a long training run from the 30-record smoke-test seed.
