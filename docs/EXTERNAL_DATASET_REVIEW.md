# External coding dataset review

Review date: 2026-12-23

This note records dataset suitability, access constraints, and licensing risks. It is not legal advice and does not grant permission to use any dataset.

## Candidate: BigCode The Stack v2

- Project documentation: https://www.bigcode-project.org/docs/about/the-stack/
- Dataset card: https://huggingface.co/datasets/bigcode/the-stack-v2
- Training-data README: https://huggingface.co/datasets/bigcode/the-stack-v2/blob/main/README.md

The Stack v2 contains code from repositories with different original licenses and provides provenance metadata. Its terms state that bulk download requires an agreement with Software Heritage and INRIA; model training must follow Software Heritage principles; every source file remains subject to its original license and relevant attribution obligations. The dataset is gated and requires accepting its terms. Its published Parquet records contain Software Heritage identifiers and metadata, not the source-code text itself; retrieving file contents uses the Software Heritage S3 bucket and requires approved access credentials. The full archive is extremely large (tens of terabytes), so it is not a practical first dataset for our small training setup.

**Decision: do not download or ingest it yet.** First obtain access through the dataset maintainers, read and accept the current terms, select a permitted subset, and verify the actual row-level SPDX metadata and attribution requirements. Our importer currently accepts only a small allowlist, so a separate mapping/review step is required rather than silently broadening it.

## Candidate: CodeSearchNet

- Repository/license: https://github.com/github/CodeSearchNet
- License file: https://github.com/github/CodeSearchNet/blob/master/LICENSE

The repository's MIT license covers the repository's own software and materials; it must not be assumed to relicense every code example extracted from third-party GitHub repositories. Available dataset documentation indicates example-wise license information is not included in the dataset itself.

**Decision: do not ingest the code examples** unless the provenance and license of each individual source can be recovered and verified.

## Current usable fixture: KRD AI original seed examples

- File: `data/seed/krd_seed.jsonl`
- Declared license: CC0-1.0
- Contents: 30 original Python examples written for this repository.
- Purpose: data-pipeline smoke tests only.

This fixture is not remotely large enough for useful pretraining. It must not be used to claim that KRD AI has learned programming.

## Acceptance checklist for any future external source

1. Confirm the dataset's current terms and access requirements.
2. Preserve the exact source repository, file path, commit/revision, and canonical source URL.
3. Verify the file-level license, not merely the dataset repository license.
4. Preserve copyright notices and attribution obligations.
5. Exclude unknown, ambiguous, incompatible, or disallowed licenses.
6. Run secret/credential detection, PII screening, malware-oriented filtering, and exact/near-duplicate checks.
7. Record dataset version, retrieval date, filtering decisions, and hashes.
8. Keep the original data and generated manifest out of the public Git repository unless redistribution is expressly permitted.
