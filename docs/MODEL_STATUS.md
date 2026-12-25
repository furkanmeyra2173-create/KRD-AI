# KRD AI model status

This document tracks the model itself. Application UI work is deliberately out of scope until the model has a reliable training and evaluation pipeline.

## Implemented in the repository

- Decoder-only Transformer in PyTorch
- Random parameter initialization
- RMSNorm
- Rotary position embeddings
- Causal self-attention using PyTorch scaled dot-product attention
- SwiGLU feed-forward layers
- Tied token embeddings (configurable)
- Next-token loss
- Autoregressive token generation
- SentencePiece BPE tokenizer training and wrapper
- Dedicated newline/tab tokens so code indentation and line breaks survive tokenizer encode/decode
- Text-corpus tokenization and random next-token batch sampling
- Basic pretraining loop with validation loss and checkpoint saving
- Provenance-aware corpus builder and Python documentation collector
- Pinned TheAlgorithms/Python MIT collector with preserved license/contribution evidence
- Manual GitHub Actions workflow to combine both sources into an expanded coding corpus
- CI configured to use CPU-only PyTorch wheels to avoid downloading CUDA toolkits for tests
- Four-file ZIP archive validator and automated validation step in the collector workflow
- Unit tests and GitHub Actions test workflow

## Current data status

- A starter corpus has been collected from 13 official Python documentation pages.
- The artifact contains 169 unique examples, all marked 0BSD, with source URLs and retrieval timestamps.
- The corpus is approximately 50.5 KB of text. It is useful for pipeline testing, not meaningful model pretraining.
- The archive validator checks internal consistency and metadata claims; it does not independently audit the legal status of every example.
- More diverse, sufficiently large, explicitly licensed code data is required before a serious training run.

## Not yet verified

- The latest tokenizer whitespace-preservation changes are awaiting GitHub Actions test results.
- No tokenizer model has been committed or treated as a final vocabulary.
- No model checkpoint has been trained.
- No coding capability has been measured.

## Required next gates

1. Confirm all current CI tests pass.
2. Regenerate the corpus artifact with the ZIP validation step enabled.
3. Expand the corpus with diverse, clearly licensed code sources.
4. Train and round-trip-test the tokenizer on the expanded corpus.
5. Validate token IDs, sequence boundaries, and dataset splits.
6. Run a tiny overfit test: the model should learn a very small sample.
7. Run a short pretraining experiment and track train/validation loss.
8. Add checkpoint resume and deterministic evaluation.
9. Build coding-focused tests in an isolated execution environment.

Do not claim model quality based on parameter count or training loss alone. Report measured results, dataset provenance, compute used, and limitations.