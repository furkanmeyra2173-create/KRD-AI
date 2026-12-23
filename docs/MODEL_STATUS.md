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
- SentencePiece BPE tokenizer wrapper and tokenizer-training script
- Text-corpus tokenization and random next-token batch sampling
- Basic pretraining loop with validation loss and checkpoint saving
- Unit tests and GitHub Actions test workflow

## Not yet verified

- Automated tests have been added but must pass in GitHub Actions before the implementation is considered validated.
- No tokenizer has been trained yet.
- No training corpus has been selected, licensed, prepared, or tokenized yet.
- No model checkpoint has been trained.
- No coding capability has been measured.

## Required next gates

1. Make CI pass and fix all failures.
2. Train tokenizer on a documented, legally usable corpus.
3. Validate token IDs and dataset splits.
4. Run a tiny overfit test: the model should learn a very small sample.
5. Run a short pretraining experiment and track train/validation loss.
6. Add checkpoint resume and deterministic evaluation.
7. Build coding-focused tests in an isolated execution environment.

Do not claim model quality based on parameter count or training loss alone. Report measured results, dataset provenance, compute used, and limitations.
