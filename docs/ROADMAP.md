# KRD AI capability roadmap

## North-star objective

Develop a from-scratch coding model whose measured performance eventually exceeds GPT-Ada on a pre-registered, contamination-controlled software-engineering evaluation suite.

This is a long-term research objective, not a promise. We may only claim an improvement when independent, reproducible measurements support it.

## Principles

- Scratch only: random initialization; no pretrained weights, fine-tuning, or teacher distillation.
- Data provenance: record source, license, collection date, filtering, and deduplication.
- Reproducibility: version configs, seeds, code, datasets, and evaluation harnesses.
- Quality over parameter count: measure task success, not model size alone.
- Safety: execute generated code only in isolated, resource-limited sandboxes.

## Milestones

### M0 — Repository and reproducibility
- Document architecture, compute assumptions, data policy, and experiment naming.
- Add tests and continuous integration.
- Keep large datasets and checkpoints outside Git.

### M1 — Tokenizer
- Train a tokenizer only on permitted project data.
- Measure vocabulary coverage, fertility, and code-token behavior.
- Freeze and version the tokenizer before pretraining.

### M2 — Minimal Transformer
- Implement causal self-attention, MLP, normalization, residual paths, embeddings, and tied/untied output head.
- Verify tensor shapes, causal masking, loss, gradients, and parameter count.
- Overfit a tiny synthetic dataset as a correctness test.

### M3 — Small pretraining run
- Train from random initialization on a small, clean, licensed corpus.
- Track training/validation loss, tokens seen, throughput, memory, and checkpoints.
- Stop if validation behavior indicates data leakage or instability.

### M4 — Coding capability
- Add curated code-completion, explanation, debugging, and algorithm datasets.
- Evaluate on held-out repositories and tasks.
- Report pass@1, compile/test pass rate, exact-match where appropriate, and confidence intervals.

### M5 — Scaling research
- Run controlled experiments on parameter count, token count, context length, data mixture, and optimizer.
- Use measured hardware throughput and memory to decide model size.
- Do not scale based on parameter count alone.

### M6 — Instruction and tool use
- Build instruction examples from permitted human-authored data.
- Implement tool calling as an external, permissioned runtime; the base model does not gain real-world access automatically.
- Evaluate multi-step tasks with sandboxed tools.

### M7 — Frontier comparison
- Pre-register a coding benchmark suite and exact evaluation protocol.
- Compare against GPT-Ada only where access and licensing permit.
- Require independent replication before claiming superiority.

## Release gates

A version is not considered usable unless:
- unit tests pass;
- training can resume from checkpoint;
- evaluation is repeatable;
- data provenance is documented;
- generated code is sandboxed;
- known limitations are published.
