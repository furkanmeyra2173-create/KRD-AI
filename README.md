# KRD AI

**KRD AI** is an independent, coding-focused language-model research project. The long-term research target is frontier-level software engineering capability, with the explicit aspiration to exceed GPT-Ada on a clearly defined coding evaluation suite.

That is an ambition, not a current capability claim or a guarantee. A small model trained with limited compute will not match a frontier system. Progress must be demonstrated by reproducible evaluations.

## From-scratch policy

- Initialize all trainable model weights randomly.
- Implement and train our own tokenizer.
- Implement our own decoder-only Transformer and training loop.
- Do not use pretrained model weights, fine-tuning, or teacher-model distillation.
- Use properly licensed, documented training data.
- Keep datasets, checkpoints, and secrets out of Git.

## Initial milestone

Build a reproducible small-model training pipeline:
1. tokenizer training
2. dataset preparation and deduplication
3. decoder-only Transformer
4. next-token pretraining
5. validation and checkpointing
6. coding-task evaluation in a sandbox

The first prototype is a research baseline, not a GPT-Ada competitor.

## Development constraints

The project is managed from an Android phone. Use a browser-based or remote Python environment for training; a phone is suitable for editing and project management, not for training a frontier-scale model.

See [docs/ROADMAP.md](docs/ROADMAP.md), [docs/COMPUTE_REALITY.md](docs/COMPUTE_REALITY.md), and [docs/DATASET_VALIDATION.md](docs/DATASET_VALIDATION.md) for the data pipeline and archive checks.
