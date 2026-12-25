"""Utilities for preparing and sampling tokenized training data."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from krd_ai.tokenizer import KRDTokenizer


def encode_text_file(
    input_path: str | Path,
    tokenizer_path: str | Path,
    output_path: str | Path,
) -> int:
    """Encode the complete UTF-8 corpus, preserving blank lines and code layout."""
    tokenizer = KRDTokenizer(tokenizer_path)
    if tokenizer.vocab_size > np.iinfo(np.uint16).max:
        raise ValueError("This data format supports vocabularies up to 65535 tokens")

    text = Path(input_path).read_text(encoding="utf-8")
    if not text.strip():
        raise ValueError("The input corpus contains no non-empty text")

    all_ids = tokenizer.encode(text, add_eos=True)
    if not all_ids:
        raise ValueError("The input corpus produced no token IDs")

    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    np.save(destination, np.asarray(all_ids, dtype=np.uint16))
    return len(all_ids)


class TokenBatcher:
    """Sample complete, non-overlapping token windows prepared by the trainer."""

    def __init__(
        self,
        token_blocks: np.ndarray,
        context_length: int,
        batch_size: int,
        device: torch.device,
    ) -> None:
        if token_blocks.ndim != 2:
            raise ValueError("token_blocks must have shape [num_blocks, context_length + 1]")
        if token_blocks.shape[1] != context_length + 1:
            raise ValueError("each token block must contain context_length + 1 tokens")
        if token_blocks.shape[0] < 1:
            raise ValueError("at least one token block is required")
        self.token_blocks = token_blocks
        self.context_length = context_length
        self.batch_size = batch_size
        self.device = device

    def get_batch(self) -> tuple[torch.Tensor, torch.Tensor]:
        indices = np.random.randint(0, len(self.token_blocks), size=self.batch_size)
        blocks = self.token_blocks[indices].astype(np.int64, copy=False)
        return (
            torch.as_tensor(blocks[:, :-1], device=self.device),
            torch.as_tensor(blocks[:, 1:], device=self.device),
        )
