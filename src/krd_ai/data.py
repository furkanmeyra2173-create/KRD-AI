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
    """Encode a UTF-8 text corpus into a compact uint16 NumPy array."""
    tokenizer = KRDTokenizer(tokenizer_path)
    if tokenizer.vocab_size > np.iinfo(np.uint16).max:
        raise ValueError("This data format supports vocabularies up to 65535 tokens")

    all_ids: list[int] = []
    with Path(input_path).open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                all_ids.extend(tokenizer.encode(line, add_eos=True))

    if not all_ids:
        raise ValueError("The input corpus contains no non-empty lines")

    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    np.save(destination, np.asarray(all_ids, dtype=np.uint16))
    return len(all_ids)


class TokenBatcher:
    """Random contiguous next-token batches from a one-dimensional token array."""

    def __init__(
        self,
        tokens: np.ndarray,
        context_length: int,
        batch_size: int,
        device: torch.device,
    ) -> None:
        if tokens.ndim != 1:
            raise ValueError("tokens must be a one-dimensional array")
        if len(tokens) <= context_length:
            raise ValueError("Not enough tokens for one training sequence")
        self.tokens = tokens
        self.context_length = context_length
        self.batch_size = batch_size
        self.device = device

    def get_batch(self) -> tuple[torch.Tensor, torch.Tensor]:
        starts = np.random.randint(
            0, len(self.tokens) - self.context_length - 1, size=self.batch_size
        )
        x = np.stack([self.tokens[i : i + self.context_length] for i in starts])
        y = np.stack(
            [self.tokens[i + 1 : i + self.context_length + 1] for i in starts]
        )
        return (
            torch.as_tensor(x.astype(np.int64), device=self.device),
            torch.as_tensor(y.astype(np.int64), device=self.device),
        )
