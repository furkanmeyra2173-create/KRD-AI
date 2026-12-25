"""SentencePiece wrapper with lossless code-whitespace handling."""
from __future__ import annotations

from pathlib import Path

import sentencepiece as spm

NEWLINE_TOKEN = "<|krd_nl|>"
TAB_TOKEN = "<|krd_tab|>"


class KRDTokenizer:
    def __init__(self, model_path: str | Path) -> None:
        self.processor = spm.SentencePieceProcessor(model_file=str(model_path))
        self.newline_id = self.processor.piece_to_id(NEWLINE_TOKEN)
        self.tab_id = self.processor.piece_to_id(TAB_TOKEN)
        if self.newline_id == self.unk_id or self.tab_id == self.unk_id:
            raise ValueError(
                "Tokenizer model is missing KRD whitespace tokens. "
                "Retrain it with scripts/train_tokenizer.py."
            )

    @property
    def vocab_size(self) -> int:
        return self.processor.get_piece_size()

    @property
    def pad_id(self) -> int:
        return self.processor.pad_id()

    @property
    def unk_id(self) -> int:
        return self.processor.unk_id()

    @property
    def bos_id(self) -> int:
        return self.processor.bos_id()

    @property
    def eos_id(self) -> int:
        return self.processor.eos_id()

    def encode(self, text: str, add_bos: bool = False, add_eos: bool = False) -> list[int]:
        """Encode text while representing line breaks and tabs as dedicated tokens."""
        normalized = text.replace("\r\n", "\n").replace("\r", "\n")
        ids: list[int] = []
        for line_index, line in enumerate(normalized.split("\n")):
            if line_index:
                ids.append(self.newline_id)
            if "\t" in line:
                line = line.replace("\t", TAB_TOKEN)
            ids.extend(self.processor.encode(line, out_type=int))
        if add_bos and self.bos_id >= 0:
            ids.insert(0, self.bos_id)
        if add_eos and self.eos_id >= 0:
            ids.append(self.eos_id)
        return ids

    def decode(self, ids: list[int]) -> str:
        """Decode tokens, restoring whitespace and omitting control tokens."""
        control_ids = {token_id for token_id in (self.pad_id, self.bos_id, self.eos_id) if token_id >= 0}
        lines: list[str] = []
        current_line: list[int] = []
        for token_id in ids:
            token_id = int(token_id)
            if token_id in control_ids:
                continue
            if token_id == self.newline_id:
                lines.append(
                    self.processor.decode(current_line).replace(TAB_TOKEN, "\t")
                )
                current_line = []
            else:
                current_line.append(token_id)
        lines.append(self.processor.decode(current_line).replace(TAB_TOKEN, "\t"))
        return "\n".join(lines)
