"""Train KRD AI's own code-whitespace-preserving SentencePiece BPE tokenizer."""
from __future__ import annotations

import argparse
from pathlib import Path

import sentencepiece as spm

NEWLINE_TOKEN = "<|krd_nl|>"
TAB_TOKEN = "<|krd_tab|>"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, help="UTF-8 training text file")
    parser.add_argument("--vocab-size", type=int, default=8192)
    parser.add_argument("--model-prefix", default="tokenizer/krd")
    args = parser.parse_args()

    source = Path(args.input)
    if not source.is_file():
        raise FileNotFoundError(source)
    if args.vocab_size < 300:
        raise ValueError("vocab-size must be at least 300 (byte fallback requires 256 byte tokens)")

    prefix = Path(args.model_prefix)
    prefix.parent.mkdir(parents=True, exist_ok=True)
    spm.SentencePieceTrainer.train(
        input=str(source),
        model_prefix=str(prefix),
        vocab_size=args.vocab_size,
        model_type="bpe",
        character_coverage=1.0,
        byte_fallback=True,
        pad_id=0,
        unk_id=1,
        bos_id=2,
        eos_id=3,
        hard_vocab_limit=False,
        shuffle_input_sentence=True,
        normalization_rule_name="identity",
        remove_extra_whitespaces=False,
        user_defined_symbols=[NEWLINE_TOKEN, TAB_TOKEN],
    )
    print(f"Tokenizer saved: {prefix}.model and {prefix}.vocab")
    print("Code whitespace: lossless newline/tab marker tokens enabled.")


if __name__ == "__main__":
    main()
