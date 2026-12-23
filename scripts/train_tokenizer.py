"""Train KRD AI's own SentencePiece tokenizer from a licensed text corpus."""
from __future__ import annotations

import argparse
from pathlib import Path

import sentencepiece as spm


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, help="UTF-8 training text file")
    parser.add_argument("--vocab-size", type=int, default=8192)
    parser.add_argument("--model-prefix", default="tokenizer/krd")
    args = parser.parse_args()

    source = Path(args.input)
    if not source.is_file():
        raise FileNotFoundError(source)
    if args.vocab_size < 256:
        raise ValueError("vocab-size must be at least 256")

    prefix = Path(args.model_prefix)
    prefix.parent.mkdir(parents=True, exist_ok=True)
    spm.SentencePieceTrainer.train(
        input=str(source),
        model_prefix=str(prefix),
        vocab_size=args.vocab_size,
        model_type="bpe",
        character_coverage=0.9995,
        pad_id=0,
        unk_id=1,
        bos_id=2,
        eos_id=3,
        hard_vocab_limit=False,
        shuffle_input_sentence=True,
    )
    print(f"Tokenizer saved: {prefix}.model and {prefix}.vocab")


if __name__ == "__main__":
    main()
