"""Convert a UTF-8 text corpus into token IDs for pretraining."""
from __future__ import annotations

import argparse

from krd_ai.data import encode_text_file


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, help="UTF-8 corpus text file")
    parser.add_argument("--tokenizer", default="tokenizer/krd.model")
    parser.add_argument("--output", default="data/processed/tokens.npy")
    args = parser.parse_args()

    count = encode_text_file(args.input, args.tokenizer, args.output)
    print(f"Saved {count:,} tokens to {args.output}")


if __name__ == "__main__":
    main()
