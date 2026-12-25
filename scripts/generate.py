"""Generate text from a trained KRD AI checkpoint."""
from __future__ import annotations

import argparse

import torch

from krd_ai.model import KRDTransformer, ModelConfig
from krd_ai.tokenizer import KRDTokenizer


def choose_device(requested: str) -> torch.device:
    if requested != "auto":
        return torch.device(requested)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate text with KRD AI.")
    parser.add_argument("--checkpoint", default="checkpoints/latest.pt")
    parser.add_argument("--tokenizer", default="tokenizer/krd.model")
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--max-new-tokens", type=int, default=80)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-k", type=int, default=40)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()

    if args.max_new_tokens < 1:
        parser.error("--max-new-tokens must be positive")
    if args.top_k < 1:
        parser.error("--top-k must be positive")
    if args.temperature <= 0:
        parser.error("--temperature must be greater than zero")

    device = choose_device(args.device)
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    if "model_config" not in checkpoint or "model_state_dict" not in checkpoint:
        raise ValueError("Checkpoint is missing model_config or model_state_dict.")

    config = ModelConfig(**checkpoint["model_config"])
    tokenizer = KRDTokenizer(args.tokenizer)
    if tokenizer.vocab_size != config.vocab_size:
        raise ValueError(
            f"Tokenizer vocab ({tokenizer.vocab_size}) does not match "
            f"checkpoint vocab ({config.vocab_size})."
        )

    model = KRDTransformer(config)
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    model.to(device)
    model.eval()

    prompt_ids = tokenizer.encode(args.prompt)
    if not prompt_ids:
        raise ValueError("Prompt produced no tokens.")
    input_ids = torch.tensor([prompt_ids], dtype=torch.long, device=device)

    with torch.inference_mode():
        output_ids = model.generate(
            input_ids,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            top_k=args.top_k,
        )[0].tolist()

    print(tokenizer.decode(output_ids), end="")


if __name__ == "__main__":
    main()
