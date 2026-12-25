"""Minimal next-token pretraining loop for the KRD AI prototype."""
from __future__ import annotations

import argparse
import math
import random
from pathlib import Path

import numpy as np
import torch
import yaml

from krd_ai.data import TokenBatcher
from krd_ai.model import KRDTransformer, ModelConfig, count_parameters
from krd_ai.tokenizer import KRDTokenizer


def load_yaml(path: str) -> dict:
    with Path(path).open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-config", default="config/model.yaml")
    parser.add_argument("--training-config", default="config/training.yaml")
    parser.add_argument("--tokens", default="data/processed/tokens.npy")
    parser.add_argument("--tokenizer", default="tokenizer/krd.model")
    parser.add_argument("--output", default="checkpoints")
    parser.add_argument(
        "--resume",
        default=None,
        help="Optional checkpoint path to resume model and optimizer state",
    )
    args = parser.parse_args()

    model_cfg = ModelConfig.from_yaml(args.model_config)
    tokenizer = KRDTokenizer(args.tokenizer)
    model_cfg.vocab_size = tokenizer.vocab_size
    train_cfg = load_yaml(args.training_config)["training"]
    seed = int(train_cfg["seed"])
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        device = torch.device("cuda")
    elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")

    token_path = Path(args.tokens)
    if not token_path.is_file():
        raise FileNotFoundError(
            f"Token data not found: {token_path}. Run scripts/prepare_data.py first."
        )
    tokens = np.load(token_path, mmap_mode="r")
    block_length = model_cfg.context_length + 1
    block_count = len(tokens) // block_length
    if block_count < 2:
        raise ValueError("Corpus is too small for separate train and validation blocks")

    # Shuffle non-overlapping windows before splitting so validation sees a
    # representative mixture of languages and source types rather than only
    # the final source appended to the corpus.
    usable_tokens = block_count * block_length
    token_blocks = np.asarray(tokens[:usable_tokens]).reshape(block_count, block_length)
    permutation = np.random.default_rng(seed).permutation(block_count)
    split = int(block_count * 0.9)
    if split < 1 or block_count - split < 1:
        raise ValueError("Corpus needs at least two blocks for train/validation")
    train_batches = TokenBatcher(
        token_blocks[permutation[:split]], model_cfg.context_length, int(train_cfg["batch_size"]), device
    )
    val_batches = TokenBatcher(
        token_blocks[permutation[split:]], model_cfg.context_length, int(train_cfg["batch_size"]), device
    )

    model = KRDTransformer(model_cfg).to(device)
    print(f"Device: {device}")
    print(f"Trainable parameters: {count_parameters(model):,}")
    print(f"Token blocks: {block_count:,} (train={split:,}, validation={block_count - split:,})")

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(train_cfg["learning_rate"]),
        weight_decay=float(train_cfg["weight_decay"]),
    )
    max_steps = int(train_cfg["max_steps"])
    warmup_steps = int(train_cfg["warmup_steps"])
    min_lr = float(train_cfg["min_learning_rate"])
    peak_lr = float(train_cfg["learning_rate"])
    accumulation = int(train_cfg["gradient_accumulation_steps"])
    eval_interval = int(train_cfg["evaluation_interval"])
    save_interval = int(train_cfg["save_interval"])
    grad_clip = float(train_cfg["gradient_clip_norm"])

    start_step = 0
    if args.resume:
        resume_path = Path(args.resume)
        if not resume_path.is_file():
            raise FileNotFoundError(resume_path)
        checkpoint = torch.load(resume_path, map_location=device, weights_only=True)
        model.load_state_dict(checkpoint["model_state_dict"])
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        start_step = int(checkpoint["step"])
        if start_step >= max_steps:
            raise ValueError(
                f"Checkpoint step {start_step} already reaches max_steps={max_steps}; "
                "increase max_steps to continue training."
            )
        print(f"Resuming from step {start_step}: {resume_path}")

    use_amp = device.type == "cuda" and train_cfg.get("precision", "auto") != "fp32"
    amp_dtype = (
        torch.bfloat16
        if use_amp and torch.cuda.is_bf16_supported()
        else torch.float16
    )
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp and amp_dtype == torch.float16)

    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    def learning_rate(step: int) -> float:
        if warmup_steps > 0 and step < warmup_steps:
            return peak_lr * (step + 1) / warmup_steps
        progress = (step - warmup_steps) / max(1, max_steps - warmup_steps)
        progress = min(1.0, max(0.0, progress))
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return min_lr + (peak_lr - min_lr) * cosine

    @torch.no_grad()
    def evaluate() -> float:
        model.eval()
        losses = []
        for _ in range(10):
            x, y = val_batches.get_batch()
            with torch.autocast(
                device_type="cuda", dtype=amp_dtype, enabled=use_amp
            ):
                _, loss = model(x, y)
            losses.append(float(loss.item()))
        model.train()
        return sum(losses) / len(losses)

    model.train()
    for step in range(start_step, max_steps):
        lr = learning_rate(step)
        for group in optimizer.param_groups:
            group["lr"] = lr

        optimizer.zero_grad(set_to_none=True)
        accumulated_loss = 0.0
        for _ in range(accumulation):
            x, y = train_batches.get_batch()
            with torch.autocast(
                device_type="cuda", dtype=amp_dtype, enabled=use_amp
            ):
                _, loss = model(x, y)
                scaled_loss = loss / accumulation
            scaler.scale(scaled_loss).backward()
            accumulated_loss += float(loss.detach().item())

        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        scaler.step(optimizer)
        scaler.update()

        if (step + 1) % eval_interval == 0:
            val_loss = evaluate()
            print(
                f"step {step + 1}/{max_steps} "
                f"train_loss={accumulated_loss / accumulation:.4f} "
                f"val_loss={val_loss:.4f} lr={lr:.6g}"
            )

        if (step + 1) % save_interval == 0 or step + 1 == max_steps:
            checkpoint = {
                "step": step + 1,
                "model_config": model_cfg.__dict__,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "validation_loss": evaluate(),
            }
            torch.save(checkpoint, output_dir / "latest.pt")

    print(f"Training finished. Checkpoint: {output_dir / 'latest.pt'}")


if __name__ == "__main__":
    main()
