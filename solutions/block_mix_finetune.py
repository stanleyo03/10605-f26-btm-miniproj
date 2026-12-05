"""Rebuild a selected block recipe from provided models, then train on pool/.

This is a standalone final recipe: it does not load search-produced weights.
It never selects a model or reads training tokens from dev/.
"""

import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch
import torch.nn.functional as F

from block_mix import ROOT, DOMAINS, build_candidate, write_json
import data
import gpt


def sample_batch(pools, rng, batch_size, length, device):
    rows = []
    for _ in range(batch_size):
        pool = pools[rng.integers(len(pools))]
        start = rng.integers(len(pool) - length)
        rows.append(pool[start:start + length + 1])
    xy = torch.from_numpy(np.stack(rows).astype(np.int64)).to(device)
    return xy[:, :-1], xy[:, 1:]


def learning_rate(step, steps, warmup, peak):
    if step < warmup:
        return peak * (step + 1) / warmup
    return peak * (steps - step) / max(1, steps - warmup)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--recipe", type=Path, required=True, help="selected recipe JSON, not model weights")
    parser.add_argument("--out", type=Path, required=True, help="new output directory")
    parser.add_argument("--models", type=Path, default=ROOT / "models")
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--micro-batch", type=int, default=4)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--weight-decay", type=float, default=0.3816)
    parser.add_argument("--log-every", type=int, default=10)
    parser.add_argument("--seed", type=int, default=0, help="training seed; independent of source selection")
    args = parser.parse_args()
    if min(args.steps, args.batch_size, args.micro_batch, args.log_every) < 1:
        parser.error("steps, batch sizes, and log-every must be positive")
    if args.batch_size % args.micro_batch:
        parser.error("batch-size must be a multiple of micro-batch")
    if not 0 <= args.warmup <= args.steps or args.lr <= 0 or args.weight_decay < 0:
        parser.error("Require 0 <= warmup <= steps, lr > 0, and weight-decay >= 0")
    if not torch.cuda.is_available():
        parser.error("CUDA is required. Use the assignment GPU and torch==2.10.0.")

    recipe_start = time.perf_counter()
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    recipe = json.loads(args.recipe.read_text())
    header = build_candidate(recipe, args.out, args.models)
    settings = {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()}
    write_json(args.out / "training.json", settings)
    model = gpt.load(args.out / "model.bin", "cuda").train()
    pools = [data.read_tokens(ROOT / "pool" / f"{domain}.bin") for domain in DOMAINS]
    length = model.config.block_size
    if any(len(pool) <= length for pool in pools):
        raise ValueError("Each pool must contain at least context length + 1 tokens.")
    optimizer = torch.optim.AdamW(gpt.optimizer_groups(model, args.weight_decay),
                                  lr=args.lr, betas=(0.9, 0.95), eps=1e-8, fused=True)
    accum = args.batch_size // args.micro_batch
    with (args.out / "train.log").open("a", encoding="utf-8") as stream:
        def log(message):
            print(message, flush=True)
            stream.write(message + "\n")
            stream.flush()

        log(f"settings: {json.dumps(settings)}")
        log("all model parameters are trained; domains sampled uniformly")
        torch.cuda.synchronize()
        training_start = time.perf_counter()
        optimizer.zero_grad(set_to_none=True)
        for step in range(args.steps):
            lr = learning_rate(step, args.steps, args.warmup, args.lr)
            for group in optimizer.param_groups:
                group["lr"] = lr * group["lr_mult"]
            step_loss = 0.0
            for _ in range(accum):
                x, y = sample_batch(pools, rng, args.micro_batch, length, "cuda")
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    logits = model(x)
                loss = F.cross_entropy(logits.float().reshape(-1, logits.size(-1)), y.reshape(-1))
                if not torch.isfinite(loss).item():
                    raise RuntimeError(f"Non-finite loss at step {step + 1}; stop this run.")
                (loss / accum).backward()
                step_loss += loss.item() / accum
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            if (step + 1) % args.log_every == 0 or step + 1 == args.steps:
                log(f"step {step + 1}/{args.steps} | loss {step_loss:.4f} | lr {lr:.2e}")
        torch.cuda.synchronize()
        train_seconds = time.perf_counter() - training_start
        temporary = args.out / "trained.bin.tmp"
        gpt.save(model, temporary, header)
        temporary.replace(args.out / "model.bin")
        total_seconds = time.perf_counter() - recipe_start
        metrics = dict(training_seconds=train_seconds, recipe_seconds=total_seconds,
                       training_gpu_hours=train_seconds / 3600,
                       tokens=args.steps * args.batch_size * length,
                       gpu=torch.cuda.get_device_name(0), torch_version=torch.__version__)
        write_json(args.out / "training_complete.json", metrics)
        log(json.dumps(metrics))
        log("saved trained model.bin; evaluate this output directory separately")


if __name__ == "__main__":
    main()
