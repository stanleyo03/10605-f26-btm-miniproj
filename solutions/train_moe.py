"""Build from release weights, train routers, then optionally train all weights."""

import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch
import torch.nn.functional as F

from build_moe import ROOT, DEFAULT_LAYERS, build_model, fresh_directory, save_model, write_json
from moe_model_def import DOMAINS
import data
import gpt


def sample_batch(pools, rng, batch, length, device):
    domains = rng.integers(len(pools), size=batch)
    rows = []
    for domain in domains:
        pool = pools[domain]
        start = rng.integers(len(pool) - length)
        rows.append(pool[start:start + length + 1])
    xy = torch.from_numpy(np.stack(rows).astype(np.int64)).to(device)
    return xy[:, :-1], xy[:, 1:], torch.tensor(domains, dtype=torch.long, device=device)


def router_loss(scores, domains):
    targets = domains[None, :, None].expand(scores.shape[:-1])
    return F.cross_entropy(scores.float().reshape(-1, len(DOMAINS)), targets.reshape(-1))


def set_stage(model, stage):
    if stage not in ("routers", "joint"):
        raise ValueError("Stage must be routers or joint")
    for name, parameter in model.named_parameters():
        parameter.requires_grad_(stage == "joint" or ".mlp.router." in name)
        parameter.grad = None


def make_optimizer(model, lr, decay):
    groups = gpt.optimizer_groups(model, decay)
    for group in groups:
        group["params"] = [p for p in group["params"] if p.requires_grad]
    groups = [group for group in groups if group["params"]]
    return torch.optim.AdamW(groups, lr=lr, betas=(0.9, 0.95), eps=1e-8,
                             fused=next(model.parameters()).device.type == "cuda")


def synchronize(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def train_stage(model, pools, args, stage, steps, peak_lr, log, metrics_file):
    set_stage(model, stage)
    device = next(model.parameters()).device
    optimizer = make_optimizer(model, peak_lr, args.weight_decay)
    # Reset at the stage boundary: joint runs use the same sampled data regardless of router steps.
    rng = np.random.default_rng(args.seed + (1 if stage == "joint" else 0))
    accum = args.batch_size // args.micro_batch
    warmup = min(args.warmup, steps)
    model.train()
    synchronize(device)
    start = time.perf_counter()
    log(f"stage={stage}; steps={steps}; trainable={sum(p.numel() for p in model.parameters() if p.requires_grad)}")
    for step in range(steps):
        lr = peak_lr * ((step + 1) / warmup if step < warmup else
                        (steps - step) / max(1, steps - warmup))
        for group in optimizer.param_groups:
            group["lr"] = lr * group["lr_mult"]
        optimizer.zero_grad(set_to_none=True)
        totals = dict(loss=0.0, router_loss=0.0, lm_loss=0.0)
        counts = torch.zeros(len(model.routed_layers), 4, 4, dtype=torch.long, device=device)
        for _ in range(accum):
            x, y, labels = sample_batch(pools, rng, args.micro_batch, model.config.block_size, device)
            with torch.autocast(device.type, dtype=torch.bfloat16):
                logits, scores = model.forward_with_routes(x, vocabulary=stage == "joint")
            route_loss = router_loss(scores, labels)
            lm_loss = F.cross_entropy(logits.float().reshape(-1, logits.size(-1)), y.reshape(-1)) if stage == "joint" else None
            loss = route_loss if stage == "routers" else lm_loss + args.router_weight * route_loss
            if not torch.isfinite(loss).item():
                raise RuntimeError(f"Non-finite loss at {stage} step {step + 1}")
            (loss / accum).backward()
            totals["loss"] += loss.item() / accum
            totals["router_loss"] += route_loss.item() / accum
            if lm_loss is not None:
                totals["lm_loss"] += lm_loss.item() / accum
            with torch.no_grad():
                choices = scores.argmax(dim=-1)
                domain_ids = labels[:, None].expand_as(choices[0])
                for layer in range(len(model.routed_layers)):
                    counts[layer] += torch.bincount(
                        (domain_ids * 4 + choices[layer]).reshape(-1), minlength=16).view(4, 4)
        torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad],
                                      1.0, error_if_nonfinite=True)
        optimizer.step()
        if (step + 1) % args.log_every == 0 or step + 1 == steps:
            record = dict(stage=stage, step=step + 1, lr=lr, **totals,
                          elapsed_seconds=time.perf_counter() - start,
                          routed_layers=model.routed_layers, route_counts=counts.cpu().tolist())
            if stage == "routers":
                record["lm_loss"] = None
            metrics_file.write(json.dumps(record) + "\n")
            metrics_file.flush()
            log(f"{stage} {step + 1}/{steps}: loss={totals['loss']:.4f}, router={totals['router_loss']:.4f}")
    synchronize(device)
    return time.perf_counter() - start


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--models", type=Path, default=ROOT / "models")
    parser.add_argument("--layers", type=int, nargs="+", default=DEFAULT_LAYERS)
    parser.add_argument("--router-steps", type=int, default=100)
    parser.add_argument("--joint-steps", type=int, default=0, help="0 keeps all supplied weights frozen")
    parser.add_argument("--router-lr", type=float, default=1e-3)
    parser.add_argument("--lr", type=float, default=3e-4, help="joint-training peak LR before muP multipliers")
    parser.add_argument("--router-weight", type=float, default=0.1)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--micro-batch", type=int, default=2)
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--weight-decay", type=float, default=0.3816)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--log-every", type=int, default=10)
    args = parser.parse_args()
    if min(args.batch_size, args.micro_batch, args.log_every) < 1 or args.batch_size % args.micro_batch:
        parser.error("Positive batch sizes required; batch-size must be a multiple of micro-batch")
    if min(args.router_steps, args.joint_steps, args.warmup) < 0 or args.router_steps + args.joint_steps == 0:
        parser.error("Nonnegative stage lengths and warmup required; train at least one step")
    if min(args.router_lr, args.lr, args.router_weight) <= 0 or args.weight_decay < 0:
        parser.error("Learning rates and router-weight must be positive; decay must be nonnegative")
    if not torch.cuda.is_available():
        parser.error("CUDA is required. Use the assignment GPU and torch==2.10.0.")
    start = time.perf_counter()
    fresh_directory(args.out)
    torch.manual_seed(args.seed)
    settings = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    settings["domains"] = list(DOMAINS)
    write_json(args.out / "settings.json", settings)
    model = build_model(args.models, args.layers).to("cuda")
    pools = [data.read_tokens(ROOT / "pool" / f"{domain}.bin") for domain in DOMAINS]
    if any(len(pool) <= model.config.block_size for pool in pools):
        raise ValueError("Each pool must contain at least context length + 1 tokens")
    durations = {}
    with (args.out / "train.log").open("w", encoding="utf-8") as stream, \
            (args.out / "metrics.jsonl").open("w", encoding="utf-8") as metrics:
        def log(message):
            print(message, flush=True)
            stream.write(message + "\n")
            stream.flush()

        log(json.dumps(settings))
        for stage, steps, lr in (("routers", args.router_steps, args.router_lr),
                                 ("joint", args.joint_steps, args.lr)):
            if not steps:
                continue
            durations[stage] = train_stage(model, pools, args, stage, steps, lr, log, metrics)
            if stage == "routers" and args.joint_steps:
                save_model(model, args.out / "router_only")
                write_json(args.out / "router_only" / "settings.json", settings)
                # Copy the router-stage log before joint training appends more records.
                (args.out / "router_only" / "train.log").write_text(
                    (args.out / "train.log").read_text(encoding="utf-8"), encoding="utf-8")
        save_model(model, args.out)
        completion = dict(stage_seconds=durations, training_seconds=sum(durations.values()),
                          training_gpu_hours=sum(durations.values()) / 3600,
                          recipe_seconds=time.perf_counter() - start,
                          parameters=sum(p.numel() for p in model.parameters()),
                          tokens=(args.router_steps + args.joint_steps) * args.batch_size * model.config.block_size,
                          gpu=torch.cuda.get_device_name(0), torch_version=str(torch.__version__))
        write_json(args.out / "training_complete.json", completion)
        log(json.dumps(completion))


if __name__ == "__main__":
    main()
