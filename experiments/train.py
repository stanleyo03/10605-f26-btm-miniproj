"""
Training for experiments A4 (continued training) and B1-B4 (multi-teacher distillation): a dense GPT-2
student, started from a provided checkpoint or a merge, trained on an equal mix of the four pools.

    loss = alpha * tau^2 * KL(teacher_tau || student_tau) + (1 - alpha) * CE

where the teacher of every sequence is the expert of its domain (each micro-batch holds one domain, so it
costs one teacher forward pass). --alpha 0 is plain next-token training and loads no teachers.

    python3 experiments/train.py --name B1-mix-30M --init generalist --alpha 0.5 --tokens 30e6
    python3 experiments/train.py --name A4-merge-ce-30M --init merge:results/r1_merge/best_merge.json --tokens 30e6

--init: seed | generalist | expert_<domain> | merge:<best_merge.json or a JSON file with a "spec">.
--student: gpt (the provided 124M architecture), deep (the init plus --extra-layers identity-initialized
layers, code/students.py), or moe (the --init checkpoint's trunk with the four experts' MLPs behind a
per-token router). The MoE router is trained with domain labels: cross-entropy of every token's routing
logits against its sequence's domain, weight --router-weight; for the first --router-warmup steps the
experts are chosen by the label instead of the router. For the MoE student only the attention and the
expert MLPs are compiled; its sparse dispatch stays eager.
Schedule: linear warmup, constant, then linear decay to zero over the last --decay-frac of the steps.
At the end the model is scored on all of dev with fast_eval and recorded under --name (and every
--also-record name, for one run that fills several report rows). train_hours is the wall-clock time from
start to the end of training, loading and compilation included: what the run would cost in a recipe.
The weights go to runs/<name>/model.bin with model_def.py, so create_submission.py can check them.
"""

import argparse
import json
import math
import os
import shutil
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "code"))
import data  # noqa: E402
import fast_eval  # noqa: E402
import gpt  # noqa: E402
import merging  # noqa: E402
import students  # noqa: E402

DOMAINS = merging.DOMAINS
VOCAB = 50257


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--name", required=True, help="result name")
    p.add_argument("--also-record", nargs="*", default=[], help="more names to record the same result under")
    p.add_argument("--init", default="generalist", help="seed | generalist | expert_<d> | merge:<json file>")
    p.add_argument("--student", choices=["gpt", "deep", "moe"], default="gpt", help="student architecture")
    p.add_argument("--extra-layers", type=int, default=3, help="layers added by --student deep")
    p.add_argument("--router-weight", type=float, default=0.1, help="weight of the MoE routing loss")
    p.add_argument("--router-warmup", type=int, default=50, help="steps of label-forced MoE routing")
    p.add_argument("--router-input", choices=["token", "prefix"], default="token",
                   help="MoE router reads the token's state, or the running mean over the prefix")
    p.add_argument("--dense-layers", type=int, default=0, help="MoE: first k layers keep the trunk's dense MLP")
    p.add_argument("--alpha", type=float, default=0.0, help="weight of the distillation term (0: plain CE)")
    p.add_argument("--tau", type=float, default=1.0, help="distillation temperature")
    p.add_argument("--tokens", type=float, required=True, help="training tokens, e.g. 30e6")
    p.add_argument("--batch-size", type=int, default=32, help="sequences of 2,048 tokens per step")
    p.add_argument("--micro-batch", type=int, default=4, help="sequences per forward pass")
    p.add_argument("--lr", type=float, default=3e-4, help="peak learning rate")
    p.add_argument("--warmup", type=int, default=20, help="warmup steps")
    p.add_argument("--decay-frac", type=float, default=0.2, help="fraction of steps in the final linear decay")
    p.add_argument("--weight-decay", type=float, default=0.3816, help="the provided models' own weight decay")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--log-every", type=int, default=20)
    p.add_argument("--eval-every", type=int, default=0, help="steps between quick dev estimates (0: none)")
    p.add_argument("--max-windows", type=int, help="final eval on this many windows per domain (smoke tests)")
    p.add_argument("--no-compile", action="store_true")
    p.add_argument("--no-save", action="store_true", help="do not write the weights")
    p.add_argument("--out", help="output directory (default runs/<name>)")
    return p.parse_args()


def main():
    t0 = time.time()
    args = parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("PyTorch sees no GPU")
    device = "cuda"
    accum = args.batch_size // args.micro_batch
    assert args.batch_size % args.micro_batch == 0 and accum % len(DOMAINS) == 0, \
        "batch-size / micro-batch must be a multiple of 4 (one domain per micro-batch, all domains every step)"
    out = args.out or os.path.join(ROOT, "runs", args.name)
    os.makedirs(out, exist_ok=True)
    log_file = open(os.path.join(out, "train.log"), "w")

    def log(msg):
        line = f"[{time.time() - t0:7.0f}s] {msg}"
        print(line, flush=True)
        log_file.write(line + "\n")
        log_file.flush()

    log(f"settings: {vars(args)}")
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    torch.set_float32_matmul_precision("high")

    # ---- student -------------------------------------------------------------------------------------
    init_spec = None
    if args.init.startswith("merge:"):
        with open(args.init[len("merge:"):]) as f:
            init_spec = json.load(f)
        init_spec = init_spec.get("spec", init_spec)
        header, ckpts = merging.load_checkpoints(device)
        model = fast_eval.model_from_params(header, merging.merge(ckpts, init_spec), device)
        del ckpts
        torch.cuda.empty_cache()
        log(f"student: merge {init_spec}")
    else:
        path = os.path.join(ROOT, "models", f"{args.init}.bin")
        header = gpt.read_header(path)
        model = gpt.load(path, device)
        log(f"student: {args.init}")
    if args.student == "deep":
        model = students.deep_from_gpt(model, args.extra_layers)
        header = students.deep_header(header, model.config.n_layer)
        log(f"deep student: {model.config.n_layer} layers, new ones after layers "
            f"{students.extra_positions(model.config.n_layer - args.extra_layers, args.extra_layers)}")
    elif args.student == "moe":
        assert init_spec is None, "the MoE student takes its trunk from a checkpoint, not a merge"
        del model
        model = students.moe_from_checkpoints(os.path.join(ROOT, "models"), device, trunk=args.init,
                                              dense_layers=args.dense_layers, router_input=args.router_input)
        log(f"MoE student: trunk {args.init}, experts {', '.join(DOMAINS)}, router input {args.router_input}, "
            f"dense layers {args.dense_layers}")
    log(f"student parameters: {sum(p.numel() for p in model.parameters()):,}")
    moe = args.student == "moe"
    model.train()

    # ---- teachers: the expert of each domain -----------------------------------------------------------
    teachers = None
    if args.alpha > 0:
        teachers = [gpt.load(os.path.join(ROOT, "models", f"expert_{d}.bin"), device) for d in DOMAINS]
        for t in teachers:
            t.requires_grad_(False)
        log("teachers: " + ", ".join(f"expert_{d}" for d in DOMAINS))

    alpha, tau = args.alpha, args.tau

    def loss_fn(logits, y, t_logits):
        s = logits.float().view(-1, VOCAB)
        ce = F.cross_entropy(s, y.reshape(-1))
        if t_logits is None:
            return ce, ce, torch.zeros_like(ce)
        log_ps = F.log_softmax(s / tau, dim=-1)
        log_pt = F.log_softmax(t_logits.float().view(-1, VOCAB) / tau, dim=-1)
        kl = F.kl_div(log_ps, log_pt, log_target=True, reduction="batchmean") * tau ** 2
        return alpha * kl + (1 - alpha) * ce, ce, kl

    run_model, run_teachers, run_loss = model, teachers, loss_fn
    if not args.no_compile:
        if moe:
            students.compile_moe(model)  # attention and expert MLPs; the routing stays eager
        run_model = model if moe else torch.compile(model)
        run_teachers = [torch.compile(t) for t in teachers] if teachers else None
        run_loss = torch.compile(loss_fn)

    # ---- data: micro-batch k of every step comes from domain k mod 4 -------------------------------------
    pools = [data.read_tokens(os.path.join(ROOT, "pool", f"{d}.bin")) for d in DOMAINS]
    T = model.config.block_size

    def get_batch(d, n):
        pool = pools[d]
        starts = rng.integers(0, len(pool) - T - 1, size=n)
        xy = torch.from_numpy(np.stack([pool[s:s + T + 1] for s in starts]).astype(np.int64)).to(device, non_blocking=True)
        return xy[:, :-1], xy[:, 1:]

    # ---- optimizer and schedule ---------------------------------------------------------------------------
    optimizer = torch.optim.AdamW(gpt.optimizer_groups(model, args.weight_decay), lr=args.lr, betas=(0.9, 0.95),
                                  eps=1e-8, fused=True)
    steps = math.ceil(args.tokens / (args.batch_size * T))
    decay_start = steps - max(1, round(args.decay_frac * steps))

    def lr_at(step):
        if step < args.warmup:
            return args.lr * (step + 1) / args.warmup
        if step >= decay_start:
            return args.lr * (steps - step) / (steps - decay_start)
        return args.lr

    log(f"{steps} steps x {args.batch_size * T:,} tokens = {steps * args.batch_size * T / 1e6:.1f}M tokens; "
        f"decay from step {decay_start}")

    # ---- train ------------------------------------------------------------------------------------------
    t_train = time.time()
    sums = torch.zeros(5, device=device)  # loss, ce, kl, router loss, router accuracy
    for step in range(steps):
        for group in optimizer.param_groups:
            group["lr"] = lr_at(step) * group["lr_mult"]
        for k in range(accum):
            d = k % len(DOMAINS)
            x, y = get_batch(d, args.micro_batch)
            with torch.autocast(device, dtype=torch.bfloat16):
                if moe:
                    forced = torch.full((x.shape[0],), d, device=device) if step < args.router_warmup else None
                    logits = run_model(x, route=forced)
                else:
                    logits = run_model(x)
                t_logits = None
                if run_teachers is not None:
                    with torch.no_grad():
                        t_logits = run_teachers[d](x)
            loss, ce, kl = run_loss(logits, y, t_logits)
            r_loss = r_acc = torch.zeros((), device=device)
            if moe:
                rl = torch.stack(model.router_logits).float()            # [layers, B, T, E]
                target = torch.full(rl.shape[:-1], d, device=device)
                r_loss = F.cross_entropy(rl.reshape(-1, rl.shape[-1]), target.reshape(-1))
                r_acc = (rl.argmax(-1) == d).float().mean()
                loss = loss + args.router_weight * r_loss
            (loss / accum).backward()
            sums += torch.stack([loss.detach(), ce.detach(), kl.detach(), r_loss.detach(), r_acc]) / accum
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        if (step + 1) % args.log_every == 0 or step + 1 == steps:
            n = args.log_every if (step + 1) % args.log_every == 0 else (step + 1) % args.log_every
            l, c, kl_, rl_, ra_ = (sums / n).tolist()
            sums.zero_()
            tps = (step + 1) * args.batch_size * T / (time.time() - t_train)
            router = f" | router loss {rl_:.3f} acc {ra_:.3f}" if moe else ""
            log(f"step {step + 1}/{steps} | loss {l:.4f} | ce {c:.4f} | kl {kl_:.4f}{router} | lr {lr_at(step):.2e} | "
                f"{tps / 1e3:.1f}k tok/s")
        if args.eval_every and (step + 1) % args.eval_every == 0 and step + 1 < steps:
            q = fast_eval.evaluate(model, max_windows=16)
            log("quick dev " + " | ".join(f"{d} {v:.4f}" for d, v in q["losses"].items()) + f" | mean {q['mean']:.4f}")

    train_seconds = time.time() - t0
    tokens_done = steps * args.batch_size * T
    loop_tps = tokens_done / (time.time() - t_train)
    log(f"training done: {tokens_done / 1e6:.1f}M tokens, {train_seconds / 60:.1f} min from start "
        f"({loop_tps / 1e3:.1f}k tok/s in the loop, compilation included)")

    # ---- evaluate, record, save --------------------------------------------------------------------------
    result = fast_eval.evaluate(model, max_windows=args.max_windows)
    config = {**vars(args), "init_spec": init_spec, "steps": steps}
    extra = {"parameters": sum(p.numel() for p in model.parameters())}
    if moe:
        extra["router_accuracy"] = router_accuracy(model, device)
        log(f"dev routing accuracy (share of tokens sent to their domain's expert, by layer): {extra['router_accuracy']}")
    for name in [args.name] + args.also_record:
        fast_eval.record(name, result, config=config, train_hours=train_seconds / 3600, tokens=tokens_done,
                         tokens_per_sec=loop_tps, **extra)
    log(fast_eval.summary_line(args.name, result))
    if not args.no_save:
        if moe:
            students.save_moe(model, out)
            shutil.copy(os.path.join(ROOT, "code", "students.py"), os.path.join(out, "students.py"))
            shutil.copy(os.path.join(ROOT, "solutions", "moe_model_def.py"), os.path.join(out, "model_def.py"))
            log(f"saved {out}/model.pt, students.py and model_def.py")
        else:
            gpt.save(model, os.path.join(out, "model.bin"), header)
            shutil.copy(os.path.join(ROOT, "solutions", "gpt_model_def.py"), os.path.join(out, "model_def.py"))
            log(f"saved {out}/model.bin and model_def.py")


@torch.no_grad()
def router_accuracy(model, device, windows=8):
    """Per layer: the share of dev tokens (8 windows per domain) the router sends to their domain's expert."""
    T = model.config.block_size
    hits = None
    total = 0
    for d, name in enumerate(DOMAINS):
        tokens = fast_eval._file_tokens(os.path.join(fast_eval.DEV, f"{name}.bin"), device)
        for i in fast_eval.window_indices((tokens.numel() - 1) // T, windows):
            with torch.autocast(device, dtype=torch.bfloat16):
                model(tokens[int(i) * T:(int(i) + 1) * T][None])
            h = torch.tensor([(rl.argmax(-1) == d).float().sum().item() for rl in model.router_logits])
            hits = h if hits is None else hits + h
            total += T
    return [round(h / total, 3) for h in hits.tolist()]


if __name__ == "__main__":
    main()
