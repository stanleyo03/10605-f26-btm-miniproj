"""
Fast dev-set evaluation for experiments. Same metric as create_submission.py (non-overlapping 2,048-token
windows, mean next-token cross-entropy in nats under bf16 autocast, averaged over the four domains), but:
- it scores a model held in memory, so a merge or a training checkpoint never has to be written out;
- it keeps every window's loss, so code/results_table.py can compute paired bootstrap intervals later
  without running anything again;
- it appends one JSON line per result to results.jsonl, with the config and the training A10G-hours.
It does not check parameter counts or causality: run create_submission.py on finished solutions.

In an experiment script (put code/ on sys.path first):

    import fast_eval
    model = fast_eval.model_from_params(header, params, "cuda")   # e.g. a merge, never saved
    result = fast_eval.evaluate(model)
    fast_eval.record("A2-seed-lam0.50", result, config={"base": "seed", "lam": 0.5}, train_hours=0.0)

From the shell:

    python3 code/fast_eval.py --baselines                            # seed, generalist, 4 experts, oracle
    python3 code/fast_eval.py --checkpoint runs/x/model.bin --name B1-ce
    python3 code/fast_eval.py --solution runs/x --name final --train-hours 1.7   # any model_def.py dir

Records go to $RESULTS_DIR/results.jsonl, and window losses to $RESULTS_DIR/windows/<name>.npz.
infra/run_queue.sh sets RESULTS_DIR to results/<queue name>; elsewhere the default is results/local.
With --max-windows N (or max_windows=N) only N evenly spaced windows per domain are scored: a quick
estimate while training, marked "subset" and left out of the report table by default.
"""

import argparse
import importlib.util
import json
import math
import os
import subprocess
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

CODE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(CODE)
sys.path.insert(0, CODE)
import data  # noqa: E402
import gpt  # noqa: E402

DOMAINS = ["math", "code", "medicine", "history"]
T = 2048
VOCAB = 50257
DEV = os.path.join(ROOT, "dev")

_tokens = {}  # (path, device) -> int64 tensor of the whole file, loaded once


def _file_tokens(path, device):
    key = (path, str(device))
    if key not in _tokens:
        _tokens[key] = torch.from_numpy(data.read_tokens(path).astype("int64")).to(device)
    return _tokens[key]


def window_indices(n, max_windows=None):
    """All n windows, or max_windows of them evenly spaced (always the same ones)."""
    if max_windows is None or max_windows >= n:
        return np.arange(n)
    return np.unique(np.linspace(0, n - 1, max_windows).round().astype(int))


@torch.no_grad()
def window_losses(model, tokens, batch=8, max_windows=None):
    """Mean next-token cross-entropy of each non-overlapping T-token window of `tokens` (a 1-D tensor)."""
    n = (tokens.numel() - 1) // T
    idx = window_indices(n, max_windows)
    device_type = tokens.device.type
    out = []
    for s in range(0, len(idx), batch):
        starts = [int(i) * T for i in idx[s:s + batch]]
        x = torch.stack([tokens[a:a + T] for a in starts])
        y = torch.stack([tokens[a + 1:a + T + 1] for a in starts])
        with torch.autocast(device_type, dtype=torch.bfloat16):
            logits = model(x)
        ce = F.cross_entropy(logits[..., :VOCAB].float().reshape(-1, VOCAB), y.reshape(-1), reduction="none")
        out.append(ce.view(len(starts), T).mean(1).double().cpu())
        del logits, ce
    return torch.cat(out).numpy(), idx


def evaluate(model, data_dir=DEV, batch=8, max_windows=None, device=None, domains=DOMAINS):
    """Score `model` on every domain. Returns losses per domain, their mean, and every window's loss.
    The model's train/eval mode is restored afterwards, so this can be called inside a training loop."""
    device = device or next(model.parameters()).device
    was_training = model.training
    model.eval()
    start = time.time()
    windows, indices, subset = {}, {}, False
    try:
        for d in domains:
            tokens = _file_tokens(os.path.join(data_dir, f"{d}.bin"), device)
            windows[d], indices[d] = window_losses(model, tokens, batch, max_windows)
            subset |= len(indices[d]) < (tokens.numel() - 1) // T
    finally:
        model.train(was_training)
    losses = {d: float(w.mean()) for d, w in windows.items()}  # equal-length windows: same as the token mean
    return {"losses": losses, "mean": sum(losses.values()) / len(losses), "windows": windows,
            "window_index": indices, "subset": subset, "data": os.path.basename(os.path.abspath(data_dir)),
            "eval_seconds": time.time() - start}


def model_from_params(header, params, device="cuda"):
    """A GPT module (eval mode) from a released header and {name: tensor}, e.g. a merge built in memory."""
    model = gpt.GPT(gpt.config_from_header(header))
    with torch.no_grad():
        for name, p in model.named_parameters():  # lm_head.weight is tied to wte
            p.copy_(params[name][:p.shape[0]])
    return model.to(device).eval()


def load_solution(directory, device="cuda"):
    """The module returned by <directory>/model_def.py's load_model, as create_submission.py loads it."""
    directory = os.path.abspath(directory)
    sys.path.insert(0, directory)
    spec = importlib.util.spec_from_file_location(f"model_def_{abs(hash(directory))}",
                                                  os.path.join(directory, "model_def.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.load_model(directory, device).eval()


def _code_version():
    if os.environ.get("CODE_VERSION"):
        return os.environ["CODE_VERSION"]
    try:
        v = subprocess.run(["git", "-C", ROOT, "rev-parse", "--short", "HEAD"], capture_output=True, text=True,
                           check=True).stdout.strip()
        dirty = subprocess.run(["git", "-C", ROOT, "diff", "--quiet", "HEAD"]).returncode != 0
        return v + ("-dirty" if dirty else "")
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def results_dir():
    return os.environ.get("RESULTS_DIR") or os.path.join(ROOT, "results", "local")


def record(name, result, config=None, train_hours=None, out_dir=None, **extra):
    """Append the result to results.jsonl and save its window losses. Returns the JSON record."""
    if not name or "/" in name or name.startswith("."):
        raise ValueError(f"bad result name: {name!r}")
    out_dir = out_dir or results_dir()
    os.makedirs(os.path.join(out_dir, "windows"), exist_ok=True)
    windows_file = os.path.join("windows", f"{name}.npz")
    np.savez_compressed(os.path.join(out_dir, windows_file),
                        **{d: w for d, w in result["windows"].items()},
                        **{f"{d}__index": i for d, i in result["window_index"].items()})
    rec = {"name": name, "time": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
           "queue": os.environ.get("QUEUE_NAME", "local"), "code_version": _code_version(),
           "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
           "data": result["data"], "losses": result["losses"], "mean": result["mean"],
           "ppl": math.exp(result["mean"]), "train_hours": train_hours, "subset": result["subset"],
           "n_windows": {d: len(w) for d, w in result["windows"].items()}, "windows_file": windows_file,
           "config": config or {}, **extra}
    with open(os.path.join(out_dir, "results.jsonl"), "a") as f:
        f.write(json.dumps(rec) + "\n")
    return rec


def summary_line(name, result):
    return (f"{name:<28} " + " | ".join(f"{d} {v:.4f}" for d, v in result["losses"].items())
            + f" | mean {result['mean']:.4f}" + (" (subset)" if result["subset"] else "")
            + f"  [{result['eval_seconds']:.0f}s]")


def baselines(device, args):
    """The six provided models, and the oracle: each domain scored by its own expert."""
    results = {}
    for name in ["seed", "generalist"] + [f"expert_{d}" for d in DOMAINS]:
        model = gpt.load(os.path.join(ROOT, "models", f"{name}.bin"), device)
        results[name] = r = evaluate(model, args.data, args.batch, args.max_windows)
        record(name, r, config={"checkpoint": f"models/{name}.bin"}, train_hours=0.0)
        print(summary_line(name, r), flush=True)
        del model
        torch.cuda.empty_cache()
    windows = {d: results[f"expert_{d}"]["windows"][d] for d in DOMAINS}
    oracle = {"windows": windows, "window_index": {d: results[f"expert_{d}"]["window_index"][d] for d in DOMAINS},
              "losses": {d: float(w.mean()) for d, w in windows.items()}, "subset": results["seed"]["subset"],
              "data": results["seed"]["data"], "eval_seconds": 0.0}
    oracle["mean"] = sum(oracle["losses"].values()) / len(DOMAINS)
    record("oracle", oracle, config={"note": "each domain scored by its own expert; a reference, not a model"},
           train_hours=0.0)
    print(summary_line("oracle", oracle))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    what = parser.add_mutually_exclusive_group(required=True)
    what.add_argument("--baselines", action="store_true", help="score the six provided models and the oracle")
    what.add_argument("--checkpoint", help="a checkpoint in the released format (model.bin)")
    what.add_argument("--solution", help="a solution directory with model_def.py")
    parser.add_argument("--name", help="result name (required with --checkpoint / --solution)")
    parser.add_argument("--train-hours", type=float, help="A10G-hours of training that produced the model")
    parser.add_argument("--config", default="{}", help="JSON object of settings to store with the result")
    parser.add_argument("--data", default=DEV, help="directory of <domain>.bin files (default: dev/)")
    parser.add_argument("--batch", type=int, default=8, help="windows per forward pass")
    parser.add_argument("--max-windows", type=int, help="score only this many evenly spaced windows per domain")
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("PyTorch sees no GPU")
    device = "cuda"
    if args.baselines:
        return baselines(device, args)
    if not args.name:
        parser.error("--name is required with --checkpoint / --solution")
    model = gpt.load(args.checkpoint, device) if args.checkpoint else load_solution(args.solution, device)
    result = evaluate(model, args.data, args.batch, args.max_windows)
    config = json.loads(args.config)
    config.setdefault("source", args.checkpoint or args.solution)
    record(args.name, result, config=config, train_hours=args.train_hours)
    print(summary_line(args.name, result))


if __name__ == "__main__":
    main()
