"""
The report's results table, from every results.jsonl under results/ (after `infra/ec2.sh pull`).
Needs only numpy, so it runs on a laptop.

    python3 code/results_table.py                       # every full-dev result, in the order recorded
    python3 code/results_table.py 'A2-*' 'B1-*'         # only these names (shell-style patterns)
    python3 code/results_table.py --sort mean --base generalist --resamples 10000

Columns: per-domain cross-entropy, mean, perplexity, delta = model - base (negative is better), its 95%
paired bootstrap interval, the share of the base -> oracle gap closed, and training A10G-hours.

Bootstrap: the dev windows are resampled with replacement within each domain (the score weights the four
domains equally), the same resample is applied to the model and the base (paired), and the delta of the
four-domain mean is recomputed each time; the interval is the 2.5th to 97.5th percentile.
"""

import argparse
import fnmatch
import glob
import json
import math
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DOMAINS = ["math", "code", "medicine", "history"]


def load_records(results_root):
    """{name: record}, the latest record winning; each record gets its windows file as an absolute path."""
    records = {}
    for path in sorted(glob.glob(os.path.join(results_root, "**", "results.jsonl"), recursive=True)):
        with open(path) as f:
            for line in f:
                if not line.strip():
                    continue
                rec = json.loads(line)
                rec["_windows"] = os.path.join(os.path.dirname(path), rec["windows_file"])
                old = records.get(rec["name"])
                if old and old["_windows"] != rec["_windows"]:
                    print(f"warning: {rec['name']} recorded in two places; keeping the later one", file=sys.stderr)
                if not old or rec["time"] >= old["time"]:
                    records[rec["name"]] = rec
    return records


def load_windows(rec):
    with np.load(rec["_windows"]) as z:
        return {d: z[d] for d in DOMAINS}, {d: z[f"{d}__index"] for d in DOMAINS}


def paired_bootstrap(model_w, base_w, resamples, seed):
    """Delta of the four-domain mean and its 95% interval, resampling windows within each domain."""
    rng = np.random.default_rng(seed)
    boot = np.zeros(resamples)
    for d in DOMAINS:
        diff = model_w[d] - base_w[d]
        idx = rng.integers(0, len(diff), size=(resamples, len(diff)))
        boot += diff[idx].mean(axis=1)
    boot /= len(DOMAINS)
    delta = float(np.mean([(model_w[d] - base_w[d]).mean() for d in DOMAINS]))
    return delta, float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("names", nargs="*", help="result names or patterns (default: all)")
    parser.add_argument("--results", default=os.path.join(ROOT, "results"), help="where to look for results.jsonl")
    parser.add_argument("--base", default="generalist", help="what delta and the CI compare against")
    parser.add_argument("--oracle", default="oracle", help="the reference for 'gap closed'")
    parser.add_argument("--resamples", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--sort", choices=["time", "mean", "name"], default="time")
    parser.add_argument("--include-subset", action="store_true", help="also list quick --max-windows results")
    args = parser.parse_args()

    records = load_records(args.results)
    if not records:
        raise SystemExit(f"no results.jsonl under {args.results}")
    base = records.get(args.base)
    base_w = base_idx = None
    if base is None:
        print(f"warning: no result named {args.base}: no deltas or intervals", file=sys.stderr)
    else:
        base_w, base_idx = load_windows(base)
    oracle = records.get(args.oracle)

    rows = [r for r in records.values()
            if (not args.names or any(fnmatch.fnmatch(r["name"], p) for p in args.names))
            and (args.include_subset or not r.get("subset"))]
    key = {"time": lambda r: r["time"], "mean": lambda r: r["mean"], "name": lambda r: r["name"]}[args.sort]
    rows.sort(key=key)

    head = ["Model", "Math", "Code", "Medicine", "History", "Mean CE", "PPL", f"Δ vs {args.base}", "95% CI",
            "Gap closed", "A10G-h"]
    print("| " + " | ".join(head) + " |")
    print("|" + "|".join(["---"] + ["---:"] * (len(head) - 1)) + "|")
    for r in rows:
        delta = ci = gap = ""
        if base is not None and r["name"] != args.base:
            w, idx = load_windows(r)
            if all(np.array_equal(idx[d], base_idx[d]) for d in DOMAINS):
                dlt, lo, hi = paired_bootstrap(w, base_w, args.resamples, args.seed)
                delta, ci = f"{dlt:+.4f}", f"[{lo:+.4f}, {hi:+.4f}]"
            else:
                delta, ci = f"{r['mean'] - base['mean']:+.4f}", "n/a (other windows)"
        if base is not None and oracle is not None and base["mean"] != oracle["mean"]:
            gap = f"{(base['mean'] - r['mean']) / (base['mean'] - oracle['mean']):.0%}"
        hours = "" if r.get("train_hours") is None else f"{r['train_hours']:.2f}"
        name = r["name"] + (" (subset)" if r.get("subset") else "")
        cells = [name] + [f"{r['losses'][d]:.4f}" for d in DOMAINS] + [
            f"{r['mean']:.4f}", f"{math.exp(r['mean']):.2f}", delta, ci, gap, hours]
        print("| " + " | ".join(cells) + " |")


if __name__ == "__main__":
    main()
