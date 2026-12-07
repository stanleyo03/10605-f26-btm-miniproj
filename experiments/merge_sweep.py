"""
Experiments A1-A3: score weight-space merges of the experts on dev (no training), and write the best one
to $RESULTS_DIR/best_merge.json for A4 and B3 to start from (train.py --init merge:<that file>).

    python3 experiments/merge_sweep.py            # the full sweep, about 20 minutes on an A10G
    python3 experiments/merge_sweep.py --quick    # smoke test: 3 merges on 4 windows per domain

Result names: A1-avg-4experts+generalist; A2-seed-lam<L>, A2-gen-lam<L> (task arithmetic on the seed or the
generalist), A2-interp-w<W> ((1-W) generalist + W * expert average); A3-seed-*, A3-all5-* (TIES over the
experts, or the experts and the generalist, on the seed), A3-gen-* (TIES on the generalist). (The plain 4-expert average is A1-average-4-experts, from round 0.) Dev is used here only to
choose among merges, as the rules allow.
"""

import argparse
import fnmatch
import json
import os
import sys
import time
import traceback

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "code"))
import fast_eval  # noqa: E402
import merging  # noqa: E402


def sweep():
    """(name, spec) of every merge. The smoke test showed that adding task vectors on top of the generalist
    leaves the region where the models work (generalist + 0.1 * sum = 5.4), so the generalist-base grids are
    small ablations, and the convex interpolations (1-w) generalist + w * expert average are the main family."""
    experts_avg = {e: 0.25 for e in merging.EXPERTS}
    specs = [("A1-avg-4experts+generalist", {"method": "average", "members": merging.EXPERTS + ["generalist"]})]
    for lam in [0.10, 0.25, 0.40]:  # seed base; lam 0.25 is exactly the 4-expert average (a correctness check)
        specs.append((f"A2-seed-lam{lam:.2f}", {"method": "task_arithmetic", "base": "seed", "lam": lam}))
    for lam in [0.02, 0.05, 0.10]:
        specs.append((f"A2-gen-lam{lam:.2f}", {"method": "task_arithmetic", "base": "generalist", "lam": lam}))
    for w in [0.1, 0.2, 0.3, 0.4, 0.5, 0.6]:
        coeffs = {"generalist": 1 - w, **{e: w * c for e, c in experts_avg.items()}}
        specs.append((f"A2-interp-w{w:.1f}", {"method": "linear", "coeffs": coeffs}))
    for density in [0.1, 0.2, 0.5]:
        for lam in [0.5, 1.0]:
            specs.append((f"A3-seed-d{density:.1f}-lam{lam:.1f}",
                          {"method": "ties", "base": "seed", "lam": lam, "density": density}))
            specs.append((f"A3-all5-d{density:.1f}-lam{lam:.1f}",
                          {"method": "ties", "base": "seed", "lam": lam, "density": density,
                           "members": merging.EXPERTS + ["generalist"]}))
    for lam in [0.1, 0.25]:
        specs.append((f"A3-gen-d0.2-lam{lam:.2f}", {"method": "ties", "base": "generalist", "lam": lam, "density": 0.2}))
    return specs


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--quick", action="store_true", help="smoke test: 3 merges, 4 windows per domain")
    parser.add_argument("--only", help="only merges whose name matches this pattern")
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("PyTorch sees no GPU")
    device = "cuda"

    specs = sweep()
    if args.only:
        specs = [s for s in specs if fnmatch.fnmatch(s[0], args.only)]
    max_windows = None
    if args.quick:
        specs = [(f"smoke-{n}", s) for n, s in (specs[2], specs[8], specs[-3])]
        max_windows = 4

    header, ckpts = merging.load_checkpoints(device)
    path = os.path.join(fast_eval.results_dir(), "best_merge.json")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    best, failed = None, []
    for name, spec in specs:
        try:  # one broken spec must not cost the rest of the sweep, or the runs that start from its best merge
            t = time.time()
            params = merging.merge(ckpts, spec)
            model = fast_eval.model_from_params(header, params, device)
            merge_seconds = time.time() - t
            result = fast_eval.evaluate(model, max_windows=max_windows)
            del model, params
        except Exception:
            traceback.print_exc()
            failed.append(name)
            torch.cuda.empty_cache()
            continue
        fast_eval.record(name, result, config=spec, train_hours=0.0, merge_seconds=merge_seconds)
        print(fast_eval.summary_line(name, result) + f"  merge {merge_seconds:.0f}s", flush=True)
        if best is None or result["mean"] < best["mean"]:
            best = {"name": name, "spec": spec, "mean": result["mean"]}
            with open(path, "w") as f:
                json.dump(best, f, indent=1)
        torch.cuda.empty_cache()
    print(f"best merge: {best['name']} (mean {best['mean']:.4f}) -> {path}")
    if failed:
        raise SystemExit(f"{len(failed)} merges failed: {failed}")


if __name__ == "__main__":
    main()
