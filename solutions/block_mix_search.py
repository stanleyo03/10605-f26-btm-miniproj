"""Build and score five candidates for each of A, B, and C.

Run `python solutions/block_mix_search.py --help` for separate stages.
The official evaluator runs in a separate process for each model.
"""

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import subprocess
import sys
import time

from block_mix import ROOT, DOMAINS, build_candidate, make_plan, write_json


def fingerprint(directory):
    digest = hashlib.sha256()
    for name in ("model.bin", "model_def.py"):
        with (directory / name).open("rb") as stream:
            for chunk in iter(lambda: stream.read(1 << 20), b""):
                digest.update(chunk)
    return digest.hexdigest()


def evaluate(directory, batch, resume=False):
    signature = fingerprint(directory)
    record = directory / "evaluation.json"
    if resume and record.exists():
        previous = json.loads(record.read_text())
        if previous["fingerprint"] == signature:
            print(f"reuse score: {directory.name}", flush=True)
            return previous
    start = time.perf_counter()
    subprocess.run([sys.executable, str(ROOT / "code" / "create_submission.py"),
                    str(directory.resolve()), "--batch", str(batch)], check=True, cwd=ROOT)
    lines = (directory / "submission.log").read_text().splitlines()
    result = json.loads(next(line[7:] for line in reversed(lines) if line.startswith("RESULT ")))
    result.update(fingerprint=signature, evaluation_seconds=time.perf_counter() - start)
    write_json(record, result)
    return result


def eligible(result):
    return (result.get("data") == "dev" and result.get("valid") is True
            and result.get("causal") is True and result.get("parameters", math.inf) <= 300_000_000
            and result.get("active_parameters", math.inf) <= 150_000_000
            and math.isfinite(result.get("mean", math.nan))
            and all(math.isfinite(result.get("losses", {}).get(d, math.nan)) for d in DOMAINS))


def summarize(out, recipes):
    rows, winners = [], {}
    for recipe in recipes:
        directory = out / recipe["name"]
        record = directory / "evaluation.json"
        if not record.exists():
            print(f"not scored: {recipe['name']}")
            continue
        result = json.loads(record.read_text())
        if result["fingerprint"] != fingerprint(directory):
            raise ValueError(f"Model changed since evaluation: {directory}")
        valid = eligible(result)
        rows.append(dict(candidate=recipe["name"], test=recipe["test"], trial=recipe["trial"],
                         valid=valid, mean=result["mean"],
                         perplexity=math.exp(result["mean"]) if result["mean"] < 700 else math.inf,
                         **result["losses"], parameters=result["parameters"],
                         active_parameters=result["active_parameters"],
                         evaluation_seconds=result["evaluation_seconds"],
                         sources=" ".join(recipe["sources"])))
        test = recipe["test"]
        if valid and (test not in winners or result["mean"] < winners[test]["mean"]):
            winners[test] = {"mean": result["mean"], "recipe": recipe}
    rows.sort(key=lambda row: (row["test"], row["mean"]))
    if rows:
        with (out / "summary.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        for row in rows:
            print(f"{row['candidate']} mean={row['mean']:.6f} valid={row['valid']}")
    # Only export winners after all candidates have scores.
    if len(rows) != len(recipes) or len(winners) != 3:
        raise ValueError("Search incomplete or a test has no eligible result. No winners exported.")
    (out / "winners").mkdir(exist_ok=True)
    for test, winner in winners.items():
        write_json(out / "winners" / f"{test}.json", winner["recipe"])
        print(f"best {test}: {winner['recipe']['name']} ({winner['mean']:.6f})")
    write_json(out / "winners.json", winners)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("plan", "build", "evaluate", "summarize", "run"))
    parser.add_argument("--out", type=Path, default=ROOT / "runs" / "block_mix")
    parser.add_argument("--models", type=Path, default=ROOT / "models")
    parser.add_argument("--count", type=int, default=5, help="candidates per test")
    parser.add_argument("--seed", type=int, default=0, help="random source-selection seed")
    parser.add_argument("--batch", type=int, default=4, help="evaluation windows per batch")
    parser.add_argument("--resume", action="store_true", help="reuse scores for unchanged saved models")
    args = parser.parse_args()
    if args.batch < 1:
        parser.error("--batch must be positive")
    args.out.mkdir(parents=True, exist_ok=True)
    recipes = make_plan(args.count, args.seed)
    plan = args.out / "plan.json"
    if plan.exists() and json.loads(plan.read_text()) != recipes:
        parser.error("Existing plan differs. Use its --count/--seed or choose a new --out.")
    write_json(plan, recipes)
    if args.stage == "plan":
        print(f"wrote {plan}: {len(recipes)} candidates; no models loaded")
    for recipe in recipes:
        directory = args.out / recipe["name"]
        if args.stage in ("build", "run"):
            complete = directory / "build.json"
            if complete.exists():
                if json.loads(complete.read_text())["recipe"] != recipe:
                    raise ValueError(f"Recipe differs: {directory}")
                if not all((directory / name).is_file() for name in ("model.bin", "model_def.py", "recipe.json")):
                    raise ValueError(f"Incomplete output: {directory}")
                print(f"already built: {recipe['name']}", flush=True)
            else:
                print(f"building: {recipe['name']}", flush=True)
                build_candidate(recipe, directory, args.models)
        if args.stage in ("evaluate", "run"):
            evaluate(directory, args.batch, args.resume)
    if args.stage in ("summarize", "run", "evaluate"):
        summarize(args.out, recipes)


if __name__ == "__main__":
    main()
