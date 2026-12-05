"""Block selection and checkpoint assembly. Block depth never changes."""

import json
from pathlib import Path
import random
import shutil
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))
DOMAINS = ("math", "code", "medicine", "history")
N_LAYERS = 12


def write_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def validate_recipe(recipe):
    sources = recipe.get("sources", [])
    if len(sources) != N_LAYERS or any(s not in (*DOMAINS, "generalist") for s in sources):
        raise ValueError("A recipe must specify 12 valid block sources.")
    if recipe.get("schema_version") != 1:
        raise ValueError("Unsupported recipe version.")
    return sources


def make_plan(count=5, seed=0):
    """Paired random assignments across A/B/C, unique within each test."""
    if count < 1 or count > len(DOMAINS) ** 6:
        raise ValueError("count must be between 1 and 4096")
    rng = random.Random(seed)
    recipes = []
    seen_first, seen_last = set(), set()
    for trial in range(count):
        while True:
            choices = tuple(rng.choice(DOMAINS) for _ in range(N_LAYERS))
            if choices[:6] not in seen_first and choices[6:] not in seen_last:
                break
        seen_first.add(choices[:6])
        seen_last.add(choices[6:])
        for test in "ABC":
            sources = list(choices)
            if test == "B":
                sources[6:] = ["generalist"] * 6
            elif test == "C":
                sources[:6] = ["generalist"] * 6
            recipes.append(dict(schema_version=1, name=f"{test}_{trial:02d}",
                                test=test, trial=trial, search_seed=seed, sources=sources))
    return recipes


def assemble_weights(recipe, models):
    """Keep generalist non-block tensors; replace complete blocks at the same depth.

    Load one expert at a time to limit host RAM use. No GPU is required.
    """
    import gpt

    sources = validate_recipe(recipe)
    models = Path(models)
    header, merged = gpt.read_checkpoint(models / "generalist.bin")
    config = gpt.config_from_header(header)
    if config.n_layer != N_LAYERS:
        raise ValueError("This experiment expects 12 transformer blocks.")
    for domain in DOMAINS:
        if domain not in sources:
            continue
        expert_header, expert = gpt.read_checkpoint(models / f"expert_{domain}.bin")
        if gpt.config_from_header(expert_header) != config:
            raise ValueError(f"Architecture or muP settings differ for {domain}.")
        for i, source in enumerate(sources):
            if source != domain:
                continue
            prefix = f"transformer.h.{i}."
            for name in merged:
                if name.startswith(prefix):
                    if expert[name].shape != merged[name].shape:
                        raise ValueError(f"Tensor shape differs: {domain}, {name}")
                    merged[name] = expert[name]
        del expert
    return header, merged


def build_candidate(recipe, out, models=ROOT / "models"):
    """Build in a fresh directory. Never overwrite an earlier experiment."""
    import gpt

    validate_recipe(recipe)
    out = Path(out)
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"Output is not empty: {out}. Choose a new output directory.")
    out.mkdir(parents=True, exist_ok=True)
    start = time.perf_counter()
    header, weights = assemble_weights(recipe, models)
    gpt.write_checkpoint(out / "model.bin", header, weights)
    shutil.copyfile(ROOT / "solutions" / "gpt_model_def.py", out / "model_def.py")
    write_json(out / "recipe.json", recipe)
    elapsed = time.perf_counter() - start
    (out / "train.log").write_text(
        f"block assembly; no training\nrecipe: {json.dumps(recipe)}\nbuild_seconds: {elapsed:.3f}\n",
        encoding="utf-8")
    # Written last: the search can skip successfully built candidates on restart.
    write_json(out / "build.json", {"recipe": recipe, "build_seconds": elapsed})
    return header
