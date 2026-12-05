"""Build the MoE from provided weights, without training. See moe.md."""

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import shutil
import sys
import time

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))
import gpt
from moe_model_def import DOMAINS, MoEGPT

DEFAULT_LAYERS = list(range(6, 12))


def write_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def fresh_directory(out):
    out = Path(out)
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"Output is not empty: {out}. Use a new directory.")
    out.mkdir(parents=True, exist_ok=True)


def build_model(models=ROOT / "models", layers=DEFAULT_LAYERS):
    """Copy shared generalist tensors and same-depth expert MLPs on CPU."""
    models = Path(models)
    header, weights = gpt.read_checkpoint(models / "generalist.bin")
    config = gpt.config_from_header(header)
    model = MoEGPT(config, layers)
    parameters = sum(p.numel() for p in model.parameters())
    if parameters > 300_000_000:
        raise ValueError(f"Model has {parameters} parameters; limit is 300M")
    with torch.no_grad():
        for name, parameter in model.named_parameters():
            if ".mlp.experts." not in name and ".mlp.router." not in name:
                parameter.copy_(weights[name][:parameter.shape[0]])
    del weights
    for expert_id, domain in enumerate(DOMAINS):
        expert_header, weights = gpt.read_checkpoint(models / f"expert_{domain}.bin")
        if gpt.config_from_header(expert_header) != config:
            raise ValueError(f"Architecture or muP settings differ for {domain}")
        for i in model.routed_layers:
            prefix = f"transformer.h.{i}.mlp."
            state = {name[len(prefix):]: value for name, value in weights.items()
                     if name.startswith(prefix)}
            model.transformer.h[i].mlp.experts[expert_id].load_state_dict(state, strict=True)
        del weights, state
    return model


def save_model(model, directory):
    """Save fp32 weights and a self-contained loader; preserve shared tensor storage."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    state, storage = {}, {}
    for name, value in model.state_dict().items():
        key = (value.data_ptr(), tuple(value.shape))
        if key not in storage:
            storage[key] = value.detach().cpu()
        state[name] = storage[key]
    saved = dict(format_version=1, config=asdict(model.config), domains=list(DOMAINS),
                 routed_layers=model.routed_layers, state_dict=state)
    temporary = directory / "model.pt.tmp"
    torch.save(saved, temporary)
    temporary.replace(directory / "model.pt")
    shutil.copyfile(ROOT / "solutions" / "moe_model_def.py", directory / "model_def.py")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--models", type=Path, default=ROOT / "models")
    parser.add_argument("--layers", type=int, nargs="+", default=DEFAULT_LAYERS)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    start = time.perf_counter()
    fresh_directory(args.out)
    torch.manual_seed(args.seed)
    model = build_model(args.models, args.layers)
    save_model(model, args.out)
    settings = dict(seed=args.seed, routed_layers=model.routed_layers, domains=list(DOMAINS),
                    parameters=sum(p.numel() for p in model.parameters()),
                    build_seconds=time.perf_counter() - start)
    write_json(args.out / "build.json", settings)
    (args.out / "train.log").write_text("No training; random routers.\n" + json.dumps(settings) + "\n")
    print(json.dumps(settings, indent=2))


if __name__ == "__main__":
    main()
