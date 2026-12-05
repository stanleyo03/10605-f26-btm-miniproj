"""Report routing by dev domain without training. This is not the official loss evaluator."""

import argparse
from pathlib import Path

import torch

from build_moe import ROOT, write_json
from moe_model_def import DOMAINS, load_model
import data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--windows", type=int, default=8, help="first N windows per domain; 0 means all")
    parser.add_argument("--batch", type=int, default=2)
    args = parser.parse_args()
    if args.windows < 0 or args.batch < 1:
        parser.error("windows must be nonnegative and batch must be positive")
    if not torch.cuda.is_available():
        parser.error("CUDA is required")
    model = load_model(args.directory, "cuda")
    length = model.config.block_size
    report = dict(domains=list(DOMAINS), routed_layers=model.routed_layers,
                  requested_windows=args.windows, results={})
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        for domain_id, domain in enumerate(DOMAINS):
            tokens = data.read_tokens(ROOT / "dev" / f"{domain}.bin")
            n = (len(tokens) - 1) // length
            n = min(n, args.windows) if args.windows else n
            if n == 0:
                raise ValueError(f"No complete evaluation window for {domain}")
            windows = torch.from_numpy(tokens[:n * length].astype("int64")).view(n, length)
            counts = torch.zeros(len(model.routed_layers), 4, dtype=torch.long, device="cuda")
            for start in range(0, n, args.batch):
                _, scores = model.forward_with_routes(windows[start:start + args.batch].to("cuda"), vocabulary=False)
                choices = scores.argmax(-1)
                for layer in range(len(model.routed_layers)):
                    counts[layer] += torch.bincount(choices[layer].reshape(-1), minlength=4)
            fractions = counts.float() / (n * length)
            report["results"][domain] = dict(windows=n, tokens=n * length, counts=counts.cpu().tolist(),
                                              fractions=fractions.cpu().tolist(),
                                              domain_accuracy=fractions[:, domain_id].cpu().tolist())
    write_json(args.directory / "routing_dev.json", report)
    print(f"wrote {args.directory / 'routing_dev.json'}")


if __name__ == "__main__":
    main()
