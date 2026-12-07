"""
Weight-space merges of the provided checkpoints (method A). All six share the seed as their starting point,
so each expert's task vector is tau_d = theta_d - theta_seed.

    header, ckpts = merging.load_checkpoints("cuda")
    params = merging.merge(ckpts, {"method": "task_arithmetic", "base": "generalist", "lam": 0.1})
    model = fast_eval.model_from_params(header, params, "cuda")

Specs (plain dicts, so they can be stored with results and written into a final recipe):
    {"method": "average", "members": ["expert_math", ..., "generalist"]}     uniform average of the members
    {"method": "task_arithmetic", "base": B, "lam": L}       theta_B + L * sum_d tau_d
    {"method": "linear", "coeffs": {name: c, ...}}            theta_seed + sum_m c_m * tau_m over any of the five
                                                             (e.g. (1-w) generalist + w * mean of the experts)
    {"method": "ties", "base": B, "lam": L, "density": K}    theta_B + L * TIES(tau_1..tau_4): keep the top-K
                                                             fraction of each tau_d by magnitude (per tensor),
                                                             elect a sign per weight from the sum, and average
                                                             only the kept values that agree with it
B is "seed" or "generalist" (the generalist is the seed plus its own general-mix task vector). TIES takes
an optional "members" list (default: the four experts), e.g. the experts plus "generalist".
"""

import os
import sys

import torch

CODE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(CODE)
sys.path.insert(0, CODE)
import gpt  # noqa: E402

DOMAINS = ["math", "code", "medicine", "history"]
EXPERTS = [f"expert_{d}" for d in DOMAINS]
NAMES = ["seed", "generalist"] + EXPERTS


def load_checkpoints(device="cuda", names=NAMES):
    """(header, {model name: {tensor name: float32 tensor on device}})"""
    header, ckpts = None, {}
    for n in names:
        h, params = gpt.read_checkpoint(os.path.join(ROOT, "models", f"{n}.bin"))
        header = h if header is None else header
        ckpts[n] = {k: v.to(device) for k, v in params.items()}
    return header, ckpts


def ties_delta(tv, density):
    """TIES merge of stacked task vectors tv [n_experts, ...] for one tensor."""
    flat = tv.reshape(tv.shape[0], -1)
    n = flat.shape[1]
    keep = max(1, int(round(density * n)))
    if keep < n:  # trim: per expert, keep the `keep` largest magnitudes
        thresh = flat.abs().float().kthvalue(n - keep + 1, dim=1, keepdim=True).values
        flat = torch.where(flat.abs() >= thresh, flat, torch.zeros_like(flat))
    elected = torch.sign(flat.sum(0))                          # elect: the sign with the larger total mass
    agree = (torch.sign(flat) == elected) & (flat != 0)
    merged = (flat * agree).sum(0) / agree.sum(0).clamp(min=1)  # disjoint mean
    return merged.view(tv.shape[1:])


@torch.no_grad()
def merge(ckpts, spec):
    """{tensor name: tensor} for the merge described by spec (see the module docstring)."""
    method = spec["method"]
    if method == "average":
        members = spec["members"]
        return {k: sum(ckpts[m][k] for m in members) / len(members) for k in ckpts[members[0]]}
    seed = ckpts["seed"]
    if method == "linear":
        coeffs = spec["coeffs"]
        return {k: seed[k] + sum(c * (ckpts[m][k] - seed[k]) for m, c in coeffs.items()) for k in seed}
    base, lam = ckpts[spec.get("base", "seed")], float(spec["lam"])
    experts = [ckpts[m] for m in spec.get("members", EXPERTS)]
    out = {}
    for k in seed:
        tv = torch.stack([e[k] - seed[k] for e in experts])
        if method == "task_arithmetic":
            delta = tv.sum(0)
        elif method == "ties":
            delta = ties_delta(tv, float(spec["density"]))
        else:
            raise ValueError(f"unknown merge method {method!r}")
        out[k] = base[k] + lam * delta
    return out
