"""
Student architectures beyond the provided 124M GPT, for distillation (experiments B5 and C1).

deep_from_gpt(model, extra)
    The provided GPT with `extra` more layers, spread evenly through the stack. Each new layer is a copy of
    the layer before it with its two output projections zeroed, so the student starts as exactly the model it
    was built from. Still a gpt.GPT: it saves and loads in the released format (deep_header gives the header).
    15 layers: 145M active parameters (limit 150M).

MoEGPT
    Shared embeddings, attention and layer norms (from the generalist), and in every layer the four experts'
    own MLPs (each with its own pre-MLP layer norm), chosen per token by a router. The router is a linear map
    of the token's own normalized hidden state, so it sees only the prefix: the model stays causal. Top-1
    routing sends each token through one MLP only (sparse dispatch, so the active-parameter count is that of
    the dense model, about 124M); the router gets gradients through a straight-through gate (forward value
    exactly 1). 295M parameters in all (limit 300M).
    Options: router_input="prefix" feeds the router the running mean of the normalized hidden states over
    positions <= t (still causal) instead of position t's alone, so it sees the document so far;
    dense_layers=k gives the first k layers one dense MLP (the trunk's) and no router.

    model = students.moe_from_checkpoints(ckpt_dir, device)   # generalist trunk + expert MLPs
    logits = model(idx)                                       # model.router_logits: one [B, T, 4] per layer
    logits = model(idx, route=domain_ids)                     # forced routing ([B] or [B, T]) for warmup

save_moe(model, directory) / load_moe(directory, device) keep the config and weights in model.pt. A solution
directory needs students.py next to its model_def.py (moe_model_def.py), which train.py copies there.
"""

import copy
import os
from dataclasses import asdict

import torch
import torch.nn as nn
import torch.nn.functional as F

import gpt

DOMAINS = ["math", "code", "medicine", "history"]


# ---------------------------------------------------------------------------------------------- deeper GPT

def extra_positions(n_layer, extra):
    """Indices (in the original stack) after which to insert the new layers: evenly spread, last one at the end."""
    return [round((i + 1) * n_layer / extra) - 1 for i in range(extra)]


@torch.no_grad()
def deep_from_gpt(model, extra):
    """A deeper copy of `model` (a gpt.GPT) that computes exactly the same function at the start."""
    cfg = copy.deepcopy(model.config)
    cfg.n_layer = model.config.n_layer + extra
    deep = gpt.GPT(cfg).to(next(model.parameters()).device)
    deep.transformer.wte.weight.copy_(model.transformer.wte.weight)
    deep.transformer.wpe.weight.copy_(model.transformer.wpe.weight)
    deep.transformer.ln_f.load_state_dict(model.transformer.ln_f.state_dict())
    after = set(extra_positions(model.config.n_layer, extra))
    j = 0
    for i, block in enumerate(model.transformer.h):
        deep.transformer.h[j].load_state_dict(block.state_dict()); j += 1
        if i in after:
            new = deep.transformer.h[j]; j += 1
            new.load_state_dict(block.state_dict())
            for lin in (new.attn.c_proj, new.mlp.c_proj):  # identity at start: the residual stream passes through
                lin.weight.zero_(); lin.bias.zero_()
    assert j == cfg.n_layer
    return deep


def deep_header(header, n_layer):
    h = header.copy()
    h[4] = n_layer
    return h


# ------------------------------------------------------------------------------------------ mixture of MLPs

class ExpertMLP(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.ln = nn.LayerNorm(config.n_embd)
        self.mlp = gpt.MLP(config)

    def forward(self, x):
        return self.mlp(self.ln(x))


class MoEBlock(nn.Module):
    def __init__(self, config, n_experts, dense=False, router_input="token"):
        super().__init__()
        self.dense, self.router_input = dense, router_input
        self.ln_1 = nn.LayerNorm(config.n_embd)
        self.attn = gpt.Attention(config)
        self.ln_2 = nn.LayerNorm(config.n_embd)          # feeds the router
        self.router = None if dense else nn.Linear(config.n_embd, n_experts)
        self.experts = nn.ModuleList(ExpertMLP(config) for _ in range(1 if dense else n_experts))

    def forward(self, x, route=None):
        x = x + self.attn(self.ln_1(x))
        if self.dense:
            return x + self.experts[0](x), None
        B, T, C = x.shape
        h = self.ln_2(x)
        if self.router_input == "prefix":                 # mean over positions <= t: causal
            h = (h.float().cumsum(1) / torch.arange(1, T + 1, device=x.device).view(1, T, 1)).to(h.dtype)
        logits = self.router(h)                           # [B, T, E]: from positions <= t only (causal)
        choice = logits.argmax(-1) if route is None else route.expand(B, T)
        prob = logits.float().softmax(-1).gather(-1, choice.unsqueeze(-1)).squeeze(-1)
        gate = (prob / prob.detach()).to(x.dtype)         # 1 in the forward pass; passes gradient to the router
        flat, choice_f = x.reshape(-1, C), choice.reshape(-1)
        out = torch.zeros_like(flat)
        for e, expert in enumerate(self.experts):         # sparse dispatch: each token through one MLP
            idx = (choice_f == e).nonzero(as_tuple=True)[0]
            if idx.numel():
                out.index_copy_(0, idx, expert(flat.index_select(0, idx)).to(out.dtype))
        return x + out.view(B, T, C) * gate.unsqueeze(-1), logits


class MoEGPT(nn.Module):
    def __init__(self, config, n_experts=len(DOMAINS), dense_layers=0, router_input="token"):
        super().__init__()
        self.config, self.n_experts = config, n_experts
        self.dense_layers, self.router_input = dense_layers, router_input
        self.transformer = nn.ModuleDict(dict(
            wte=nn.Embedding(config.vocab_size, config.n_embd),
            wpe=nn.Embedding(config.block_size, config.n_embd),
            h=nn.ModuleList(MoEBlock(config, n_experts, dense=i < dense_layers, router_input=router_input)
                            for i in range(config.n_layer)),
            ln_f=nn.LayerNorm(config.n_embd)))
        self.lm_head = nn.Linear(config.n_embd, config.vocab_size, bias=False)
        self.lm_head.weight = self.transformer.wte.weight  # tied, as in gpt.GPT
        self.router_logits = []

    def forward(self, idx, route=None):
        """route: None (the router decides), or expert ids [B] / [B, T] to force (router warmup)."""
        t = self.transformer
        if route is not None and route.dim() == 1:
            route = route[:, None]
        x = t.wte(idx) + t.wpe(torch.arange(idx.shape[1], device=idx.device))
        self.router_logits = []
        for block in t.h:
            x, logits = block(x, route)
            if logits is not None:
                self.router_logits.append(logits)
        return self.lm_head(t.ln_f(x) / self.config.width_mult)


@torch.no_grad()
def moe_from_checkpoints(models_dir, device, trunk="generalist", experts=None, dense_layers=0, router_input="token"):
    """MoEGPT with the trunk's embeddings, attention and norms, and expert d's MLP (and its ln_2) in slot d.
    Routers start at zero (uniform); train them, e.g. with forced routing and domain labels first."""
    experts = experts or [f"expert_{d}" for d in DOMAINS]
    base = gpt.load(os.path.join(models_dir, f"{trunk}.bin"))
    model = MoEGPT(base.config, len(experts), dense_layers, router_input)
    t, bt = model.transformer, base.transformer
    t.wte.load_state_dict(bt.wte.state_dict()); t.wpe.load_state_dict(bt.wpe.state_dict())
    t.ln_f.load_state_dict(bt.ln_f.state_dict())
    for blk, bblk in zip(t.h, bt.h):
        blk.ln_1.load_state_dict(bblk.ln_1.state_dict()); blk.attn.load_state_dict(bblk.attn.state_dict())
        blk.ln_2.load_state_dict(bblk.ln_2.state_dict())
        if blk.dense:  # the trunk's own MLP
            blk.experts[0].ln.load_state_dict(bblk.ln_2.state_dict())
            blk.experts[0].mlp.load_state_dict(bblk.mlp.state_dict())
        else:
            blk.router.weight.zero_(); blk.router.bias.zero_()
    for e, name in enumerate(experts):
        ex = gpt.load(os.path.join(models_dir, f"{name}.bin"))
        for blk, eblk in zip(t.h, ex.transformer.h):
            if blk.dense:
                continue
            blk.experts[e].ln.load_state_dict(eblk.ln_2.state_dict())
            blk.experts[e].mlp.load_state_dict(eblk.mlp.state_dict())
    return model.to(device).eval()


def save_moe(model, directory):
    torch.save({"config": asdict(model.config), "n_experts": model.n_experts, "dense_layers": model.dense_layers,
                "router_input": model.router_input, "state_dict": model.state_dict()},
               os.path.join(directory, "model.pt"))


def load_moe(directory, device):
    saved = torch.load(os.path.join(directory, "model.pt"), map_location="cpu", weights_only=True)
    model = MoEGPT(gpt.Config(**saved["config"]), saved["n_experts"], saved.get("dense_layers", 0),
                   saved.get("router_input", "token"))
    model.load_state_dict(saved["state_dict"])
    return model.to(device).eval()


def compile_moe(model):
    """Compile the fixed-shape parts (attention) and each expert MLP (dynamic token counts) in place, leaving the
    data-dependent routing eager. In place (nn.Module.compile), so state_dict names do not change."""
    for blk in model.transformer.h:
        blk.attn.compile()
        for ex in blk.experts:
            ex.compile(dynamic=not blk.dense)
