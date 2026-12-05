"""Top-1 expert MLPs. This file is copied to an output directory as model_def.py."""

from pathlib import Path

import torch
from torch import nn

import gpt  # The training scripts and official evaluator add code/ to sys.path.

DOMAINS = ("math", "code", "medicine", "history")


class RoutedMLP(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.experts = nn.ModuleList(gpt.MLP(config) for _ in DOMAINS)
        self.router = nn.Linear(config.n_embd, len(DOMAINS))
        nn.init.normal_(self.router.weight, std=0.01)
        nn.init.zeros_(self.router.bias)

    def forward_with_scores(self, x):
        flat = x.reshape(-1, x.shape[-1])
        scores = self.router(flat)
        choices = scores.argmax(dim=-1)
        output = torch.empty_like(flat)
        # Each token is evaluated by exactly one MLP. No capacity limit or token dropping.
        for expert_id, expert in enumerate(self.experts):
            indices = (choices == expert_id).nonzero(as_tuple=True)[0]
            if indices.numel():
                values = expert(flat.index_select(0, indices))
                # LayerNorm inputs can be fp32 while autocast linear outputs are bf16.
                output.index_copy_(0, indices, values.to(output.dtype))
        return output.view_as(x), scores.view(*x.shape[:-1], len(DOMAINS))

    def forward(self, x):
        return self.forward_with_scores(x)[0]


class MoEGPT(gpt.GPT):
    def __init__(self, config, routed_layers):
        layers = list(routed_layers)
        if not layers or len(set(layers)) != len(layers) or any(
                not isinstance(i, int) or i < 0 or i >= config.n_layer for i in layers):
            raise ValueError("routed_layers must contain distinct valid block indices")
        super().__init__(config)
        self.routed_layers = sorted(layers)
        for i in self.routed_layers:
            self.transformer.h[i].mlp = RoutedMLP(config)

    def forward_with_routes(self, idx, vocabulary=True):
        """Return vocabulary logits (or None) and router scores [layers, B, T, 4].

        No domain labels enter the forward pass. They are used only in the training loss.
        """
        t = self.transformer
        x = t.wte(idx) + t.wpe(torch.arange(idx.shape[1], device=idx.device))
        routes = []
        for block in t.h:
            if isinstance(block.mlp, RoutedMLP):
                x = x + block.attn(block.ln_1(x))
                update, scores = block.mlp.forward_with_scores(block.ln_2(x))
                x = x + update
                routes.append(scores)
            else:
                x = block(x)
        logits = self.lm_head(t.ln_f(x) / self.config.width_mult) if vocabulary else None
        return logits, torch.stack(routes)

    def forward(self, idx):
        # Keep the official interface: return only [B, T, vocab] logits.
        return self.forward_with_routes(idx)[0]


def load_model(directory, device):
    saved = torch.load(Path(directory) / "model.pt", map_location="cpu", weights_only=True)
    if saved["format_version"] != 1 or tuple(saved["domains"]) != DOMAINS:
        raise ValueError("Unsupported MoE checkpoint format or expert order")
    model = MoEGPT(gpt.Config(**saved["config"]), saved["routed_layers"])
    model.load_state_dict(saved["state_dict"], strict=True)
    return model.to(device).eval()
