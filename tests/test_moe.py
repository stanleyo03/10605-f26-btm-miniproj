"""Small CPU tests for expert dispatch, source copying, training, and saving."""

import importlib.util
import io
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np
import torch
from torch.utils.flop_counter import FlopCounterMode

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "solutions"))
from build_moe import build_model, save_model
from moe_model_def import DOMAINS, MoEGPT, RoutedMLP, load_model
from train_moe import router_loss, sample_batch, set_stage, train_stage
import gpt


class RoutingTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(3)
        self.config = gpt.Config(block_size=16, vocab_size=19, n_layer=3, n_head=2,
                                 n_embd=8, width_mult=2, attn_mult=1.25)

    def test_sparse_dispatch_order_and_gradient(self):
        routed = RoutedMLP(self.config)
        with torch.no_grad():
            routed.router.weight.zero_()
            routed.router.weight[:, :4] = torch.eye(4)
            routed.router.bias.zero_()
        x = torch.zeros(1, 5, 8)
        ids = [2, 0, 1, 2, 0]
        for position, expert in enumerate(ids):
            x[0, position, expert] = 1
        with torch.no_grad():
            expected = torch.stack([routed.experts[expert](x[0, i]) for i, expert in enumerate(ids)])[None]
        processed = [0] * 4
        def hook(expert):
            def record(module, inputs):
                processed[expert] += inputs[0].shape[0]
            return record
        handles = [module.register_forward_pre_hook(hook(i)) for i, module in enumerate(routed.experts)]
        output = routed(x)
        for handle in handles:
            handle.remove()
        torch.testing.assert_close(output, expected)
        self.assertEqual(processed, [2, 1, 2, 0])
        output.sum().backward()
        self.assertIsNone(routed.router.weight.grad)
        self.assertIsNotNone(routed.experts[0].c_fc.weight.grad)
        self.assertIsNone(routed.experts[3].c_fc.weight.grad)

    def test_stage_gradients_and_freezing(self):
        model = MoEGPT(self.config, [1, 2])
        x = torch.randint(0, 19, (2, 6))
        labels = torch.tensor([0, 2])
        set_stage(model, "routers")
        before = {n: p.clone() for n, p in model.named_parameters()}
        optimizer = torch.optim.SGD([p for p in model.parameters() if p.requires_grad], lr=0.1)
        logits, scores = model.forward_with_routes(x, vocabulary=False)
        self.assertIsNone(logits)
        router_loss(scores, labels).backward()
        optimizer.step()
        changed = [name for name, p in model.named_parameters() if not torch.equal(p, before[name])]
        self.assertTrue(changed)
        self.assertTrue(all(".mlp.router." in name for name in changed))
        set_stage(model, "joint")
        logits, scores = model.forward_with_routes(x)
        logits.square().mean().backward()
        self.assertIsNone(model.transformer.h[1].mlp.router.weight.grad)
        model.zero_grad(set_to_none=True)
        logits, scores = model.forward_with_routes(x)
        (logits.square().mean() + 0.1 * router_loss(scores, labels)).backward()
        self.assertIsNotNone(model.transformer.h[1].mlp.router.weight.grad)
        self.assertIsNotNone(model.transformer.wte.weight.grad)

    def test_causality_batch_independence_and_bf16(self):
        model = MoEGPT(self.config, [1, 2]).eval()
        x = torch.randint(0, 19, (2, 8))
        changed = x.clone()
        changed[:, 4:] = (changed[:, 4:] + 1) % 19
        with torch.no_grad():
            logits, routes = model.forward_with_routes(x)
            other, other_routes = model.forward_with_routes(changed)
            torch.testing.assert_close(logits[:, :4], other[:, :4])
            torch.testing.assert_close(routes[:, :, :4], other_routes[:, :, :4])
            torch.testing.assert_close(model(x[:1]), logits[:1])
        with torch.autocast("cpu", dtype=torch.bfloat16):
            logits, routes = model.forward_with_routes(x)
        loss = logits.float().square().mean() + router_loss(routes, torch.tensor([1, 3]))
        loss.backward()
        self.assertTrue(torch.isfinite(loss))

    def test_active_matrix_work_and_parameter_count(self):
        dense = gpt.GPT(self.config)
        moe = MoEGPT(self.config, [1, 2])
        c = self.config.n_embd
        added = 2 * (3 * (8 * c * c + 5 * c) + 4 * c + 4)
        self.assertEqual(sum(p.numel() for p in moe.parameters()),
                         sum(p.numel() for p in dense.parameters()) + added)
        x = torch.randint(0, 19, (2, 8))
        def matrix_flops(model):
            with torch.no_grad(), FlopCounterMode(display=False) as counter:
                model(x)
            return sum(n for op, n in counter.get_flop_counts()["Global"].items()
                       if str(op) in ("aten.mm", "aten.addmm"))
        self.assertEqual(matrix_flops(moe) - matrix_flops(dense), 2 * x.numel() * 2 * c * 4)

    def test_batch_labels_and_shift(self):
        pools = [np.arange(9, dtype=np.uint16) + 100 * d for d in range(4)]
        x, y, labels = sample_batch(pools, np.random.default_rng(5), 10, 8, "cpu")
        self.assertTrue(torch.equal(y, x + 1))
        self.assertTrue(torch.equal(labels, x[:, 0] // 100))

    def test_two_stage_training_loop(self):
        model = MoEGPT(self.config, [1, 2])
        pools = [(np.arange(80) % self.config.vocab_size).astype(np.uint16) for _ in DOMAINS]
        args = SimpleNamespace(weight_decay=0.01, seed=0, batch_size=2, micro_batch=1,
                               warmup=1, router_weight=0.1, log_every=1)
        metrics = io.StringIO()
        messages = []
        before = model.transformer.wte.weight.detach().clone()
        train_stage(model, pools, args, "routers", 2, 0.001, messages.append, metrics)
        torch.testing.assert_close(before, model.transformer.wte.weight, rtol=0, atol=0)
        train_stage(model, pools, args, "joint", 2, 0.001, messages.append, metrics)
        self.assertFalse(torch.equal(before, model.transformer.wte.weight))
        records = [json.loads(line) for line in metrics.getvalue().splitlines()]
        self.assertEqual(len(records), 4)
        self.assertIsNone(records[0]["lm_loss"])
        self.assertGreater(records[-1]["lm_loss"], 0)
        for record in records:
            self.assertEqual(np.array(record["route_counts"]).sum(), 2 * 2 * self.config.block_size)


class SourceAndSaveTests(unittest.TestCase):
    def test_sources_and_standalone_loader(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            header = np.zeros(256, dtype=np.int32)
            header[:8] = [gpt.MODEL_MAGIC, 3, 16, 19, 3, 2, 8, 24]
            header[8], header[10] = gpt.MUP_MAGIC, 1
            header[11:13] = np.array([2.0, 1.25], dtype=np.float32).view(np.int32)
            originals = {}
            for index, domain in enumerate(("generalist", *DOMAINS)):
                torch.manual_seed(index)
                tensors = {n: torch.randn(s) * 0.1 for n, s in gpt.tensor_shapes(header)}
                path = root / ("generalist.bin" if index == 0 else f"expert_{domain}.bin")
                gpt.write_checkpoint(path, header, tensors)
                originals[domain] = gpt.load(path)
            model = build_model(root, [1, 2])
            for name, value in model.named_parameters():
                if ".mlp.router." in name:
                    continue
                if ".mlp.experts." in name:
                    prefix, tail = name.split(".mlp.experts.")
                    expert_id, suffix = tail.split(".", 1)
                    expected = dict(originals[DOMAINS[int(expert_id)]].named_parameters())[prefix + ".mlp." + suffix]
                else:
                    expected = dict(originals["generalist"].named_parameters())[name]
                torch.testing.assert_close(value, expected, rtol=0, atol=0)
            out = root / "saved"
            save_model(model, out)
            spec = importlib.util.spec_from_file_location("saved_moe_definition", out / "model_def.py")
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            loaded = module.load_model(out, "cpu")
            self.assertEqual(loaded.config, model.config)
            self.assertIs(loaded.lm_head.weight, loaded.transformer.wte.weight)
            x = torch.randint(0, 19, (1, 8))
            with torch.no_grad():
                torch.testing.assert_close(model(x), loaded(x), rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()
