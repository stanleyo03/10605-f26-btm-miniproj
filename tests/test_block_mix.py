"""CPU checks with tiny synthetic checkpoints; no release downloads required."""

import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "solutions"))
import block_mix as mix
import block_mix_search as search
from block_mix_finetune import sample_batch
import gpt


class PlanTests(unittest.TestCase):
    def test_five_distinct_paired_candidates(self):
        plan = mix.make_plan()
        self.assertEqual(plan, mix.make_plan())
        self.assertNotEqual(plan, mix.make_plan(seed=1))
        self.assertEqual(len(plan), 15)
        for test in "ABC":
            selections = [tuple(r["sources"]) for r in plan if r["test"] == test]
            self.assertEqual(len(set(selections)), 5)
        for i in range(5):
            a, b, c = [r["sources"] for r in plan if r["trial"] == i]
            self.assertEqual(a[:6], b[:6])
            self.assertEqual(a[6:], c[6:])
            self.assertEqual(b[6:], ["generalist"] * 6)
            self.assertEqual(c[:6], ["generalist"] * 6)

    def test_shifted_targets(self):
        pools = [np.arange(50, dtype=np.uint16)]
        x, y = sample_batch(pools, np.random.default_rng(0), 3, 8, "cpu")
        self.assertEqual(tuple(x.shape), (3, 8))
        self.assertTrue(torch.equal(x + 1, y))
        # A pool of exactly length + 1 is a valid window.
        x, y = sample_batch([np.arange(9, dtype=np.uint16)], np.random.default_rng(0), 1, 8, "cpu")
        self.assertEqual(y[0, -1].item(), 8)


class CheckpointTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.models = self.root / "models"
        self.models.mkdir()
        header = np.zeros(256, dtype=np.int32)
        header[:8] = [gpt.MODEL_MAGIC, 3, 16, 19, 12, 2, 8, 24]
        header[8] = gpt.MUP_MAGIC
        header[10] = 1
        header[11:13] = np.array([2.0, 1.25], dtype=np.float32).view(np.int32)
        self.original = {}
        for index, domain in enumerate(("generalist", *mix.DOMAINS)):
            torch.manual_seed(index)
            params = {name: torch.randn(shape) * 0.05 for name, shape in gpt.tensor_shapes(header)}
            filename = "generalist.bin" if domain == "generalist" else f"expert_{domain}.bin"
            path = self.models / filename
            gpt.write_checkpoint(path, header, params)
            self.original[domain] = gpt.read_checkpoint(path)[1]

    def test_copy_roundtrip_tied_weights_and_causality(self):
        for recipe in mix.make_plan(count=1):
            out = self.root / recipe["name"]
            mix.build_candidate(recipe, out, self.models)
            header, merged = gpt.read_checkpoint(out / "model.bin")
            self.assertEqual(gpt.config_from_header(header).width_mult, 2.0)
            self.assertEqual(gpt.config_from_header(header).attn_mult, 1.25)
            for name, tensor in merged.items():
                domain = recipe["sources"][int(name.split(".")[2])] if name.startswith("transformer.h.") else "generalist"
                self.assertTrue(torch.equal(tensor, self.original[domain][name]), name)
            model = gpt.load(out / "model.bin")
            self.assertIs(model.lm_head.weight, model.transformer.wte.weight)
            x = torch.randint(0, 19, (1, 8))
            changed = x.clone()
            changed[:, 4:] = (changed[:, 4:] + 1) % 19
            with torch.no_grad():
                self.assertEqual(tuple(model(x).shape), (1, 8, 19))
                torch.testing.assert_close(model(x)[:, :4], model(changed)[:, :4])
            with self.assertRaises(FileExistsError):
                mix.build_candidate(recipe, out, self.models)

    def test_summary_selects_best_eligible_per_test(self):
        recipes = mix.make_plan(count=2)
        for recipe in recipes:
            out = self.root / recipe["name"]
            mix.build_candidate(recipe, out, self.models)
            result = dict(data="dev", valid=True, causal=True, parameters=1000,
                          active_parameters=1000, mean=3.0 - recipe["trial"],
                          losses={d: 3.0 - recipe["trial"] for d in mix.DOMAINS},
                          evaluation_seconds=1, fingerprint=search.fingerprint(out))
            # A's lowest loss is invalid under the active-parameter rule.
            if recipe["name"] == "A_01":
                result["active_parameters"] = 151_000_000
            mix.write_json(out / "evaluation.json", result)
        search.summarize(self.root, recipes)
        winners = json.loads((self.root / "winners.json").read_text())
        self.assertEqual(winners["A"]["recipe"]["name"], "A_00")
        self.assertEqual(winners["B"]["recipe"]["name"], "B_01")
        self.assertEqual(winners["C"]["recipe"]["name"], "C_01")


if __name__ == "__main__":
    unittest.main()
