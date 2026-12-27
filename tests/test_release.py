"""Release regressions: FIX conversion, both directions, and retired artifact handling."""

from pathlib import Path
import json
import runpy
import tempfile
import unittest
from unittest.mock import patch

import torch
from safetensors import safe_open

from ouroboros.inference import (
    Ouroboros, attention_aliases, canonical_state, checkpoint_state_dict, load_model, resolve_artifact,
)
from ouroboros.models import Architecture, LARGE_FIX_VARIANT, MODELS, RELEASE_MODELS, RETIRED_LARGE_REVISION

ROOT = Path(__file__).resolve().parents[1]
EXPORT = runpy.run_path(str(ROOT / "scripts/export_weights.py"))


class LargeFixReleaseTests(unittest.TestCase):
    def test_fix_parameter_count_and_independent_ffns(self):
        counts = {"Ouroboros-92M": 92302336, "Ouroboros-365M": 365179392,
                  "Ouroboros-770M": 772412928, "Ouroboros-1.2B": 1242241024}
        for model_id, count in counts.items():
            with self.subTest(model=model_id), torch.device("meta"):
                model = Ouroboros(model_id)
                self.assertEqual(sum(p.numel() for p in model.parameters()), count)
                for encoder, decoder in attention_aliases(model):
                    self.assertIs(model.get_parameter(encoder), model.get_parameter(decoder))
                for stack in (model.p_t5_model, model.t_t5_model):
                    for encoder, decoder in zip(stack.encoder.block, stack.decoder.block):
                        self.assertIsNot(encoder.layer[1].DenseReluDense.wi.weight, decoder.layer[2].DenseReluDense.wi.weight)
                        self.assertIsNot(encoder.layer[1].DenseReluDense.wo.weight, decoder.layer[2].DenseReluDense.wo.weight)

    def test_reverse_projection_tracks_updates_and_backpropagates_to_one_parameter(self):
        with patch.dict(MODELS, {"Ouroboros-1.2B": Architecture(16, 32, 1, 2)}):
            model = Ouroboros("Ouroboros-1.2B")
            inputs = torch.randn(3, 16)
            before = model.fc_t2p(inputs).detach()
            with torch.no_grad():
                model.fc_p2t.weight.add_(torch.eye(16), alpha=0.125)
            after = model.fc_t2p(inputs)
            torch.testing.assert_close(after, before + 0.125 * inputs)
            after.sum().backward()
            expected_gradient = inputs.sum(dim=0).unsqueeze(1).expand(16, 16)
            torch.testing.assert_close(model.fc_p2t.weight.grad, expected_gradient)
            self.assertNotIn("fc_t2p.weight", dict(model.named_parameters()))
            self.assertIn("fc_t2p.weight", checkpoint_state_dict(model))

    def test_streaming_export_retains_precision_and_noncontiguous_values(self):
        values = {str(dtype): torch.arange(12).reshape(3, 4).to(dtype).T
                  for dtype in (torch.float32, torch.float16, torch.bfloat16)}
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "precision.safetensors"
            EXPORT["write_safetensors"](values, path, {"format": "test"})
            with safe_open(str(path), framework="pt") as saved:
                for name, expected in values.items():
                    actual = saved.get_tensor(name)
                    self.assertEqual(actual.dtype, expected.dtype)
                    self.assertTrue(torch.equal(actual, expected))

    def test_export_command_accepts_native_fix_state_and_keeps_public_schema(self):
        with patch.dict(MODELS, {"Ouroboros-1.2B": Architecture(16, 32, 1, 2)}):
            with tempfile.TemporaryDirectory() as folder:
                source = Path(folder) / "source.pt"
                output = Path(folder) / "model.safetensors"
                torch.save(Ouroboros("Ouroboros-1.2B").state_dict(), source)
                with patch("sys.argv", ["export_weights.py", "--model", "Ouroboros-1.2B",
                                        "--source", str(source), "--output", str(output)]):
                    EXPORT["main"]()
                with safe_open(str(output), framework="pt") as saved:
                    self.assertIn("fc_t2p.weight", saved.keys())
                    self.assertEqual(saved.metadata()["checkpoint_variant"], LARGE_FIX_VARIANT)
                for path in (source, output):
                    model = load_model("Ouroboros-1.2B", path)
                    for encoder, decoder in attention_aliases(model):
                        self.assertIs(model.get_parameter(encoder), model.get_parameter(decoder))
                    self.assertNotIn("fc_t2p.weight", model.state_dict())

    def test_fix_export_round_trip_and_each_direction(self):
        # Use a small architecture to exercise the real conversion and loader.
        with patch.dict(MODELS, {"Ouroboros-1.2B": Architecture(16, 32, 1, 2)}):
            original = checkpoint_state_dict(Ouroboros("Ouroboros-1.2B"))
            del original["fc_t2p.weight"]
            canonical = canonical_state({"module." + k: v for k, v in original.items()})
            self.assertTrue(torch.equal(canonical["fc_t2p.weight"], original["fc_p2t.weight"].T))
            with tempfile.TemporaryDirectory() as folder:
                path = Path(folder) / "model.safetensors"
                EXPORT["write_safetensors"](canonical, path, {
                    "format": "ouroboros-dual-v1", "model_id": "Ouroboros-1.2B",
                    "checkpoint_variant": LARGE_FIX_VARIANT,
                })
                with safe_open(str(path), framework="pt") as saved:
                    self.assertEqual(set(saved.keys()), canonical.keys())
                    for name, tensor in canonical.items():
                        self.assertTrue(torch.equal(saved.get_tensor(name), tensor), name)
                for task in (None, "prot2text", "text2prot"):
                    model = load_model("Ouroboros-1.2B", path, task=task)
                    self.assertTrue(torch.equal(model.fc_t2p.weight, model.fc_p2t.weight.T))
                    for encoder, decoder in attention_aliases(model):
                        self.assertIs(model.get_parameter(encoder), model.get_parameter(decoder))
                    scope = "p_t5_model" if task == "prot2text" else "t_t5_model"
                    source = getattr(model, scope)
                    target = model.t_t5_model if task == "prot2text" else model.p_t5_model
                    projection = model.fc_p2t if task == "prot2text" else model.fc_t2p
                    encoded = source.get_encoder()(input_ids=torch.tensor([[2, 1]]))
                    from transformers.modeling_outputs import BaseModelOutput
                    ids = target.generate(encoder_outputs=BaseModelOutput(
                        last_hidden_state=projection(encoded.last_hidden_state)), max_new_tokens=2)
                    self.assertGreater(ids.numel(), 1)

    def test_large_hub_path_uses_current_release(self):
        with patch("ouroboros.inference.hf_hub_download", return_value="downloaded") as download:
            resolve_artifact("CladeTeam/Ouroboros-1.2B")
            self.assertIsNone(download.call_args.kwargs["revision"])
            resolve_artifact("CladeTeam/Ouroboros-1.2B", revision="explicit")
            self.assertEqual(download.call_args.kwargs["revision"], "explicit")
        self.assertIn("Ouroboros-1.2B", RELEASE_MODELS)
        self.assertNotIn("Ouroboros-1.3B", MODELS)

    def test_retired_large_safetensors_are_rejected(self):
        with patch.dict(MODELS, {"Ouroboros-1.2B": Architecture(16, 32, 1, 2)}):
            state = checkpoint_state_dict(Ouroboros("Ouroboros-1.2B"))
            with tempfile.TemporaryDirectory() as folder:
                path = Path(folder) / "model.safetensors"
                EXPORT["write_safetensors"](state, path, {
                    "format": "ouroboros-dual-v1", "model_id": "Ouroboros-1.2B",
                })
                with self.assertRaisesRegex(ValueError, "retired"):
                    load_model("Ouroboros-1.2B", path)

    def test_fix_aliases_survive_dtype_conversion_and_corrupt_aliases_are_rejected(self):
        with patch.dict(MODELS, {"Ouroboros-1.2B": Architecture(16, 32, 1, 2)}):
            state = checkpoint_state_dict(Ouroboros("Ouroboros-1.2B"))
            metadata = {"format": "ouroboros-dual-v1", "model_id": "Ouroboros-1.2B",
                        "checkpoint_variant": LARGE_FIX_VARIANT}
            with tempfile.TemporaryDirectory() as folder:
                path = Path(folder) / "model.safetensors"
                EXPORT["write_safetensors"](state, path, metadata)
                converted = load_model("Ouroboros-1.2B", path, dtype=torch.float64)
                for encoder, decoder in attention_aliases(converted):
                    self.assertIs(converted.get_parameter(encoder), converted.get_parameter(decoder))
                self.assertEqual(converted.fc_t2p.weight.dtype, torch.float64)
                self.assertIs(converted.p_t5_model.shared, converted.p_t5_model.encoder.embed_tokens)
                # A contradictory duplicate must fail even for task-pruned loading.
                broken = dict(state)
                key = "p_t5_model.decoder.block.0.layer.0.SelfAttention.q.weight"
                broken[key] = broken[key] + 1
                EXPORT["write_safetensors"](broken, path, metadata)
                with self.assertRaisesRegex(ValueError, "shared attention weights differ"):
                    load_model("Ouroboros-1.2B", path, task="prot2text")
                broken = dict(state)
                broken["fc_t2p.weight"] = broken["fc_t2p.weight"] + 1
                EXPORT["write_safetensors"](broken, path, metadata)
                with self.assertRaisesRegex(ValueError, "reverse projection"):
                    load_model("Ouroboros-1.2B", path)

    def test_lora_merge_keeps_distinct_encoder_decoder_updates(self):
        from ouroboros.lora import merge_adapter
        with patch.dict(MODELS, {"Ouroboros-1.2B": Architecture(16, 32, 1, 2)}):
            model = Ouroboros("Ouroboros-1.2B")
            expected = {}
            with tempfile.TemporaryDirectory() as folder:
                root = Path(folder)
                (root / "ouroboros_adapter.json").write_text(json.dumps({"model": "Ouroboros-1.2B"}))
                for scope in ("p_t5_model", "t_t5_model"):
                    base = root / scope
                    base.mkdir()
                    (base / "adapter_config.json").write_text(json.dumps({
                        "peft_type": "LORA", "bias": "none", "r": 2, "lora_alpha": 4,
                    }))
                    state = {}
                    for name, layer in model.get_submodule(scope).named_modules():
                        if not isinstance(layer, torch.nn.Linear) or name.split(".")[-1] not in ("q", "k", "v", "o"):
                            continue
                        a = torch.full((2, layer.in_features), 0.01)
                        b = torch.full((layer.out_features, 2), 0.02 if name.startswith("encoder.") else 0.03)
                        state[f"base_model.model.{name}.lora_A.weight"] = a
                        state[f"base_model.model.{name}.lora_B.weight"] = b
                        expected[f"{scope}.{name}"] = layer.weight.detach().clone() + 2 * (b @ a)
                    EXPORT["write_safetensors"](state, base / "adapter_model.safetensors", {"format": "pt"})
                self.assertEqual(merge_adapter(model, "Ouroboros-1.2B", root, "both"), len(expected))
            for name, weight in expected.items():
                torch.testing.assert_close(model.get_submodule(name).weight, weight)
            encoder = model.p_t5_model.encoder.block[0].layer[0].SelfAttention.q.weight
            decoder = model.p_t5_model.decoder.block[0].layer[0].SelfAttention.q.weight
            self.assertIsNot(encoder, decoder)

    def test_retained_and_cached_petase_adapters_do_not_merge_with_fix(self):
        from ouroboros.lora import merge_adapter
        import json
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)
            for metadata in (
                {"model": "Ouroboros-1.2B", "status": "pending_backbone_update"},
                {"model": "Ouroboros-1.2B", "base_model_revision": RETIRED_LARGE_REVISION},
            ):
                (path / "ouroboros_adapter.json").write_text(json.dumps(metadata))
                with self.assertRaisesRegex(ValueError, "awaiting replacement"):
                    merge_adapter(torch.nn.Module(), "Ouroboros-1.2B", path)


if __name__ == "__main__":
    unittest.main()
