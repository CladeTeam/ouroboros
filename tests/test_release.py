"""Release regressions: FIX conversion, both directions, and legacy pinning."""

from pathlib import Path
import runpy
import tempfile
import unittest
from unittest.mock import patch

import torch
from safetensors import safe_open

from ouroboros.inference import Ouroboros, canonical_state, load_model, resolve_artifact
from ouroboros.models import Architecture, LEGACY_LARGE_REVISION, MODELS, RELEASE_MODELS

ROOT = Path(__file__).resolve().parents[1]
EXPORT = runpy.run_path(str(ROOT / "scripts/export_weights.py"))


class LargeFixReleaseTests(unittest.TestCase):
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

    def test_fix_export_round_trip_and_each_direction(self):
        # Use a small architecture to exercise the real conversion and loader.
        with patch.dict(MODELS, {"Ouroboros-1.3B": Architecture(16, 32, 1, 2)}):
            original = Ouroboros("Ouroboros-1.3B").state_dict()
            del original["fc_t2p.weight"]
            canonical = canonical_state({"module." + k: v for k, v in original.items()})
            self.assertTrue(torch.equal(canonical["fc_t2p.weight"], original["fc_p2t.weight"].T))
            with tempfile.TemporaryDirectory() as folder:
                path = Path(folder) / "model.safetensors"
                EXPORT["write_safetensors"](canonical, path, {
                    "format": "ouroboros-dual-v1", "model_id": "Ouroboros-1.3B",
                })
                with safe_open(str(path), framework="pt") as saved:
                    self.assertEqual(set(saved.keys()), canonical.keys())
                    for name, tensor in canonical.items():
                        self.assertTrue(torch.equal(saved.get_tensor(name), tensor), name)
                for task in (None, "prot2text", "text2prot"):
                    model = load_model("Ouroboros-1.3B", path, task=task)
                    self.assertTrue(torch.equal(model.fc_t2p.weight, model.fc_p2t.weight.T))
                    scope = "p_t5_model" if task == "prot2text" else "t_t5_model"
                    source = getattr(model, scope)
                    target = model.t_t5_model if task == "prot2text" else model.p_t5_model
                    projection = model.fc_p2t if task == "prot2text" else model.fc_t2p
                    encoded = source.get_encoder()(input_ids=torch.tensor([[2, 1]]))
                    from transformers.modeling_outputs import BaseModelOutput
                    ids = target.generate(encoder_outputs=BaseModelOutput(
                        last_hidden_state=projection(encoded.last_hidden_state)), max_new_tokens=2)
                    self.assertGreater(ids.numel(), 1)

    def test_legacy_hub_path_pins_v5_but_fix_uses_current_release(self):
        with patch("ouroboros.inference.hf_hub_download", return_value="downloaded") as download:
            resolve_artifact("CladeTeam/Ouroboros-1.2B")
            self.assertEqual(download.call_args.kwargs["revision"], LEGACY_LARGE_REVISION)
            resolve_artifact("CladeTeam/Ouroboros-1.3B")
            self.assertIsNone(download.call_args.kwargs["revision"])
            resolve_artifact("CladeTeam/Ouroboros-1.2B", revision="explicit")
            self.assertEqual(download.call_args.kwargs["revision"], "explicit")
        self.assertIn("Ouroboros-1.3B", RELEASE_MODELS)
        self.assertNotIn("Ouroboros-1.2B", RELEASE_MODELS)


if __name__ == "__main__":
    unittest.main()
