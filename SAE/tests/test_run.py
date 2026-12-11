import contextlib
import gzip
import hashlib
import io
import json
import runpy
import sys
import tempfile
import unittest
from importlib.machinery import SourceFileLoader
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import patch


ARCHIVE = Path(__file__).resolve().parents[1]
DECODER = ARCHIVE / "interpretability_interplm_text_decoder"
WORKER = DECODER / "random_self_eval_server_v1" / "random_eval_token_worker.py"
HELPERS = {
    "generator_sha256": DECODER / "server_bundle_v1/scripts/server_generate_layer24.py",
    "fingerprint_code_sha256": DECODER / "random_self_generation_full/fingerprint.py",
}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


class LauncherTests(unittest.TestCase):
    def test_random_eval_hashes_loaded_sources(self):
        # Make an empty synthetic shard and exercise the actual worker's config
        # writing path, including its real source hashing, without a GPU.
        with tempfile.TemporaryDirectory() as temporary:
            workspace = Path(temporary)
            eligible = workspace / "data" / "eligible_sequences"
            sequences = eligible / "sequences"
            sequences.mkdir(parents=True)
            manifest = eligible / "sequence_bundle_manifest.json"
            manifest.write_text(json.dumps({
                "split": "validation", "eligible_proteins": 0, "hash_shards": 8,
            }), encoding="utf-8")
            (sequences / "eligible_000.fasta.gz").write_bytes(gzip.compress(b""))
            checkpoint = workspace / "stub.pt"
            checkpoint.write_bytes(b"fixture")
            output = workspace / "out"
            argv = [
                str(ARCHIVE / "run.py"), "--workspace", str(workspace),
                "decoder/random_self_eval_server_v1/random_eval_token_worker.py",
                "--bundle-root", str(workspace), "--repo", str(workspace),
                "--checkpoint", str(checkpoint), "--protein-tokenizer", str(workspace),
                "--text-tokenizer", str(workspace), "--output", str(output),
                "--split", "validation", "--expected-proteins", "0",
                "--expected-manifest-sha256", digest(manifest),
                "--shard-begin", "0", "--shard-end", "1",
                "--expected-fingerprint", "fixture",
                "--expected-checkpoint-sha256", digest(checkpoint),
            ]
            torch = ModuleType("torch")
            torch.__version__ = "fixture"
            torch.cuda = SimpleNamespace(is_available=lambda: True, get_device_name=lambda _: "fixture")
            torch.inference_mode = lambda: (lambda fn: fn)
            modeling_outputs = ModuleType("transformers.modeling_outputs")
            modeling_outputs.BaseModelOutput = object
            stubs = {
                "torch": torch, "numpy": ModuleType("numpy"),
                "transformers": ModuleType("transformers"),
                "transformers.modeling_outputs": modeling_outputs,
            }
            model = SimpleNamespace(
                t_t5_model=SimpleNamespace(encoder=object()),
                text_decoder_randomization_info={"method": "fixture"},
                text_tokenizer=SimpleNamespace(pad_token_id=0, eos_token_id=1),
            )
            exec_module = SourceFileLoader.exec_module
            staged = []

            def load_with_mock_model(loader, module):
                exec_module(loader, module)
                if module.__name__ == WORKER.stem:
                    staged.append(module.GENERATION_PACKAGE)
                    for module_name in ("fingerprint", "server_generate_layer24"):
                        imported = Path(sys.modules[module_name].__file__).resolve()
                        self.assertEqual(imported.parent, module.GENERATION_PACKAGE)
                    module.load_model = lambda *_a, **_kw: (model, checkpoint)
                    module.decoder_fingerprint = lambda _model: {"sha256": "fixture"}

            with (
                patch.dict(sys.modules, stubs),
                patch.object(sys, "argv", argv),
                patch.object(sys, "path", list(sys.path)),
                patch.object(sys, "dont_write_bytecode", True),
                patch.object(SourceFileLoader, "exec_module", load_with_mock_model),
                contextlib.redirect_stdout(io.StringIO()),
            ):
                runpy.run_path(str(ARCHIVE / "run.py"), run_name="__main__")

            config = json.loads((output / "worker_000_001_config.json").read_text(encoding="utf-8"))
            self.assertEqual(config["worker_code_sha256"], digest(WORKER))
            for key, source in HELPERS.items():
                self.assertEqual(config[key], digest(source))
            self.assertEqual(len(staged), 1)
            self.assertFalse(staged[0].exists())


if __name__ == "__main__":
    unittest.main()
