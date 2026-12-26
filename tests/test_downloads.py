import hashlib
import json
from pathlib import Path
import runpy
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from ouroboros.models import RETIRED_LARGE_REVISION

DOWNLOAD = runpy.run_path(str(Path(__file__).resolve().parents[1] / "scripts/download_weights.py"))


class DownloadIntegrityTests(unittest.TestCase):
    def test_retired_large_cache_is_refreshed_online_and_rejected_offline(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            old, current = b"retired checkpoint", b"current checkpoint"
            (root / "model.safetensors").write_bytes(old)
            manifest = {"repo": "CladeTeam/Ouroboros-1.2B", "revision": RETIRED_LARGE_REVISION, "files": [
                {"name": "model.safetensors", "bytes": len(old), "sha256": hashlib.sha256(old).hexdigest()},
            ]}
            (root / "download_manifest.json").write_text(json.dumps(manifest))
            files = {"model.safetensors"}
            with self.assertRaisesRegex(ValueError, "retired"):
                DOWNLOAD["download"](manifest["repo"], root, files, files, offline=True)
            info = SimpleNamespace(sha="publication-checkpoint", siblings=[SimpleNamespace(
                rfilename="model.safetensors", size=len(current),
                lfs=SimpleNamespace(sha256=hashlib.sha256(current).hexdigest()),
            )])

            def fetch(*args, **kwargs):
                path = root / "model.safetensors"
                path.write_bytes(current)
                return str(path)

            with patch("huggingface_hub.HfApi") as api, patch("huggingface_hub.hf_hub_download", side_effect=fetch):
                api.return_value.model_info.return_value = info
                result = DOWNLOAD["download"](manifest["repo"], root, files, files)
                self.assertIsNone(api.return_value.model_info.call_args.kwargs["revision"])
            self.assertEqual(result["revision"], "publication-checkpoint")
            self.assertEqual((root / "model.safetensors").read_bytes(), current)

    def test_offline_verification_detects_same_size_corruption(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            original = b"checkpoint-content"
            (root / "model.safetensors").write_bytes(original)
            manifest = {"repo": "example/model", "revision": "test-commit", "files": [
                {"name": "model.safetensors", "bytes": len(original), "sha256": hashlib.sha256(original).hexdigest()},
            ]}
            (root / "download_manifest.json").write_text(json.dumps(manifest))
            verified = DOWNLOAD["download"]("example/model", root, {"model.safetensors"}, {"model.safetensors"}, offline=True)
            self.assertEqual(verified["revision"], "test-commit")
            (root / "model.safetensors").write_bytes(b"x" * len(original))
            with self.assertRaisesRegex(ValueError, "Checksum mismatch"):
                DOWNLOAD["download"]("example/model", root, {"model.safetensors"}, {"model.safetensors"}, offline=True)


if __name__ == "__main__":
    unittest.main()
