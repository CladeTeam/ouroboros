import hashlib
import json
from pathlib import Path
import runpy
import tempfile
import unittest

DOWNLOAD = runpy.run_path(str(Path(__file__).resolve().parents[1] / "scripts/download_weights.py"))


class DownloadIntegrityTests(unittest.TestCase):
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
