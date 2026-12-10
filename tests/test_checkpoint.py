import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from ouroboros import checkpoint


class CheckpointPublicationTests(unittest.TestCase):
    def test_partial_write_retries_without_replacing_previous_file(self):
        with tempfile.TemporaryDirectory() as folder:
            source, target = Path(folder) / "source", Path(folder) / "target"
            source.write_bytes(b"new checkpoint" * 100)
            target.write_bytes(b"previous checkpoint")
            copy = checkpoint.shutil.copyfileobj
            attempts = []

            def transient(inp, out, **kwargs):
                attempts.append(1)
                if len(attempts) < 3:
                    self.assertEqual(target.read_bytes(), b"previous checkpoint")
                    out.write(b"partial")
                    raise OSError("simulated EIO")
                return copy(inp, out, **kwargs)

            with patch.object(checkpoint.shutil, "copyfileobj", transient), patch.object(checkpoint.time, "sleep"):
                digest = checkpoint.publish_file(source, target)
            self.assertEqual(len(attempts), 3)
            self.assertEqual(target.read_bytes(), source.read_bytes())
            self.assertEqual(digest, checkpoint.sha256(source))
            self.assertFalse(list(Path(folder).glob(".*.tmp")))

    def test_permanent_failure_keeps_previous_file(self):
        with tempfile.TemporaryDirectory() as folder:
            source, target = Path(folder) / "source", Path(folder) / "target"
            source.write_bytes(b"new checkpoint")
            target.write_bytes(b"previous checkpoint")
            with patch.object(checkpoint.shutil, "copyfileobj", side_effect=OSError("simulated EIO")), patch.object(checkpoint.time, "sleep"):
                with self.assertRaises(OSError):
                    checkpoint.publish_file(source, target)
            self.assertEqual(target.read_bytes(), b"previous checkpoint")
            self.assertFalse(list(Path(folder).glob(".*.tmp")))

    def test_equal_size_corruption_is_not_published(self):
        with tempfile.TemporaryDirectory() as folder:
            source, target = Path(folder) / "source", Path(folder) / "target"
            source.write_bytes(b"new checkpoint")
            target.write_bytes(b"previous checkpoint")

            def corrupted(inp, out, **kwargs):
                out.write(b"x" * len(source.read_bytes()))

            with patch.object(checkpoint.shutil, "copyfileobj", corrupted):
                with self.assertRaisesRegex(OSError, "verification failed"):
                    checkpoint.publish_file(source, target, attempts=1)
            self.assertEqual(target.read_bytes(), b"previous checkpoint")


if __name__ == "__main__":
    unittest.main()
