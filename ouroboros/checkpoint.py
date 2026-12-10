"""Publish locally staged checkpoint files with bounded retries and verification."""

import hashlib
import os
from pathlib import Path
import shutil
import time
import uuid


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024**2), b""):
            digest.update(block)
    return digest.hexdigest()


def publish_file(source, target, attempts=3):
    """Keep the previous file until a complete, verified replacement is ready."""
    source, target = Path(source), Path(target)
    expected = sha256(source)
    target.parent.mkdir(parents=True, exist_ok=True)
    for attempt in range(attempts):
        temporary = target.with_name(f".{target.name}.{uuid.uuid4().hex}.tmp")
        try:
            with source.open("rb") as inp, temporary.open("wb") as out:
                shutil.copyfileobj(inp, out, length=8 * 1024**2)
                out.flush()
                os.fsync(out.fileno())
            if temporary.stat().st_size != source.stat().st_size or sha256(temporary) != expected:
                raise OSError(f"Checkpoint verification failed: {target}")
            temporary.replace(target)
            return expected
        except OSError:
            if attempt + 1 == attempts:
                raise
            time.sleep(attempt + 1)
        finally:
            temporary.unlink(missing_ok=True)
