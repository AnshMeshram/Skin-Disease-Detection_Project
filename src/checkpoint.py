"""Integrity and atomic publication of the existing v1-model release."""
import hashlib
import os
import tempfile
import urllib.request
from pathlib import Path

from src.memory import log_memory

RELEASE_SIZE = 41_055_300
RELEASE_SHA256 = "83d7b1e1b9bc5b80b744224b5e6054824345190e87721d6c444ce61408d56cc5"
_CHUNK = 256 * 1024


def _verify(path: Path) -> None:
    if path.stat().st_size != RELEASE_SIZE:
        raise ValueError("Incorrect Fold 4 checkpoint size. Check the v1-model asset.")
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(_CHUNK), b""):
            digest.update(chunk)
    if digest.hexdigest() != RELEASE_SHA256:
        raise ValueError("Fold 4 SHA-256 mismatch. Check the v1-model asset.")


def ensure_release(target: Path) -> Path:
    from filelock import FileLock

    target.parent.mkdir(parents=True, exist_ok=True)
    with FileLock(str(target) + ".lock", timeout=180):
        if target.exists():
            _verify(target)
            log_memory("verified cached checkpoint")
            return target

        url = os.environ.get("MODEL_WEIGHTS_URL")
        if not url:
            raise FileNotFoundError("Missing Fold 4 best.pth. Set MODEL_WEIGHTS_URL.")
        log_memory("before checkpoint download")
        output = tempfile.NamedTemporaryFile(dir=target.parent, suffix=".part", delete=False)
        partial = Path(output.name)
        try:
            with output, urllib.request.urlopen(url, timeout=30) as response:
                size = response.headers.get("Content-Length")
                if size is not None and int(size) != RELEASE_SIZE:
                    raise ValueError("Unexpected Content-Length for Fold 4 checkpoint")
                for chunk in iter(lambda: response.read(_CHUNK), b""):
                    if output.tell() + len(chunk) > RELEASE_SIZE:
                        raise ValueError("Oversized Fold 4 checkpoint download")
                    output.write(chunk)
            _verify(partial)
            if target.exists():
                _verify(target)
            else:
                partial.rename(target)
            log_memory("after checkpoint download")
            return target
        except OSError as exc:
            raise RuntimeError(f"Fold 4 checkpoint download failed ({type(exc).__name__}). "
                               "Check MODEL_WEIGHTS_URL, network and storage.") from exc
        finally:
            partial.unlink(missing_ok=True)
