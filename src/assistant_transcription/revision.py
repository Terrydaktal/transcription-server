"""Identify the deployable source independently of the installed GPU runtime."""

import hashlib
from pathlib import Path


def source_files(root: Path):
    package = root / "src/assistant_transcription"
    names = ["whisper_service.py", "deploy-ai", "pyproject.toml", "uv.lock"]
    paths = [root / name for name in names]
    for pattern in ("*.py", "*.txt"):
        paths.extend(package.rglob(pattern))
    for path in sorted(paths):
        if path.is_symlink() or not path.is_file() or not path.resolve().is_relative_to(root.resolve()):
            raise ValueError(f"Invalid server source file: {path}")
        yield path.relative_to(root).as_posix(), path.read_bytes()


def fingerprint(files):
    digest = hashlib.sha256()
    for name, data in files:
        digest.update(name.encode() + b"\0" + hashlib.sha256(data).digest())
    return digest.hexdigest()


def source_revision(root: Path):
    # A standalone wheel may not have a source checkout alongside it.
    if not (root / "deploy-ai").is_file():
        return None
    return fingerprint(source_files(root))
