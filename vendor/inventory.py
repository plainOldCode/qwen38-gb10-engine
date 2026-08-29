#!/usr/bin/env python3
"""Capture an immutable source/package inventory for a vendor image input."""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
from pathlib import Path
from typing import Any


EXCLUDED_PARTS = {".git", "__pycache__", ".cache", "triton-cache", "flashinfer-cache"}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _git(root: Path, *args: str) -> str | None:
    try:
        result = subprocess.run(["git", "-C", str(root), *args], check=False, capture_output=True, text=True)
    except OSError:
        return None
    return result.stdout if result.returncode == 0 else None


def inventory(root: Path) -> dict[str, Any]:
    files = []
    for path in sorted(root.rglob("*")):
        if not path.is_file() or any(part in EXCLUDED_PARTS for part in path.parts):
            continue
        relative = path.relative_to(root).as_posix()
        try:
            size = path.stat().st_size
            digest = _sha256(path)
        except OSError:
            continue
        files.append({"path": relative, "bytes": size, "sha256": digest})
    diff = _git(root, "diff", "--no-ext-diff", "--binary")
    untracked = _git(root, "ls-files", "--others", "--exclude-standard")
    document = {
        "schema": 1,
        "root": str(root),
        "file_count": len(files),
        "files": files,
        "git": {
            "head": (_git(root, "rev-parse", "HEAD") or "").strip(),
            "diff_sha256": hashlib.sha256((diff or "").encode("utf-8")).hexdigest(),
            "untracked": (untracked or "").splitlines(),
        },
    }
    # This digest is independent of the absolute checkout path and can be
    # compared directly with a worker inventory in a paired-rank manifest.
    document["inventory_sha256"] = hashlib.sha256(
        json.dumps(files, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    return document


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = inventory(args.root.resolve())
    document = json.dumps(result, indent=2, sort_keys=True) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(document, encoding="utf-8")
    else:
        print(document, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
