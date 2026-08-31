#!/usr/bin/env python3
"""Install the pinned SM121 QSA KDA overlay into a vendor SGLang tree.

The repository carries the two files as a small, reviewable downstream
overlay instead of copying an entire SGLang fork. Image construction calls
this script before the transactional source patch queue. It is deliberately
idempotent and refuses to overwrite an existing, different implementation.
"""

from __future__ import annotations

import argparse
import hashlib
import os
import sys
import tempfile
from pathlib import Path


VENDOR_DIR = Path(__file__).resolve().parents[1] / "vendor" / "sglang_kda_qsa_sm121"
FILES = {
    "__init__.py": "9c2d20610fff25822a66fc929dd8bf3d44632e59d5aae918ef67c776c7a2cf91",
    "kernel.py": "2c134578b73e4562f046de261c2d4cdd7ddf35e8ca292ee0aeebe3ba75cbbebb",
}
PACKAGE_INIT = """# SPDX-License-Identifier: Apache-2.0
\"\"\"Q38-engine KDA kernel overlays for the pinned SGLang tree.\"\"\"

# q38-engine:kda-package
"""


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _atomic_write(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary_name = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary_name, path)
    except OSError:
        try:
            os.unlink(temporary_name)
        except OSError:
            pass
        raise


def _install_one(source: Path, target: Path, expected: str) -> dict[str, str]:
    if not source.is_file():
        raise RuntimeError(f"missing KDA vendor source: {source}")
    observed_source = _sha256(source)
    if observed_source != expected:
        raise RuntimeError(
            f"KDA vendor source digest mismatch for {source.name}: "
            f"expected {expected}, observed {observed_source}"
        )
    if target.is_file():
        observed_target = _sha256(target)
        if observed_target != expected:
            raise RuntimeError(
                f"refusing to overwrite non-matching KDA target {target}: "
                f"expected {expected}, observed {observed_target}"
            )
        return {"file": str(target), "status": "already-present", "sha256": observed_target}
    _atomic_write(target, source.read_bytes())
    observed_target = _sha256(target)
    if observed_target != expected:
        raise RuntimeError(
            f"KDA target self-check failed for {target}: "
            f"expected {expected}, observed {observed_target}"
        )
    return {"file": str(target), "status": "installed", "sha256": observed_target}


def install(source_root: Path) -> list[dict[str, str]]:
    package_root = source_root / "python/sglang/kernels/kda_kernels"
    package_root.mkdir(parents=True, exist_ok=True)
    package_init = package_root / "__init__.py"
    package_bytes = PACKAGE_INIT.encode("utf-8")
    if package_init.is_file():
        if package_init.read_bytes() != package_bytes:
            raise RuntimeError(
                f"refusing to overwrite existing KDA package initializer: {package_init}"
            )
        package_status = "already-present"
    else:
        _atomic_write(package_init, package_bytes)
        package_status = "installed"
    results = [{"file": str(package_init), "status": package_status, "sha256": _sha256(package_init)}]
    for name, expected in FILES.items():
        results.append(_install_one(VENDOR_DIR / name, package_root / "qwen38_qsa_sm121" / name, expected))
    return results


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", type=Path, required=True)
    args = parser.parse_args()
    for result in install(args.source_root):
        print(f"[{result['status']}] {result['file']} sha256={result['sha256']}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, RuntimeError, ValueError) as exc:
        print(f"KDA overlay install: {exc}", file=sys.stderr)
        raise SystemExit(2)
