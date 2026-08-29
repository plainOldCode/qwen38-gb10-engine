#!/usr/bin/env python3
"""Run the local profile and vendor audit and optionally emit an artifact."""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", type=Path)
    parser.add_argument("--image", default=os.environ.get("Q38_IMAGE", "qwen38-flashnext-dspark:local"))
    parser.add_argument("--artifact-dir", type=Path)
    args = parser.parse_args()
    command = [sys.executable, "-m", "engine.q38_gb10.cli", "audit", "--image", args.image]
    if args.source_root:
        command += ["--source-root", str(args.source_root)]
    if args.artifact_dir:
        command += ["--artifact-dir", str(args.artifact_dir)]
    return subprocess.run(command, check=False).returncode


if __name__ == "__main__":
    raise SystemExit(main())
