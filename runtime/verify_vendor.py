#!/usr/bin/env python3
"""Verify the selected container carries the recorded vendor provenance."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path


def inspect_image(image: str) -> dict:
    completed = subprocess.run(
        ["docker", "image", "inspect", image],
        check=False,
        capture_output=True,
        text=True,
    )
    if completed.returncode != 0:
        raise RuntimeError(f"docker image inspect failed for {image}: {completed.stderr.strip()}")
    try:
        document = json.loads(completed.stdout)
        return document[0]
    except (json.JSONDecodeError, IndexError, TypeError) as exc:
        raise RuntimeError(f"unexpected docker inspect output for {image}") from exc


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", required=True)
    parser.add_argument("--manifest", type=Path, default=Path(__file__).resolve().parents[1] / "vendor" / "manifest.json")
    parser.add_argument(
        "--require-engine-contract",
        action="store_true",
        help="also require the derived q38-engine contract labels (not present on the vendor base image)",
    )
    args = parser.parse_args(argv)
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    image = inspect_image(args.image)
    labels = image.get("Config", {}).get("Labels", {}) or {}
    expected = manifest["image"]["base_digest"]
    base_label = labels.get("ai.radixark.base.image", "")
    if expected not in base_label:
        raise RuntimeError(f"base digest mismatch: expected {expected}, observed {base_label or '<missing>'}")
    for key, expected_value in manifest.get("required_runtime_labels", {}).items():
        observed = labels.get(key, "")
        if key.endswith("sglang_commit"):
            ok = observed.startswith(str(expected_value))
        else:
            ok = observed == expected_value
        if not ok:
            raise RuntimeError(f"label mismatch {key}: expected {expected_value!r}, observed {observed!r}")
    engine_labels = manifest.get("required_engine_labels", {}) if args.require_engine_contract else {}
    if not isinstance(engine_labels, dict):
        raise RuntimeError("manifest required_engine_labels must be an object")
    for key, expected_value in engine_labels.items():
        observed = labels.get(key, "")
        if observed != expected_value:
            raise RuntimeError(f"engine label mismatch {key}: expected {expected_value!r}, observed {observed!r}")
    output = {
        "image": args.image,
        "image_id": image.get("Id"),
        "base_label": base_label,
        "labels": {key: labels.get(key) for key in manifest.get("required_runtime_labels", {})},
        "engine_labels": {key: labels.get(key) for key in engine_labels},
        "status": "verified",
    }
    print(json.dumps(output, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, RuntimeError, KeyError, json.JSONDecodeError) as exc:
        print(f"verify_vendor: {exc}", file=sys.stderr)
        raise SystemExit(2)
