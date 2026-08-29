#!/usr/bin/env python3
"""CLI for fail-closed vendor source verification.

The default operation is verification.  No serving container is mutated by
this command; ``--apply`` is reserved for an explicitly supplied source tree
and a caller-provided replacement fixture.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from patches.queue import verify_queue


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=Path(__file__).with_name("manifest.json"))
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--profile", default=None)
    parser.add_argument("--json", action="store_true", dest="as_json")
    args = parser.parse_args()
    results = verify_queue(args.manifest, args.source_root, profile=args.profile)
    if args.as_json:
        print(json.dumps(results, indent=2, sort_keys=True))
    else:
        for result in results:
            print(f"[OK] {result['id']}: {result['target']} sha256={result['sha256']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
