"""Compiler/cache inventory and warmup postconditions."""

from __future__ import annotations

import hashlib
import json
import time
from dataclasses import dataclass
from dataclasses import field
from pathlib import Path
from typing import Iterable, Mapping


@dataclass(frozen=True)
class CacheRoot:
    name: str
    path: Path


@dataclass(frozen=True)
class CacheSnapshot:
    captured_at: float
    files: Mapping[str, int]
    bytes: Mapping[str, int]
    entries: Mapping[str, int] = field(default_factory=dict)
    entry_signatures: Mapping[str, str] = field(default_factory=dict)

    @property
    def fingerprint(self) -> str:
        payload = json.dumps(
            {"files": self.files, "bytes": self.bytes, "entries": self.entries, "entry_signatures": self.entry_signatures},
            sort_keys=True,
        ).encode("utf-8")
        return hashlib.sha256(payload).hexdigest()


def snapshot(roots: Iterable[CacheRoot]) -> CacheSnapshot:
    files: dict[str, int] = {}
    sizes: dict[str, int] = {}
    entries: dict[str, int] = {}
    signatures: dict[str, str] = {}
    for root in roots:
        if not root.path.exists():
            files[root.name] = 0
            sizes[root.name] = 0
            continue
        count = 0
        total = 0
        for path in root.path.rglob("*"):
            if not path.is_file():
                continue
            try:
                count += 1
                size = path.stat().st_size
                total += size
                key = f"{root.name}/{path.relative_to(root.path).as_posix()}"
                entries[key] = size
                stat = path.stat()
                signatures[key] = f"{stat.st_size}:{stat.st_mtime_ns}"
            except OSError:
                continue
        files[root.name] = count
        sizes[root.name] = total
    return CacheSnapshot(time.time(), files, sizes, entries, signatures)


def delta(before: CacheSnapshot, after: CacheSnapshot) -> dict[str, dict[str, int]]:
    names = sorted(set(before.files) | set(after.files))
    return {
        name: {
            "files_added": after.files.get(name, 0) - before.files.get(name, 0),
            "bytes_added": after.bytes.get(name, 0) - before.bytes.get(name, 0),
            "entries_added": sum(1 for key in after.entries if key.startswith(name + "/") and key not in before.entries),
            "entries_removed": sum(1 for key in before.entries if key.startswith(name + "/") and key not in after.entries),
            "entries_changed": sum(
                1
                for key in set(before.entry_signatures) & set(after.entry_signatures)
                if key.startswith(name + "/") and before.entry_signatures[key] != after.entry_signatures[key]
            ),
        }
        for name in names
    }


def postcondition(
    before: CacheSnapshot,
    after: CacheSnapshot,
    *,
    required_roots: Iterable[str] = (),
    allow_new_entries: bool = True,
    expected_new_entries: Iterable[str] = (),
) -> dict[str, object]:
    changes = delta(before, after)
    missing = [name for name in required_roots if after.files.get(name, 0) < 1]
    expected = set(expected_new_entries)
    new_entries = sorted(set(after.entries) - set(before.entries))
    changed_entries = sorted(
        key
        for key in set(before.entry_signatures) & set(after.entry_signatures)
        if before.entry_signatures[key] != after.entry_signatures[key]
    )
    unexpected = [entry for entry in new_entries + changed_entries if not allow_new_entries and entry not in expected]
    return {
        "before_fingerprint": before.fingerprint,
        "after_fingerprint": after.fingerprint,
        "delta": changes,
        "new_entries": new_entries,
        "changed_entries": changed_entries,
        "removed_entries": sorted(set(before.entries) - set(after.entries)),
        "missing_required_roots": missing,
        "unexpected_new_entries": unexpected,
        "passed": not missing and not unexpected,
    }
