"""Compiler/cache inventory and warmup postconditions."""

from __future__ import annotations

import hashlib
import json
import os
import shlex
import subprocess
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


def snapshot_remote(worker_ssh: str, roots: Iterable[CacheRoot], *, timeout: float = 30.0) -> CacheSnapshot:
    """Snapshot cache roots on a worker over read-only SSH.

    The worker need not have this repository installed.  A small standard
    library Python probe returns file counts, sizes, and mtime signatures so
    the same postcondition logic can compare both ranks.
    """

    root_values = [{"name": root.name, "path": str(root.path)} for root in roots]
    probe = (
        "import json, os, sys; "
        "roots=json.loads(sys.argv[1]); out={}; "
        "\nfor root in roots:\n"
        " name=root['name']; base=root['path']; files=0; total=0; entries={}; signatures={};\n"
        " if os.path.isdir(base):\n"
        "  for current, _, names in os.walk(base):\n"
        "   for filename in names:\n"
        "    path=os.path.join(current, filename)\n"
        "    try:\n"
        "     stat=os.stat(path); rel=os.path.relpath(path, base).replace(os.sep, '/'); key=f'{name}/{rel}'; files+=1; total+=stat.st_size; entries[key]=stat.st_size; signatures[key]=f'{stat.st_size}:{stat.st_mtime_ns}'\n"
        "    except OSError: pass\n"
        " out[name]={'files':files,'bytes':total,'entries':entries,'signatures':signatures}\n"
        "print(json.dumps(out, sort_keys=True))"
    )
    command = [
        "ssh",
        "-o",
        "BatchMode=yes",
        "-o",
        "ConnectTimeout=10",
        worker_ssh,
        "sh",
        "-lc",
        shlex.quote(shlex.join(["python3", "-c", probe, json.dumps(root_values)])),
    ]
    try:
        completed = subprocess.run(command, check=False, capture_output=True, text=True, timeout=timeout)
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise RuntimeError(f"remote cache snapshot failed: {exc}") from exc
    if completed.returncode != 0:
        raise RuntimeError(f"remote cache snapshot failed: {completed.stderr[-1000:]}")
    try:
        payload = json.loads(completed.stdout)
    except json.JSONDecodeError as exc:
        raise RuntimeError(f"remote cache snapshot returned invalid JSON: {completed.stdout[-1000:]}") from exc
    files: dict[str, int] = {}
    sizes: dict[str, int] = {}
    entries: dict[str, int] = {}
    signatures: dict[str, str] = {}
    for root in root_values:
        name = root["name"]
        value = payload.get(name, {}) if isinstance(payload, dict) else {}
        files[name] = int(value.get("files", 0))
        sizes[name] = int(value.get("bytes", 0))
        entries.update({str(key): int(raw) for key, raw in (value.get("entries", {}) or {}).items()})
        signatures.update({str(key): str(raw) for key, raw in (value.get("signatures", {}) or {}).items()})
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
