"""Redacted, atomic run-artifact bundle writer."""

from __future__ import annotations

import json
import os
import re
import subprocess
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

from .evidence import redact, sha256_text


_SECRET_TEXT = re.compile(
    r"(?i)(--api-key\s+|api[_-]?key[=:]\s*|authorization:\s*bearer\s+|hf[_-]?token[=:]\s*)([^\s'\"]+)"
)


def redact_text(text: str) -> str:
    return _SECRET_TEXT.sub(lambda match: match.group(1) + "<redacted>", text)


def redact_argv(argv: Sequence[str]) -> list[str]:
    """Redact both inline secrets and values following a secret flag."""

    redacted: list[str] = []
    expect_value = False
    for argument in argv:
        if expect_value:
            redacted.append("<redacted>")
            expect_value = False
            continue
        value = str(argument)
        if re.search(r"(?i)(?:^|--)(?:api[_-]?key|hf[_-]?token|password|secret)$", value):
            redacted.append(value)
            expect_value = True
        else:
            redacted.append(redact_text(value))
    return redacted


class ArtifactBundle:
    """Collect manifest, commands, logs and metrics without leaking secrets."""

    def __init__(self, root: Path | str, *, run_id: str | None = None):
        base = Path(root)
        stamp = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
        suffix = re.sub(r"[^A-Za-z0-9_.-]+", "_", run_id or "run")
        candidate = base / f"{stamp}-{suffix}"
        for attempt in range(100):
            path = candidate if attempt == 0 else base / f"{stamp}-{suffix}-{attempt:02d}"
            try:
                path.mkdir(parents=True, exist_ok=False)
                self.path = path
                break
            except FileExistsError:
                continue
        else:  # pragma: no cover - requires a pathological busy artifact root
            raise FileExistsError(f"could not allocate a unique artifact directory under {base}")
        self.manifest: dict[str, Any] = {
            "schema": 1,
            "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "pid": os.getpid(),
            "run_id": run_id or "run",
            "files": [],
            "commands": [],
            "metrics": {},
        }

    def update(self, values: Mapping[str, Any]) -> None:
        self.manifest.update(redact(dict(values)))

    def add_command(
        self,
        name: str,
        argv: Sequence[str],
        *,
        returncode: int | None = None,
        stdout: str = "",
        stderr: str = "",
    ) -> None:
        self.manifest["commands"].append(
            {
                "name": name,
                "argv": redact_argv(argv),
                "returncode": returncode,
                "stdout_file": self._write_text(f"commands/{len(self.manifest['commands']):03d}-{name}.stdout", stdout),
                "stderr_file": self._write_text(f"commands/{len(self.manifest['commands']):03d}-{name}.stderr", stderr),
                "stdout_sha256": sha256_text(redact_text(stdout)),
                "stderr_sha256": sha256_text(redact_text(stderr)),
            }
        )

    def add_text(self, name: str, text: str, *, role: str = "evidence") -> str:
        relative = self._write_text(f"{role}/{name}", text)
        sanitized = redact_text(text)
        self.manifest["files"].append({
            "path": relative,
            "role": role,
            "bytes": len(sanitized.encode("utf-8")),
            "sha256": sha256_text(sanitized),
        })
        return relative

    def add_file(self, source: Path | str, *, name: str | None = None, role: str = "evidence") -> str | None:
        path = Path(source)
        if not path.is_file():
            return None
        try:
            text = path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            return None
        return self.add_text(name or path.name, redact_text(text), role=role)

    def add_metrics(self, values: Mapping[str, Any]) -> None:
        self.manifest["metrics"].update(redact(dict(values)))

    def finalize(self) -> Path:
        target = self.path / "manifest.json"
        temporary = target.with_suffix(".tmp")
        temporary.write_text(json.dumps(redact(self.manifest), indent=2, sort_keys=True, default=str) + "\n", encoding="utf-8")
        temporary.replace(target)
        return target

    def _write_text(self, relative: str, text: str) -> str:
        safe = Path(*[re.sub(r"[^A-Za-z0-9_.-]+", "_", part) for part in Path(relative).parts])
        target = self.path / safe
        target.parent.mkdir(parents=True, exist_ok=True)
        temporary = target.with_suffix(target.suffix + ".tmp")
        temporary.write_text(redact_text(text), encoding="utf-8")
        temporary.replace(target)
        return safe.as_posix()


def run_command(argv: Sequence[str], *, timeout: float = 30.0) -> tuple[int, str, str]:
    try:
        completed = subprocess.run(argv, check=False, capture_output=True, text=True, timeout=timeout)
    except (OSError, subprocess.TimeoutExpired) as exc:
        return 127, "", str(exc)
    return completed.returncode, completed.stdout, completed.stderr
