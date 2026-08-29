"""Ordered, anchor-checked and atomic source patch/verification queue."""

from __future__ import annotations

import hashlib
import json
import os
import re
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

from engine.q38_gb10.errors import PatchError


@dataclass(frozen=True)
class PatchSpec:
    patch_id: str
    kind: str
    target: str
    expected_sha256: str
    anchors: tuple[str, ...]
    marker: str
    reason: str
    profiles: tuple[str, ...]
    rollback: str
    post_sha256: str = ""

    @classmethod
    def from_json(cls, raw: dict[str, Any]) -> "PatchSpec":
        try:
            return cls(
                patch_id=str(raw["id"]),
                kind=str(raw["kind"]),
                target=str(raw["target"]),
                expected_sha256=str(raw.get("expected_sha256", "")),
                post_sha256=str(raw.get("post_sha256", "")),
                anchors=tuple(str(x) for x in raw.get("anchors", ())),
                marker=str(raw["marker"]),
                reason=str(raw.get("reason", "")),
                profiles=tuple(str(x) for x in raw.get("profiles", ())),
                rollback=str(raw.get("rollback", "")),
            )
        except (KeyError, TypeError) as exc:
            raise PatchError(f"malformed patch specification: {raw!r}") from exc


def load_specs(manifest: Path | str) -> tuple[PatchSpec, ...]:
    path = Path(manifest)
    try:
        document = json.loads(path.read_text(encoding="utf-8"))
        entries = document["queue"]
    except (OSError, KeyError, TypeError, json.JSONDecodeError) as exc:
        raise PatchError(f"cannot read patch manifest {path}: {exc}") from exc
    if not isinstance(entries, list):
        raise PatchError("patch manifest queue must be a list")
    if any(not isinstance(entry, dict) for entry in entries):
        raise PatchError("patch manifest queue entries must be objects")
    specs = tuple(PatchSpec.from_json(entry) for entry in entries)
    ids = [spec.patch_id for spec in specs]
    if ids != sorted(ids) or len(set(ids)) != len(ids):
        raise PatchError("patch IDs must be unique and lexicographically ordered")
    missing_digests = [spec.patch_id for spec in specs if not re.fullmatch(r"[0-9a-f]{64}", spec.expected_sha256)]
    if missing_digests:
        raise PatchError("patches require immutable 64-hex input digests: " + ", ".join(missing_digests))
    malformed_post = [
        spec.patch_id
        for spec in specs
        if spec.post_sha256 and not re.fullmatch(r"[0-9a-f]{64}", spec.post_sha256)
    ]
    if malformed_post:
        raise PatchError("patch postconditions require immutable 64-hex digests: " + ", ".join(malformed_post))
    return specs


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _resolve_target(source_root: Path, relative: str) -> Path:
    root = source_root.resolve()
    target = (root / relative).resolve()
    if target != root and root not in target.parents:
        raise PatchError(f"patch target escapes source root: {relative}")
    return target


def verify_spec(spec: PatchSpec, source_root: Path | str) -> dict[str, Any]:
    target = _resolve_target(Path(source_root), spec.target)
    if not target.is_file():
        raise PatchError(f"patch {spec.patch_id}: target does not exist: {spec.target}")
    content = target.read_text(encoding="utf-8")
    missing = [anchor for anchor in spec.anchors if anchor not in content]
    if missing:
        raise PatchError(f"patch {spec.patch_id}: missing anchors: {missing}")
    actual_hash = sha256_file(target)
    if spec.marker in content:
        if not spec.post_sha256:
            raise PatchError(
                f"patch {spec.patch_id}: marker is present but no postcondition digest is declared"
            )
        if actual_hash != spec.post_sha256:
            raise PatchError(
                f"patch {spec.patch_id}: postcondition digest mismatch for {spec.target}: "
                f"expected {spec.post_sha256}, observed {actual_hash}"
            )
        return {
            "id": spec.patch_id,
            "kind": spec.kind,
            "target": spec.target,
            "sha256": actual_hash,
            "anchors": list(spec.anchors),
            "marker": spec.marker,
            "status": "verified-postcondition",
        }
    if spec.expected_sha256 and actual_hash != spec.expected_sha256:
        raise PatchError(
            f"patch {spec.patch_id}: digest mismatch for {spec.target}: "
            f"expected {spec.expected_sha256}, observed {actual_hash}"
        )
    return {
        "id": spec.patch_id,
        "kind": spec.kind,
        "target": spec.target,
        "sha256": actual_hash,
        "anchors": list(spec.anchors),
        "marker": spec.marker,
        "status": "verified",
    }


def apply_text_replacement(
    spec: PatchSpec,
    source_root: Path | str,
    *,
    before: str,
    after: str,
    check_only: bool = False,
) -> dict[str, Any]:
    """Apply one explicitly supplied replacement with atomic write semantics.

    The generic queue only permits a replacement when its input anchors and
    optional digest match exactly.  Running it twice is safe: the marker and
    postcondition make the second invocation a no-op verification.
    """

    return apply_text_replacements(
        spec,
        source_root,
        replacements=((before, after),),
        check_only=check_only,
    )


def apply_text_replacements(
    spec: PatchSpec,
    source_root: Path | str,
    *,
    replacements: Iterable[tuple[str, str]],
    check_only: bool = False,
) -> dict[str, Any]:
    """Apply several ordered replacements as one atomic source transaction.

    This is used when multiple boundary edits share one SGLang source file.
    The input digest is checked once, every replacement anchor must be unique,
    and the final file digest is checked against the declared postcondition.
    """

    target = _resolve_target(Path(source_root), spec.target)
    if not target.is_file():
        raise PatchError(f"patch {spec.patch_id}: target does not exist: {spec.target}")
    original = target.read_text(encoding="utf-8")
    replacement_list = tuple(replacements)
    if spec.marker in original:
        if not all(after in original for _, after in replacement_list):
            raise PatchError(f"patch {spec.patch_id}: marker present but postcondition is absent")
        final_hash = sha256_file(target)
        if spec.post_sha256 and final_hash != spec.post_sha256:
            raise PatchError(
                f"patch {spec.patch_id}: already-applied postcondition digest mismatch: "
                f"expected {spec.post_sha256}, observed {final_hash}"
            )
        return {"id": spec.patch_id, "status": "already-applied", "target": spec.target, "sha256": final_hash}
    verification = verify_spec(spec, source_root)
    updated = original
    for before, after in replacement_list:
        if updated.count(before) != 1:
            raise PatchError(f"patch {spec.patch_id}: replacement anchor must occur exactly once")
        updated = updated.replace(before, after, 1)
        if after not in updated:
            raise PatchError(f"patch {spec.patch_id}: replacement postcondition is absent")
    if spec.marker not in updated:
        raise PatchError(f"patch {spec.patch_id}: final marker is absent")
    if check_only:
        verification["status"] = "would-apply"
        return verification
    target_dir = target.parent
    fd, temporary_name = tempfile.mkstemp(prefix=f".{target.name}.", dir=target_dir)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="") as stream:
            stream.write(updated)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary_name, target)
    except OSError as exc:
        try:
            os.unlink(temporary_name)
        except OSError:
            pass
        raise PatchError(f"patch {spec.patch_id}: atomic write failed: {exc}") from exc
    final_hash = sha256_file(target)
    if spec.post_sha256 and final_hash != spec.post_sha256:
        raise PatchError(
            f"patch {spec.patch_id}: post-write digest mismatch: "
            f"expected {spec.post_sha256}, observed {final_hash}"
        )
    final = target.read_text(encoding="utf-8")
    if spec.marker not in final or not all(after in final for _, after in replacement_list):
        raise PatchError(f"patch {spec.patch_id}: post-write self-check failed")
    return {"id": spec.patch_id, "status": "applied", "target": spec.target, "sha256": final_hash}


def verify_queue(manifest: Path | str, source_root: Path | str, *, profile: str | None = None) -> list[dict[str, Any]]:
    results = []
    for spec in load_specs(manifest):
        if profile is not None and profile not in spec.profiles:
            continue
        results.append(verify_spec(spec, source_root))
    return results
