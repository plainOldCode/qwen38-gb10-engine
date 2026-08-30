#!/usr/bin/env python3
"""Correlate SGLang CUDA-Graph replays with the first NaN/raw-token failure.

SGLang emits the replay-key record only when ``SGLANG_LOG_DECODE_GRAPH_KEY``
is enabled.  This utility deliberately treats an absent replay record as
``unobservable`` rather than as a clean graph run.  It is a log-only forensic
tool: it never changes a running server or attempts to infer a kernel-level
root cause from decoded text.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Iterable, Mapping

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from engine.q38_gb10.evidence import write_artifact


_TIMESTAMP = re.compile(r"^\[(?P<timestamp>[^]]+)\]")
_GRAPH_REPLAY = re.compile(
    r"Decode graph replay: worker=(?P<worker>\S+) "
    r"key_size=(?P<key_size>\d+) \((?P<key_kind>[^)]+)\) "
    r"mode=(?P<mode>\S+) raw_bs=(?P<raw_bs>\d+)"
    r"(?: slots=(?P<slots>.*))?$"
)
_DECODE_BATCH = re.compile(
    r"Decode batch,.*?#running-req:\s*(?P<running>\d+).*?"
    r"cuda graph:\s*(?P<graph>True|False)"
)
_NAN = re.compile(
    r"NaN detected(?P<bang>!)?(?: in |! )?(?P<detail>.*)$",
    re.IGNORECASE,
)
_CANARY = re.compile(r"Q38 raw token canary detected(?P<detail>.*)$", re.IGNORECASE)


def _event_base(source: str, line_number: int, line: str) -> dict[str, Any]:
    match = _TIMESTAMP.search(line)
    return {
        "source": source,
        "line": line_number,
        "timestamp": match.group("timestamp") if match else None,
        "text": line.rstrip("\n"),
    }


def parse_log(lines: Iterable[str], *, source: str = "<memory>") -> dict[str, Any]:
    """Parse one rank log and correlate anomalies with the latest graph state."""

    events: list[dict[str, Any]] = []
    graph_replays: list[dict[str, Any]] = []
    decode_batches: list[dict[str, Any]] = []
    anomalies: list[dict[str, Any]] = []
    last_graph: dict[str, Any] | None = None
    last_decode_batch: dict[str, Any] | None = None

    for line_number, raw_line in enumerate(lines, 1):
        line = raw_line.rstrip("\n")
        base = _event_base(source, line_number, line)
        graph = _GRAPH_REPLAY.search(line)
        if graph:
            event = {
                **base,
                "kind": "graph_replay",
                "worker": graph.group("worker"),
                "key_size": int(graph.group("key_size")),
                "key_kind": graph.group("key_kind"),
                "mode": graph.group("mode"),
                "raw_batch_size": int(graph.group("raw_bs")),
                "slots": graph.group("slots"),
            }
            graph_replays.append(event)
            events.append(event)
            last_graph = event
            continue

        decode = _DECODE_BATCH.search(line)
        if decode:
            event = {
                **base,
                "kind": "decode_batch",
                "running_requests": int(decode.group("running")),
                "cuda_graph": decode.group("graph") == "True",
            }
            decode_batches.append(event)
            events.append(event)
            last_decode_batch = event

        nan = _NAN.search(line)
        canary = _CANARY.search(line)
        if nan or canary:
            kind = "nan" if nan else "canary"
            match = nan or canary
            event = {
                **base,
                "kind": kind,
                "detail": (match.group("detail") or "").strip(),
                "nearest_graph_replay": last_graph,
                "nearest_decode_batch": last_decode_batch,
            }
            anomalies.append(event)
            events.append(event)

    return {
        "source": source,
        "graph_replays": graph_replays,
        "decode_batches": decode_batches,
        "anomalies": anomalies,
        "events": events,
    }


def audit_logs(logs: Mapping[str, Iterable[str]] | Iterable[tuple[str, Iterable[str]]]) -> dict[str, Any]:
    """Return a JSON-safe cross-rank graph/anomaly summary.

    ``logs`` accepts either a mapping of source name to lines or an iterable
    of ``(source, lines)`` pairs.  Keeping this function independent of files
    makes it useful for unit tests and for callers that already archived rank
    output in memory.
    """

    items = logs.items() if isinstance(logs, Mapping) else logs
    parsed = [parse_log(lines, source=str(source)) for source, lines in items]
    graph_replays = [event for report in parsed for event in report["graph_replays"]]
    decode_batches = [event for report in parsed for event in report["decode_batches"]]
    anomalies = [event for report in parsed for event in report["anomalies"]]
    workers = Counter(str(event["worker"]) for event in graph_replays)
    modes = Counter(str(event["mode"]) for event in graph_replays)
    graph_states = Counter(str(event["cuda_graph"]).lower() for event in decode_batches)
    first_anomaly = min(
        anomalies,
        key=lambda event: (event.get("timestamp") or "", event.get("source", ""), event.get("line", 0)),
        default=None,
    )
    if anomalies:
        status = "fail"
    elif not graph_replays:
        status = "unobservable"
    else:
        status = "pass"
    if anomalies and graph_replays:
        interpretation = (
            "NaN/canary is correlated with the latest captured graph metadata; "
            "this is an upstream handoff signal, not a kernel root-cause proof."
        )
    elif anomalies:
        interpretation = (
            "NaN/canary was observed, but graph replay keys were not logged; "
            "repeat with SGLANG_LOG_DECODE_GRAPH_KEY=1 before assigning graph causality."
        )
    else:
        interpretation = "No NaN/canary was observed in the supplied logs."
    return {
        "case": "decode-graph-log-audit",
        "status": status,
        "logs": [report["source"] for report in parsed],
        "graph_replay_count": len(graph_replays),
        "decode_batch_count": len(decode_batches),
        "anomaly_count": len(anomalies),
        "graph_workers": dict(sorted(workers.items())),
        "graph_modes": dict(sorted(modes.items())),
        "decode_batch_graph_states": dict(sorted(graph_states.items())),
        "first_anomaly": first_anomaly,
        "anomalies": anomalies,
        "per_log": parsed,
        "interpretation": interpretation,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("logs", nargs="+", type=Path, help="head/worker rank logs to inspect")
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args(argv)
    loaded: dict[str, list[str]] = {}
    for path in args.logs:
        try:
            loaded[str(path)] = path.read_text(encoding="utf-8", errors="replace").splitlines()
        except OSError as exc:
            parser.error(f"cannot read {path}: {exc}")
    result = audit_logs(loaded)
    if args.output_dir:
        write_artifact(args.output_dir, "graph-audit.json", result)
    print(json.dumps(result, indent=2, sort_keys=True, default=str))
    return 0 if result["status"] == "pass" else 1


if __name__ == "__main__":
    raise SystemExit(main())
