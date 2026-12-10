"""Summarize device Task/copy events inside named, synchronized iterations.

Task-active time is a device program envelope, not pure arithmetic utilization.
Task and copy intervals can overlap; interval unions prevent double-counting.
Unattributed gaps are not automatically labelled as CPU preparation time.
"""

import argparse
import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path

ITERATION = "swp/measured_iteration/"
DEVICE_EVENT = re.compile(r"^(npu[^:]+)::(Task|h2d|d2h|d2d)(?:::|$)", re.I)


def interval_union(intervals):
    merged = []
    for start, end in sorted(intervals):
        if end <= start:
            continue
        if merged and start <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(end, merged[-1][1]))
        else:
            merged.append((start, end))
    return sum(end - start for start, end in merged)


def completed_spans(events):
    """Normalize Chrome X, synchronous B/E and async b/e span records."""
    spans, sync, asynchronous = [], defaultdict(list), defaultdict(list)
    for event in events:
        if not isinstance(event, dict):
            continue
        try:
            stamp = float(event.get("ts", float("nan")))
        except (TypeError, ValueError):
            continue
        if not math.isfinite(stamp):
            continue
        phase = event.get("ph")
        if phase == "X":
            try:
                duration = float(event.get("dur", 0))
            except (TypeError, ValueError):
                continue
            if math.isfinite(duration) and duration > 0:
                spans.append({**event, "ts": stamp, "dur": duration})
        elif phase == "B":
            sync[(event.get("pid"), event.get("tid"))].append(event)
        elif phase == "E":
            stack = sync[(event.get("pid"), event.get("tid"))]
            if stack:
                begin = stack.pop()
                duration = stamp - float(begin["ts"])
                if duration > 0:
                    spans.append({**begin, "ph": "X", "ts": float(begin["ts"]), "dur": duration})
        elif phase in ("b", "e"):
            identity = event.get("id2", event.get("id"))
            if identity is None:
                continue
            key = (event.get("pid"), event.get("cat"), event.get("scope"), json.dumps(identity, sort_keys=True))
            stack = asynchronous[key]
            if phase == "b":
                stack.append(event)
            elif stack:
                begin = stack.pop()
                duration = stamp - float(begin["ts"])
                if duration > 0:
                    spans.append({**begin, "ph": "X", "ts": float(begin["ts"]), "dur": duration})
    return spans


def clipped_union(intervals, start, end):
    return interval_union((max(a, start), min(b, end)) for a, b in intervals
                          if a < end and b > start)


def analyze(path):
    payload = json.loads(Path(path).read_text())
    if isinstance(payload, dict) and payload.get("displayTimeUnit") == "ns":
        # Chrome displayTimeUnit changes presentation, not the trace-event us unit.
        pass
    events = payload.get("traceEvents", []) if isinstance(payload, dict) else payload
    if not isinstance(events, list):
        raise ValueError("Expected Chrome traceEvents or a list of events.")
    spans = completed_spans(events)
    windows = sorted((e for e in spans if str(e.get("name", "")).startswith(ITERATION)),
                     key=lambda e: e["ts"])
    devices = defaultdict(lambda: {"tasks": [], "copies": []})
    for event in spans:
        match = DEVICE_EVENT.match(str(event.get("name", "")))
        if match:
            kind = "tasks" if match.group(2).lower() == "task" else "copies"
            devices[match.group(1)][kind].append((event["ts"], event["ts"] + event["dur"]))
    tasks_found = any(v["tasks"] for v in devices.values())
    report = {
        "trace": str(Path(path).resolve()),
        "device_timeline_status": "recognized_NPU_task_events" if tasks_found else "no_recognized_NPU_task_events",
        "iteration_windows": len(windows),
        "trace_time_unit": "microseconds (Chrome trace event convention)",
        "meaning": "NPU Task-active envelopes and explicit copies; gaps are unattributed, not proof of host-only work",
        "completed_span_count": len(spans),
        "event_name_inventory": dict(Counter(str(e.get("name", "")) for e in events if isinstance(e, dict)).most_common(60)),
        "devices": {},
    }
    for device, intervals in sorted(devices.items()):
        rows = []
        for event in windows:
            start, end = event["ts"], event["ts"] + event["dur"]
            wall = end - start
            task = clipped_union(intervals["tasks"], start, end)
            copy = clipped_union(intervals["copies"], start, end)
            active = clipped_union(intervals["tasks"] + intervals["copies"], start, end)
            rows.append({
                "iteration": event["name"], "wall_ms": wall / 1000,
                "task_active_ms": task / 1000,
                "explicit_copy_active_ms": copy / 1000,
                "task_copy_overlap_ms": max(0, task + copy - active) / 1000,
                "unattributed_gap_ms": max(0, wall - active) / 1000,
                "task_active_fraction": task / wall,
            })
        report["devices"][device] = {
            "recognized_task_spans": len(intervals["tasks"]),
            "recognized_copy_spans": len(intervals["copies"]),
            "iterations": rows,
        }
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = analyze(args.trace)
    with args.output.open("x") as handle:
        json.dump(report, handle, indent=2, allow_nan=False)
        handle.write("\n")
    print(report["device_timeline_status"])
    print(f"Saved: {args.output}")


if __name__ == "__main__":
    main()
