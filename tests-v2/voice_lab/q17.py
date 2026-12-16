"""Summarize Q17 from a separately sealed synthetic two-pass recording."""

from __future__ import annotations

import sys
from pathlib import Path

import q17_cpu as cpu
import q17_score as score
import q17_tape as tape
from experiment import Parser, require
from fresh_bank import publish
from hybrid_run import encode, sha

SCHEMA = "nexa-q17-comparison-v1"
TARGET = r"q17-report-[a-z0-9]{1,25}\.json"


def stats(values):
    ordered = sorted(values)
    n = len(ordered)
    require(n > 0, "q17_stats")
    return dict(
        n=n,
        total=sum(ordered),
        maximum=ordered[-1],
        **{f"p{p}": ordered[(p * n - 1) // 100] for p in (50, 95, 99)},
    )


def costs(records):
    elapsed = sum(r["wall_ns"] for r in records)
    cpu_time = sum(r["cpu_ns"] for r in records)
    return dict(
        samples=sum(r["samples"] for r in records),
        processes=1,
        peak_rss_kib=max(r["peak_rss_kib"] for r in records),
        wall_ns=stats(r["wall_ns"] for r in records),
        cpu_ns=stats(r["cpu_ns"] for r in records),
        cpu_seconds_per_wall_second=round(cpu_time / elapsed, 4),
        wall_seconds_per_audio_second=round(
            elapsed * 16000 / (10**9 * sum(r["samples"] for r in records)), 6
        ),
    )


def summarize(data, records, name):
    ordered = sorted(records, key=lambda r: r["index"])
    texts = tuple(row["text"] for row in ordered)
    summary = score.summarize(data.rows, texts)
    return dict(
        order=name,
        texts_sha256=sha(encode(texts)),
        failed=sum(row["status"] == "error" for row in records),
        empty=sum(row["status"] == "ok" and not row["text"].strip() for row in records),
        missing_eos=sum(
            row["status"] == "ok" and row["tokens"][-1] not in cpu.EOS
            for row in records
        ),
        generated_tokens=stats(len(row["tokens"]) for row in records),
        first={k: records[0][k] for k in ("samples", *tape.TIME)},
        all=costs(records),
        after_first=costs(records[1:]),
        scores=summary,
    )


def payload(report, data, pin):
    n = len(data.pcm)
    records = report["records"]
    require(n > 1 and len(records) == 2 * n, "q17_records")
    passes = {
        key: summarize(data, records[i * n : (i + 1) * n], key)
        for i, key in enumerate(tape.PASSES)
    }
    changes = {
        key: sum(
            a[key] != b[key]
            for a, b in zip(records[:n], reversed(records[n:]), strict=True)
        )
        for key in ("tokens", "text", "status")
    }
    blocked = set()
    if any(changes.values()):
        blocked.add("order_instability")
    for result in passes.values():
        for field in ("failed", "missing_eos"):
            if result[field]:
                blocked.add(field)
        blocked.update(result["scores"]["blocked_by"])
    return encode(
        dict(
            schema=SCHEMA,
            synthetic_only=True,
            independent_validation=False,
            production_authorized_by_report=False,
            inference_executed_by_report=False,
            readings_sha256=pin,
            source=report["source"],
            config=report["config"],
            inputs=data.meta,
            load=report["load"],
            passes=passes,
            order_changes=changes,
            failed_readings_scored_as_empty=True,
            blocked_by=sorted(blocked),
        )
    )


def run(root, model, readings, pin, out, verify=None):
    require(type(pin) is str and tape.PIN.fullmatch(pin), "q17_readings")
    previous = tape.location(root, out, TARGET, verify)
    actual, report, data = tape.run(root, model, readings, pin)
    require(pin == actual, "q17_origin")
    raw = payload(report, data, pin)
    require(
        len(raw) <= tape.LIMIT
        and payload(report, data, pin) == raw
        and report["source"] == tape.source(),
        "q17_drift",
    )
    if verify is None:
        publish(out, raw)
    else:
        require(previous == raw, "q17_recompute")
    require(tape.location(root, out, TARGET, sha(raw)) == raw, "q17_output")
    return sha(raw)


def main(argv=None):
    p = Parser(description=__doc__, allow_abbrev=False)
    for name in ("root", "model", "readings", "out"):
        p.add_argument(name, type=Path)
    p.add_argument("--readings-sha256", required=True)
    p.add_argument("--verify")
    a = p.parse_args(argv)
    try:
        print(run(a.root, a.model, a.readings, a.readings_sha256, a.out, a.verify))
    except Exception:
        print("q17_report_failed", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
