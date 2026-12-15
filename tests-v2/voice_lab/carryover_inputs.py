"""Authenticate the native references before reducing them to acoustic pulses."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import bridge_proof as bridge
import bridge_proof_inputs as proof
import causal_cover_cache as cache
import causal_cover_stream as live
import experiment as exp
import rebind_reads as binder
import recognize
from ablate_transcript import fingerprint
from carryover_stream import Pulse, pulse
from experiment import require


@dataclass(frozen=True, slots=True)
class Window:
    first: int
    close: int  # inclusive
    start: int
    trigger: int | None = None  # None for ordinary clips

    @property
    def extra(self):
        return self.trigger is not None


@dataclass(frozen=True, slots=True)
class Entry:
    key: str
    request: bool
    onset: int
    end: int  # exclusive
    pulses: tuple[Pulse, ...]
    window: Window | None


def entry(case, streams, signal, verified):
    key = case["id"]
    cur, h90, native = (streams[k][key] for k in proof.METHODS)
    require(not verified or native["clips"], "verified_without_clip")
    frames = tuple(live.project(cur, h90, signal))
    pulses = tuple(map(pulse, frames))
    window = None
    if native["clips"]:
        clip = native["clips"][0]
        start = clip["start"] // live.FRAME
        close = (clip["end"] - 1) // live.FRAME
        if verified:
            resolution = live.decide(frames)
            require(
                resolution.reason == "quiet_prefix"
                and resolution.endpoint == close
                and resolution.first_probe is not None,
                "unconfirmed_native_tail",
            )
            window = Window(resolution.first_probe, close, start, start + live.HISTORY)
        else:
            first = next((i for i, f in enumerate(pulses) if f.ordinary), None)
            require(first is not None and first <= close, "ordinary_without_crossing")
            window = Window(first, close, start)
    return Entry(
        key,
        case["request"],
        case["onset"] // live.FRAME,
        (case["end"] + live.FRAME - 1) // live.FRAME,
        pulses,
        window,
    )


def source():
    src = proof.source()
    for name in (
        "carryover.py",
        "carryover_inputs.py",
        "carryover_stream.py",
        "carryover_report.py",
        "CARRYOVER.md",
        "causal_cover_cache.py",
        "causal_cover_stream.py",
        "name_cover.py",
    ):
        src["runners"]["tests-v2/voice_lab/" + name] = exp.digest(exp.LAB / name)
    return src


def unpack(values):
    folder, report, pin, cur, h90, sub, archive = values
    report = Path(report)
    captures = dict(zip(proof.METHODS, map(Path, (cur, h90, sub)), strict=True))
    return Path(folder), report, pin, captures, Path(archive)


def paths(values):
    bank, report, _, captures, archive = unpack(values)
    return [
        bank,
        report,
        report.with_name("cases.jsonl"),
        archive,
        *captures.values(),
        *(Path(str(p) + ".cache.json") for p in captures.values()),
    ]


def load(split, values, src):
    bank, report, pin, captures, archive = unpack(values)
    require(bank.name == split and report.name == "run.json", "wrong_split_or_report")
    proof.check_pins({report: pin})
    run = exp.read_json(report)
    protocol = run["protocol"]
    origin = protocol["source"]
    require(
        run["schema"] == bridge.SCHEMA
        and run["state"] == "complete"
        and run["scope"] == "synthetic_capture_only"
        and run["production_authorized_by_report"] is False
        and run["actions_measured"]
        is run["asr_measured"]
        is run["timings_measured"]
        is False
        and run["protocol_sha256"] == fingerprint(protocol)
        and origin["dirty"] is False
        and re.fullmatch("[0-9a-f]{40}", origin["git"])
        and binder.same(origin["runners"], proof.source()["runners"]),
        "invalid_bridge_proof",
    )
    detail = report.with_name("cases.jsonl")
    pins = {
        report: pin,
        detail: run["cases_sha256"],
        archive: protocol["cache_sha256"],
    }
    for k, path in captures.items():
        pins[path] = protocol[k]["capture_sha256"]
        pins[Path(str(path) + ".cache.json")] = protocol[k]["sidecar_sha256"]
    proof.check_pins(pins)
    cases, info = proof.bank(bank)
    streams, core = proof.load(captures, pins, src, cases, info)
    causal = protocol["causal_sha256"]
    require(
        (causal is None or re.fullmatch("[a-f0-9]{64}", causal))
        and binder.same(
            protocol, dict(core, source=origin, bank=info, causal_sha256=causal)
        ),
        "different_protocol",
    )
    rows = recognize.indexed(detail)
    require(list(rows) == list(cases), "wrong_grid")
    recomputed = []
    for key, case in cases.items():
        expected = rows[key]["predicted"]
        require(
            expected is None if causal is None else type(expected) is bool,
            "invalid_prediction",
        )
        recomputed.append(bridge.compare(key, case, streams, expected))
    require(
        binder.same(recomputed, list(rows.values()))
        and not any(row["issues"] for row in recomputed)
        and binder.same(bridge.summarize(recomputed), run["result"]),
        "different_bridge_result",
    )
    signals = cache.load(
        (archive, pins[archive]),
        bank,
        SimpleNamespace(events=streams["current"]),
        SimpleNamespace(link=core, capture=captures["h90"], events=streams["h90"]),
    )
    entries = [
        entry(case, streams, signals[k], rows[k]["verified_extra"])
        for k, case in cases.items()
    ]
    return (
        entries,
        dict(core, proof_sha256=pin, cases_sha256=pins[detail], bank=info),
        pins,
    )
