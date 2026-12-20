"""VD54-G. Plain PCM for decoders, separate provenance and coverage for scoring.

The complete WAV includes both artificial margins. A and B use the first
publication in each native stream, even when a later publication covers more.
All spans are half-open sample intervals at 16 kHz. The active span includes
pauses between the first and last active blocks. Both fractions are geometric.
Rust records the first frame-aligned sample match for each publication. An
identical repeated sequence can make the original time ambiguous.
"""

from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

import numpy as np

import experiment as exp
from experiment import require
from hybrid_run import encode, sha
import profile_stage as stage
import voice_design_adapter as adapter
import voice_design_bank as bank
import voice_design_capture as capture

ARMS = ("a", "b")
VIEWS = ("whole", *ARMS)


@dataclass(frozen=True, slots=True, eq=False, repr=False)
class Inventory:
    """Only pcm values go to a decoder. Keep slots, arms and proof with the scorer."""

    slots: list[tuple[dict, str, str, np.ndarray | None, dict]]
    arms: tuple[list[dict | None], list[dict | None]]
    pcm: dict[str, np.ndarray]
    views: dict[str, list[str | None]]
    proof: dict


def _coverage(start, end, left, right):
    n = right - left
    lost_start = max(0, min(start, right) - left)
    lost_end = max(0, right - max(end, left))
    covered = n - lost_start - lost_end
    return dict(
        samples=covered, fraction=covered / n, lost_start=lost_start, lost_end=lost_end
    )


def _span(pcm, wave, marks, start, end, *, selected):
    require(
        type(start) is type(end) is int and 0 <= start < end <= wave.size,
        "vd54g_bounds",
    )
    raw = wave[start:end].tobytes()
    digest = sha(raw)
    if digest in pcm:
        require(pcm[digest].base == raw, "vd54g_collision")
    elif selected:
        # Own exactly this interval. Even setflags(write=True) cannot thaw bytes.
        pcm[digest] = np.frombuffer(raw, dtype="<f4")
    return dict(
        start=start,
        end=end,
        pcm_f32le_sha256=digest,
        native=_coverage(start, end, marks["onset"], marks["end"]),
        active=_coverage(start, end, marks["active_onset"], marks["active_end"]),
    )


def _row(root, i, slot, events, pcm, views):
    _, _, _, wave, marks = slot
    report = dict(
        slot=i,
        status=marks["status"],
        wav_sha256=marks["sha256"],
        reference=None,
        whole=None,
        a=[],
        b=[],
    )
    if wave is None:
        require(
            marks["status"] != "ok" and all(e is None for e in events),
            "vd54g_unavailable",
        )
        return report

    native = [marks["onset"], marks["end"]]
    active = [marks["active_onset"], marks["active_end"]]
    require(
        type(wave) is np.ndarray
        and wave.dtype == np.dtype("<f4")
        and wave.dtype.metadata is None
        and wave.flags.c_contiguous
        and wave.shape == (marks["samples"],)
        and marks["status"] == "ok"
        and 0 <= native[0] <= active[0] < active[1] <= native[1] <= wave.size,
        "vd54g_wave",
    )
    alias = adapter.label(i)
    wav = stage.locked(
        root / adapter.FOLDER / "forward" / (alias + ".wav"), marks["sha256"]
    )
    require(wave.tobytes() == bank._decode(wav[44:]).tobytes(), "vd54g_pcm")
    report["reference"] = dict(native=native, active=active)
    report["whole"] = _span(pcm, wave, marks, 0, wave.size, selected=True)
    views["whole"][i] = report["whole"]["pcm_f32le_sha256"]
    for arm, event in zip(ARMS, events, strict=True):
        require(
            event is not None
            and event["id"] == alias
            and event["sha256"] == marks["sha256"],
            "vd54g_event",
        )
        for ordinal, clip in enumerate(event["clips"]):
            span = _span(
                pcm, wave, marks, clip["start"], clip["end"], selected=ordinal == 0
            )
            report[arm].append(
                dict(
                    **span,
                    ordinal=ordinal,
                    kind=clip["kind"],
                    leading_speech_cut=clip["leading_speech_cut"],
                    command_tail=clip["command_tail"],
                )
            )
            if ordinal == 0:
                views[arm][i] = span["pcm_f32le_sha256"]
    return report


def _close(paths, seals, arms):
    # Keep raw A1 and B1 rows bound to the four file pins, including timers
    # and verifier text. Neither is copied into the public interval proof.
    first = {"a1": arms[0], "b1": arms[1]}
    for run, path in zip(capture.RUNS, paths, strict=True):
        raw = stage.locked(path, seals[run])
        if run in first:
            rows = [event for event in first[run] if event is not None]
            lines = raw.splitlines()
            require(
                len(lines) == len(rows)
                and all(
                    encode(stage.record(line, "vd54g_json")) == encode(row)
                    for line, row in zip(lines, rows, strict=True)
                ),
                "vd54g_receipt",
            )


def inventory(
    root: Path,
    forward: str,
    reverse: str,
    bank_pin: str,
    adapter_pin: str,
    paths: Iterable[Path],
    capture_pin: str,
) -> Inventory:
    """Index first appearances by canonical slot, then whole, A and B within it.

    paths follows VD54-F (A1 B1 B2 A2). capture_pin is sha(encode(report)).
    A missing wave gives three None entries. A readable wave without a
    publication keeps its whole view. Only the first publication of each arm
    enters the decoder inventory. proof retains every interval and its ordinal.
    """
    paths = tuple(paths)
    require(len(paths) == 4, "vd54g_paths")
    bank._pin(capture_pin)
    pins = dict(forward=forward, reverse=reverse)

    def state():
        return exp.digest(exp.LAB / "voice_design_intervals.py"), capture._snapshot(
            root, pins, bank_pin, paths
        )

    before = state()
    args = root, forward, reverse, bank_pin, adapter_pin
    report, arms = capture.acquire(*args, paths)
    require(sha(encode(report)) == capture_pin, "vd54g_capture")
    require(
        report["schema"] == "nexa-synthetic-vd54-capture-v1"
        and report["native_indices"] == pins
        and report["bank"] == bank_pin
        and report["adapter"] == adapter_pin
        and report["acquisition_order"] == list(capture.RUNS),
        "vd54g_origin",
    )
    require(report["repeats_match"] is True, "vd54g_replicas")
    seals = {run: report["captures"][run]["sha256"] for run in capture.RUNS}
    require(
        not report["duplicate_bytes"] and len(set(seals.values())) == 4, "vd54g_copy"
    )

    slots = list(adapter.load(*args))
    require(
        len(slots) == 480 and len(arms) == 2 and all(len(a) == 480 for a in arms),
        "vd54g_grid",
    )
    manifest = stage.record(
        stage.locked(root / bank.FOLDER / bank.INDEX, bank_pin), "vd54g_index"
    )
    canonical = {c["id"]: c for c in bank.native.assignments("forward")}
    pcm, rows = {}, []
    views = {name: [None] * len(slots) for name in VIEWS}
    for i, (slot, entry) in enumerate(zip(slots, manifest["rows"], strict=True)):
        case, order, profile, wave, marks = slot
        require(
            encode(case) == encode(canonical[entry["id"]])
            and profile == marks["profile"]
            and encode(dict(id=case["id"], order=order, marks=marks)) == encode(entry),
            "vd54g_slot",
        )
        rows.append(_row(root, i, slot, (arms[0][i], arms[1][i]), pcm, views))
        if wave is not None:
            # Retain a single immutable copy of each full signal, even for
            # identical syntheses. Their positions and metadata remain distinct.
            slots[i] = case, order, profile, pcm[views["whole"][i]], marks

    proof = dict(
        schema="nexa-synthetic-vd54-intervals-v1",
        version=1,
        synthetic_only=True,
        production_authorized_by_report=False,
        physical_actions_measured=False,
        independent_validation=False,
        source_sha256=before[0],
        native_indices=pins,
        bank=bank_pin,
        adapter=adapter_pin,
        capture=capture_pin,
        files=seals,
        repeats_match=report["repeats_match"],
        variants_match=report["variants_match"],
        rate=16000,
        format="mono-f32le",
        views_sha256=sha(encode(views)),
        counts=dict(
            slots=len(slots),
            unique=len(pcm),
            selected={
                name: sum(k is not None for k in view) for name, view in views.items()
            },
            additional={
                arm: sum(max(0, len(r[arm]) - 1) for r in rows) for arm in ARMS
            },
        ),
        pcm=[dict(sha256=k, samples=x.size) for k, x in pcm.items()],
        rows=rows,
    )
    _close(paths, seals, arms)
    require(before == state() and sha(encode(report)) == capture_pin, "vd54g_changed")
    return Inventory(slots, arms, pcm, views, proof)
