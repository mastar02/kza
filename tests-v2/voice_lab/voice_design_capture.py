"""VD54-F. Audit default synthetic_capture streams in A1 B1 B2 A2 order.

A1 and B1 are the canonical forward reads, returned intact for later analysis.
A2 and B2 are independent reverse reads. Never substitute one for the other.
Only max_wake_ms, trace[*][2] and clips[*].shadow_ms are omitted from content
comparisons, after validation. Raw hashes retain the clocks and verifier text.
Coverage is geometric on the first publication. No quiet or uncut state is
inferred from a missing wave, an absent publication or its endpoint geometry.
"""

from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path
import sys

import numpy as np

import boundary_trace as trace
import dual_phase_events as native
import experiment as exp
from experiment import Invalid, require
from hybrid_run import encode, sha
import measure
import profile_stage as stage
from rebind_reads import THRESHOLD
import voice_design_adapter as adapter
import voice_design_bank as bank

RUNS = ("a1", "b1", "b2", "a2")
PAIRS = (("a1", "a2"), ("b1", "b2"), ("a1", "b1"), ("a2", "b2"))
# Declared by the launcher. A capture stream cannot authenticate its executable.
REVISIONS = {
    "a": "ea1c8c800dc95289928c1137133fdef433e2adcc",
    "b": "7d9d56e0363556c1d4169dd2693516d5002d732e",
}
TIMER_FIELDS = ("max_wake_ms", "trace[*][2]", "clips[*].shadow_ms")
BAD = (
    ValueError,
    TypeError,
    AttributeError,
    KeyError,
    IndexError,
    OverflowError,
    RecursionError,
)


def _snapshot(root, pins, bank_pin, paths):
    def stamp(path, directory=False):
        s = stage.private(path, folder=directory)
        return s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns

    files = []
    for p in paths:
        require(isinstance(p, Path), "vd54f_path")
        files.append((stamp(p.parent, True)[:2], stamp(p)))
    require(len({s[:2] for _, s in files}) == len(paths), "vd54f_duplicate")
    return (
        {
            f: exp.digest(exp.LAB / f)
            for f in (
                "voice_design_capture.py",
                "dual_phase_events.py",
                "boundary_trace.py",
                "bridge_proof_inputs.py",
                "rebind_reads.py",
                "measure.py",
                "phase_repeat_inputs.py",
                "profile_stage.py",
                "boundary_audit.py",
                "hybrid_run.py",
                "bridge_proof.py",
                "ablate_transcript.py",
                "name_cover.py",
            )
        },
        stamp(root, True)[:2],
        adapter._recipe(pins, bank_pin),
        adapter._snapshot(root / adapter.FOLDER),
        bank._snapshot(root / bank.FOLDER),
        [bank._snapshot(bank.native._path(root, order)) for order in pins],
        files,
    )


def _clip_pcm(samples, clip):
    # Both runtimes compute decision_rms after the extra onset: at most
    # 24 - 15 prefix frames, without playback. The exact offset is not exported.
    pcm = samples[clip["start"] : clip["end"]]
    energy = np.square(pcm, dtype=np.float64)
    require(
        any(
            float(np.float32(np.sqrt(energy[n:].mean()))) == clip["rms"]
            for n in range(0, 10 * trace.FRAME, trace.FRAME)
        ),
        "vd54f_rms",
    )


def _stream(slots, raw, reverse):
    indices = [i for i, row in enumerate(slots) if row[3] is not None]
    if reverse:
        indices.reverse()
    lines = raw.splitlines()
    require(
        len(lines) == len(indices) and b"\n".join(lines) + b"\n" == raw, "vd54f_lines"
    )
    records = [stage.record(line, "vd54f_json") for line in lines]
    # Validate the order seen by Rust before placing records back into slots.
    cases = {adapter.label(i): slots[i][-1] for i in indices}
    try:
        # Strict native schema, counter balance, scores, trace maxima, clip
        # bounds, tails, shadow eligibility and all three kinds of timing.
        native._capture(cases, records)
    except BAD:
        raise Invalid("vd54f_event") from None
    rows = [None] * len(slots)
    for i, event in zip(indices, records, strict=True):
        require(event["max_wake_ms"] <= float(np.finfo(np.float32).max), "vd54f_clock")
        for clip in event["clips"]:
            _clip_pcm(slots[i][3], clip)
        rows[i] = event
    keys = measure.capture_keys({r["id"]: r for r in rows if r is not None})
    return rows, dict(sha256=sha(raw), **keys)


def _groups(slot):
    c, synthesis, profile, _, _ = slot
    scope = "requests" if c["request"] else "controls"
    yield "all"
    yield scope
    yield f"synthesis/{synthesis}"
    yield f"profile/{profile}"
    for field in ("split", "voice", "cohort", "family"):
        yield f"{field}/{c[field]}"
    yield f"{c['split']}/{profile}/{scope}"
    if c["request"]:
        yield f"goal/{c['goal']}"
    if c["goal"] in ("f02", "f04"):
        yield "off"
        target = "off_local" if c["goal"] == "f02" else "off_room"
        yield target
        yield f"{c['split']}/{profile}/{target}"
        if c["goal"] == "f02":
            group = "off_literal" if c["cohort"] == "reference" else "off_local_variant"
            yield group
            yield f"{group}/{profile}"
    if (
        c["family"] == "payment"
        and c["split"] == "evaluation"
        and c["id"].endswith("-26")
    ):
        yield "payment_literal"


def _metrics(marks, event):
    clips = event["clips"]
    first = clips[0] if clips else None
    full = bool(
        first and first["start"] <= marks["onset"] and first["end"] >= marks["end"]
    )
    active = bool(
        first
        and first["start"] <= marks["active_onset"]
        and first["end"] >= marks["active_end"]
    )
    clean = bool(first and trace._quiet(first))
    primary = event["peak"] >= THRESHOLD
    secondary = event["secondary"] >= native.SECONDARY
    return dict(
        primary_crossing=primary,
        secondary_crossing=secondary,
        detected_without_crossing=bool(event["detected"])
        and not (primary or secondary),
        detected=bool(event["detected"]),
        selected=bool(event["selected"]),
        dropped=bool(event["dropped"]),
        no_speech=bool(event["no_speech"]),
        incomplete=bool(event["incomplete"]),
        published=bool(first),
        multiple=len(clips) > 1,
        command=any(c["kind"] == 1 for c in clips),
        multi_rate=any(c["kind"] == 5 for c in clips),
        empty_verifier=any(c["kind"] == 5 and not c["shadow"].strip() for c in clips),
        cut=any(c["leading_speech_cut"] for c in clips),
        continued=any(c["command_tail"] == "continued" for c in clips),
        tail_unknown=any(c["command_tail"] == "unknown" for c in clips),
        first_quiet_uncut=clean,
        first_full=full,
        first_full_quiet_uncut=full and clean,
        first_active=active,
        first_active_quiet_uncut=active and clean,
        first_active_late=bool(first and first["start"] > marks["active_onset"]),
        first_active_early=bool(first and first["end"] < marks["active_end"]),
    )


def _summary(slots, runs):
    groups = {}
    unavailable = defaultdict(list)
    for i, slot in enumerate(slots):
        marks = slot[-1]
        if slot[3] is None:
            unavailable[marks["status"]].append(i)
        counts = {}
        for key, rows in runs.items():
            event = rows[i]
            if event is not None:
                counts[key] = {k: int(v) for k, v in _metrics(marks, event).items()}
                counts[key].update(
                    command_clips=sum(c["kind"] == 1 for c in event["clips"]),
                    multi_rate_clips=sum(c["kind"] == 5 for c in event["clips"]),
                )
        for group in _groups(slot):
            if group not in groups:
                groups[group] = dict(
                    slots=0,
                    readable=0,
                    status=Counter(),
                    runs={k: Counter() for k in runs},
                )
            g = groups[group]
            g["slots"] += 1
            g["status"][marks["status"]] += 1
            g["readable"] += slot[3] is not None
            for k, flags in counts.items():
                g["runs"][k].update(flags)
    return groups, unavailable


def _compare(slots, left, right):
    differences = []
    for i, (slot, a, b) in enumerate(zip(slots, left, right, strict=True)):
        if a is None:
            continue
        c, _, profile, _, marks = slot
        # "reference" allows both heads to change and compares every frame,
        # all counters, publication order, crop, veto, tail and verifier text.
        delta = trace._delta(marks, a, b, "reference")
        if not delta["changed"]:
            continue
        old, new = _metrics(marks, a), _metrics(marks, b)
        differences.append(
            dict(
                slot=i,
                request=c["request"],
                split=c["split"],
                family=c["family"],
                profile=profile,
                event_fields=sorted(delta["event_fields"]),
                clip_fields=delta["clip_fields"],
                primary_frames=delta["levels"][0],
                secondary_frames=delta["levels"][1],
                new_intervals=delta["new_intervals"],
                lost_intervals=delta["lost_intervals"],
                gained=[k for k in new if new[k] and not old[k]],
                lost=[k for k in old if old[k] and not new[k]],
            )
        )
    return differences


def acquire(
    root: Path, forward: str, reverse: str, bank_pin: str, adapter_pin: str, paths
):
    """Validate A-forward, B-forward, B-reverse, A-reverse. Return the two first reads."""
    paths = tuple(paths)
    require(len(paths) in (0, 4), "vd54f_paths")
    pins = dict(forward=forward, reverse=reverse)
    before = _snapshot(root, pins, bank_pin, paths)
    slots = adapter.load(root, forward, reverse, bank_pin, adapter_pin)
    require(
        len(slots) == 480 and bool(paths) == any(s[3] is not None for s in slots),
        "vd54f_grid",
    )
    index = stage.record(
        stage.locked(root / adapter.FOLDER / adapter.INDEX, adapter_pin),
        "vd54f_adapter",
    )
    evidence, runs = {}, {}
    for key, path in zip(RUNS, paths):
        order = "reverse" if key.endswith("2") else "forward"
        runs[key], evidence[key] = _stream(
            slots, stage.locked(path), order == "reverse"
        )
        evidence[key].update(order=order, manifest_sha256=index["manifests"][order])

    groups, unavailable = _summary(slots, runs)
    changes = {}
    for a, b in PAIRS if paths else ():
        diff = _compare(slots, runs[a], runs[b])
        equal = (
            evidence[a]["capture_content_sha256"]
            == evidence[b]["capture_content_sha256"]
        )
        require(equal == (not diff), "vd54f_consistency")
        changes[a + "_" + b] = dict(equal=equal, changed=len(diff), differences=diff)
    copies = [
        [k, j]
        for k, j in combinations(runs, 2)
        if evidence[k]["sha256"] == evidence[j]["sha256"]
    ]
    report = dict(
        schema="nexa-synthetic-vd54-capture-v1",
        synthetic_only=True,
        physical_actions_measured=False,
        production_authorized_by_report=False,
        expected_revisions=REVISIONS,
        binary_identity_verified=False,
        independent_validation=False,
        primary_threshold=THRESHOLD,
        secondary_threshold=native.SECONDARY,
        native_indices=pins,
        bank=bank_pin,
        adapter=adapter_pin,
        source=before[0],
        acquisition_order=list(runs),
        captures=evidence,
        duplicate_bytes=copies,
        ignored_for_content=list(TIMER_FIELDS),
        groups=groups,
        unavailable=unavailable,
        comparisons=changes,
        repeats_match=all(changes[k]["equal"] for k in ("a1_a2", "b1_b2"))
        if runs
        else None,
        variants_match=all(changes[k]["equal"] for k in ("a1_b1", "a2_b2"))
        if runs
        else None,
    )
    for key, path in zip(runs, paths, strict=True):
        stage.locked(path, evidence[key]["sha256"])
    require(before == _snapshot(root, pins, bank_pin, paths), "vd54f_changed")
    return report, (runs.get("a1", [None] * 480), runs.get("b1", [None] * 480))


def main(argv=None):
    p = exp.Parser(description=__doc__, allow_abbrev=False)
    p.add_argument("root", type=Path)
    p.add_argument("--forward", required=True)
    p.add_argument("--reverse", required=True)
    p.add_argument("--bank", required=True)
    p.add_argument("--adapter", required=True)
    p.add_argument(
        "paths", type=Path, nargs="*", help="A-forward B-forward B-reverse A-reverse"
    )
    a = p.parse_args(argv)
    try:
        report, _ = acquire(a.root, a.forward, a.reverse, a.bank, a.adapter, a.paths)
        print(encode(report).decode(), end="")
    except (Invalid, OSError, *BAD):
        print('{"error":"vd54f_invalid"}', file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
