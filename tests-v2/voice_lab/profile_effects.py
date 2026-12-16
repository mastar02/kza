"""AC7. Paired TR1 house scores on already authenticated synthetic AC5 inputs.

Requires the runner's _frozen cases, exact source intervals, neutral column
and per-profile AC5/AC7 bindings. A clip receipt alone contains neither its
absolute coordinates nor proof of which signal transform produced its text.
Keep all 24 house conditions separate. 'waves' counts a source at most once;
'totals' counts its actual publications/contacts. Deltas use the same wave,
and control exposure is also checked at each publication. No action interface.
"""

from collections import Counter

import activity_pcm as ac5
import aux_states_pairs as contact
import boundary_proof as proof
import bridge_reserves_score as ba9
import endpoint_report as ep
import ma1_reads
import ma1_score as ma
import modal_reads
import spanish_adapter_score as sc
import speaker_reads
import speaker_score as ks
import transition_diff as diff
import transition_score as tr
from experiment import Invalid, require
from hybrid_run import encode, sha

PROFILES = ac5.PROFILES
CANDIDATES = ("peak", "hp100")
ARMS = diff.ARMS
PRIMARY = ("cur", "on_off", "silent")
PINS = {
    "ks2": speaker_reads.MANIFEST,
    "lq1": modal_reads.MANIFEST,
    "ma1": ma1_reads.MANIFEST,
}
FILES = {
    f"{initial}-{arm}-{mode}.jsonl"
    for initial in tr.INITIALS
    for arm in ARMS
    for mode in proof.MODES
}
# TR1 reports all contacts. Admissions, model calls and spoken answers on
# controls veto a candidate if new. Attempts and changes always veto it.
EXTRA_RISKS = ("unverified_contact", "wrong_destination")
RISKS = (*diff.RISKS, *EXTRA_RISKS)
EXPOSURES = contact.CONTACT | {"control_query_answer"}


def _groups(suite, cases):
    # All three full scorers reopen their recipe files. Reauthenticate their
    # *serialized* grids instead, then use the common TR1 evidence path below.
    require(type(suite) is str and suite in PINS, "ac7_suite")
    n, _, repeats = sc.GRID[suite]
    require(
        type(cases) is dict
        and len(cases) == n
        and all(k == c["id"] for k, c in cases.items())
        and sha(b"".join(map(encode, cases.values()))) == PINS[suite],
        "ac7_manifest",
    )
    requests = {k for k, c in cases.items() if c["request"]}
    controls = cases.keys() - requests
    literal = {k for k, c in cases.items() if c["pair"] == sc.LITERAL_PAIR[suite]}
    actions = {k for k in requests if cases[k]["action"]}
    require(
        len(requests) == len(controls)
        and len(literal & requests) == len(literal & controls) == repeats
        and all(cases[k]["expected"] == "off" for k in literal & requests),
        "ac7_population",
    )
    return dict(
        requests=requests,
        controls=controls,
        actions=actions,
        queries=requests - actions,
        off_literal=literal & requests,
        off_literal_controls=literal & controls,
        other_requests=requests - literal,
        other_controls=controls - literal,
    )


def _slots(raw, keys):
    require(type(raw) is bytes and 0 < len(raw) <= proof.MAX, "ac7_column")
    return ep._slots(raw, keys)


def _fixed(row):
    # No tolerance for changes to the second decode, even its timing.
    require(type(row.get("reads")) is list and len(row["reads"]) == 2, "ac7_reads")
    fixed = {k: v for k, v in row.items() if k not in ("reads", "cpu_ms", "latency_ms")}
    return encode([fixed, row["reads"][1], row["reads"][0]["model_id"]])


def _inputs(suite, cases, events, profiles, receipts):
    diff._keys(events, ARMS)
    for grid, names in ((profiles, ARMS), (receipts, FILES)):
        diff._keys(grid, PROFILES)
        for cols in grid.values():
            diff._keys(cols, names)
    bound, shared = {}, {}
    for arm, n in zip(ARMS, ac5.SIZES[suite][:2], strict=True):
        stream = events[arm]
        require(
            type(stream) is list and [e["id"] for e in stream] == list(cases),
            "ac7_order",
        )
        native = {e["id"]: e for e in stream}
        slots = {
            (k, i): (k, clip["start"], clip["end"])
            for k, event in native.items()
            for i, clip in enumerate(event["clips"])
        }
        require(len(slots) == len(set(slots.values())) == n, "ac7_publications")
        columns = {p: _slots(profiles[p][arm], slots) for p in PROFILES}
        for key, interval in slots.items():
            anchor = _fixed(columns["neutral"][key])
            for p, reads in columns.items():
                row = reads[key]
                require(_fixed(row) == anchor, "ac7_frozen_fields")
                # The same interval can be published by both arms. Its kind
                # and shadow belong to the delivery, its ASR results do not.
                first = row["reads"][0]
                evidence = encode([dict(first, latency_ms=None), row["reads"][1]])
                require(
                    shared.setdefault((p, interval), evidence) == evidence,
                    "ac7_shared",
                )
        bound[arm] = native, columns
    require(len(shared) == len(PROFILES) * ac5.SIZES[suite][2], "ac7_intervals")
    return bound


def _observe(cases, native, reads, raw, data, initial, suggestion):
    receipts = _slots(data, reads)
    proof.bind_receipts(raw, receipts.values(), suggestion)
    mock = (4, suggestion)
    before, projected = tr._project(receipts, initial, mock)
    # This is the shared kernel used by KS2, modal_score and ma1_score.
    canonical = ks._validate_evidence(cases, native, reads, projected, mock)
    waves, details = tr._waves(
        cases, native, reads, receipts, (before, projected, canonical)
    )
    column, controls = {}, {}
    for key, case in cases.items():
        event, row = native[key], waves[key]
        diff._validate_row(row, case, before != tr._target(before, case["expected"]))
        extra = ma._pack(row, case, event, reads, receipts)["extra"]
        marks = set(extra) | set(row["flags"]) | {f for f in ba9.TRACK if row[f]}
        totals = Counter()
        for i, clip in enumerate(event["clips"]):
            slot = key, i
            detail = contact._contact(case, clip["kind"], receipts[slot])
            if not case["request"]:
                # TR1 recognizes more ON replies than the canonical contact
                # adapter. A changed reply can expose a state without adding
                # any new calls, playback or admissions.
                detail["control_query_answer"] = details[key][i]["control_query_answer"]
                controls[slot] = detail
            totals.update(
                publications=1,
                secondary=int(clip["kind"] == 5),
                full=int(details[key][i]["full"]),
                late_start=int(clip["start"] > case["onset"]),
                early_end=int(clip["end"] < case["end"]),
                leading_speech_cut=int(clip["leading_speech_cut"]),
            )
            totals.update({k: int(v) for k, v in detail.items() if v})
            if detail["unverified_contact"]:
                marks.add("unverified_contact")
        column[key] = marks, totals
    return column, controls


def _total(keys, column):
    summary = ba9._total(keys, column)
    # Keep core zeroes explicit, including silent groups and empty controls.
    return dict(
        n=len(keys),
        waves=dict.fromkeys(
            (
                *ba9.TRACK,
                *tr.RISKS,
                "detected",
                *EXTRA_RISKS,
            ),
            0,
        )
        | dict(summary["waves"]),
        totals=dict(summary["totals"]),
    )


def _paired(groups, reference, candidate):
    a, old = reference
    b, new = candidate
    changes = {}
    for name, keys in groups.items():
        delta = ba9._change(keys, a, b)
        changes[name] = dict(
            n=len(keys), gained=dict(delta["gained"]), lost=dict(delta["lost"])
        )
    # One new control exposure can hide behind a lost one on the same
    # waveform. Count the affected slots, never sum model or state repeats.
    require(old.keys() == new.keys(), "ac7_controls")
    increases = Counter(f for k in old for f in EXPOSURES if new[k][f] > old[k][f])
    losses = changes["requests"]["lost"]
    blocked = {"lost_" + k for k in diff.HITS if losses.get(k)}
    blocked.update("new_control_" + f.removeprefix("control_") for f in increases)
    risk = {f for marks, _ in b.values() for f in marks if f in RISKS}
    blocked.update("risk_" + k for k in risk)
    return changes, dict(increases), sorted(blocked)


def _condition(cases, groups, native, columns, profiles, receipts, arm, initial, mode):
    filename = f"{initial}-{arm}-{mode}.jsonl"
    evidence = {
        p: _observe(
            cases,
            native,
            columns[p],
            profiles[p][arm],
            receipts[p][filename],
            initial,
            proof.MODES[mode],
        )
        for p in PROFILES
    }
    result = {
        p: {g: _total(keys, column) for g, keys in groups.items()}
        for p, (column, _) in evidence.items()
    }
    paired, increases, blockers = {}, {}, {}
    for p in CANDIDATES:
        paired[p], increases[p], blockers[p] = _paired(
            groups, evidence["neutral"], evidence[p]
        )
    return dict(
        profiles=result,
        vs_neutral=paired,
        increased_control_slots=increases,
        blockers=blockers,
    )


def _summarize(suite, cases, events, profiles, receipts):
    require(
        len(PROFILES) == 3
        and set(PROFILES) == {"neutral", *CANDIDATES}
        and ARMS == ("cur", "h90"),
        "ac7_protocol",
    )
    groups = _groups(suite, cases)
    inputs = _inputs(suite, cases, events, profiles, receipts)
    arms = {}
    blocked = {p: set() for p in CANDIDATES}
    for arm, (native, columns) in inputs.items():
        states = {}
        for initial in tr.INITIALS:
            modes = states[initial] = {}
            for mode in proof.MODES:
                cell = modes[mode] = _condition(
                    cases,
                    groups,
                    native,
                    columns,
                    profiles,
                    receipts,
                    arm,
                    initial,
                    mode,
                )
                for p, reasons in cell["blockers"].items():
                    blocked[p].update(reasons)
        arms[arm] = dict(publications=len(columns["neutral"]), states=states)
    arm, initial, mode = PRIMARY
    main = arms[arm]["states"][initial][mode]["profiles"]
    hits = {p: main[p]["off_literal"]["waves"]["first_full_hit"] for p in PROFILES}
    for p in blocked:
        if hits[p] <= hits["neutral"]:
            blocked[p].add("no_primary_literal_gain")
    return dict(
        schema="ac7-effects-v1",
        suite=suite,
        synthetic_only=True,
        production_authorized_by_report=False,
        n=len(cases),
        intervals=ac5.SIZES[suite][2],
        arms=arms,
        primary=dict(
            arm=arm,
            initial=initial,
            mode=mode,
            n=len(groups["off_literal"]),
            off_literal_first_full_hit=hits,
        ),
        blockers={p: sorted(reasons) for p, reasons in blocked.items()},
    )


def summarize(suite: str, cases, events, profiles, receipts) -> dict:
    """Score authenticated synthetic evidence. No I/O, text or per-wave IDs in output."""
    try:
        return _summarize(suite, cases, events, profiles, receipts)
    except ma.ERRORS:
        raise Invalid("ac7_effects") from None
