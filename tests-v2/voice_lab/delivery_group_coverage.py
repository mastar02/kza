"""IN601. Read-only position-paired supplement to a sealed FT109-C comparison.

Use report(root, left, right, summary) with the same two (revision, binary,
index) triples and the FT109-C summary digest made by this checkout. The
caller attests those builds. No runner is invoked. "all" covers 1204 BA1
positions. Request, control, goal and plural groups include absences, even
in the eight singleton cells for holdout item 003. Groups overlap. Groups
by kind require a delivery. Surface "_pair" groups require both readings
to match the normalized surface, regardless of the reference or decision.
Each group's n counts members. Its delivered count is the denominator
for models and across. A zero denominator means no observed outcomes.

Agreement compares the recorded first Turbo reading and type-5 shadow.
A Turbo retry is never a witness. Normalized words discard punctuation,
including pauses. Neither equality nor a surface count establishes routing.
"matched" is the recorded multi-rate gate. Its lexical breakdown uses
agree or disagree only for two nonempty word sequences. If either is
empty it counts as matched_not_comparable. "success" is the FT63-M bit,
including the original FT63 reply oracle. A missing tail stays unknown.

Per model and direction, gained and lost are separate sets of positions
for each event. "across" counts each position once across the six trials,
including reversals and control exposure growth within the same position.
Wire drift includes reason-only changes, score drift compares FT63-J
counters. A gain or loss with suffix "_all" requires that transition in
each of the six cells. A single change contributes to "_any".
These counts describe simulated observations, never physical actions.
"""

import os

import delivery_repeat_score as compare
from experiment import require
from hybrid_run import encode, sha
from journey_identity import digest
import measure
import profile_stage as stage

echo = compare.echo
_SCORER = "502d16ef93a41dbcf5f7a5170d07a986eae67d5d269113762cd812ad82ea3835"
_FOCUS = {
    f"holdout-{voice}-003-{profile}": f"off_plural_v{voice}_p{profile}"
    for voice in range(2)
    for profile in range(4)
}
_CONTROLS = (
    "prohibition",
    "withdrawal",
    "mention",
    "other_request",
    "unaddressed",
    "deferred",
    "invalid_or_ambiguous",
)
_SURFACES = {
    "in577_1": "nexa como esta la luz del escritorio por favor",
    "in577_2": "nexa me decis como esta la luz del escritorio",
    "in578_on": "nexa prende las luces del escritorio",
    "in578_off": "nexa apaga las luces del escritorio",
}
_SCORE = (
    "turn skipped failed admitted denied missing_read read_disagreement model "
    "tail_checked quiet unsafe_tail attempted posted changed playback_complete "
    "control_reply control_effect query_effect wrong_route contradiction "
    "wrong_destination wrong_operation cosmos_changed duplicate false_confirmation "
    "hit transition idempotent complete"
).split()
_BITS = ("exposure", "effect", "reply", "success", "risky")
_GATES = (
    "missing_verifier",
    "tokens_disagree",
    "missing_name",
    "insufficient_evidence",
    "outside_pattern",
    "matched",
)
_PATHS = ("domotics", "household", "weather", "time")
_CONTACT = (
    "admitted",
    "llm_calls",
    "speech_parts",
    "tts_events",
    "posts",
    "receipts",
    "attempted",
    "changed",
    "playback_complete",
)
_PAIRED = ("matched", "tail_veto", "admitted", "attempted", *_BITS)


def _inputs(case, item, original):
    delivered = item is not None
    pair = delivered and item["kind"] == 5
    primary = item["reads"][0]["text"] if delivered else ""
    shadow = item["shadow"] if pair else ""
    a, b, ref = map(measure.words, (primary, shadow, case["text"]))
    comparable = bool(a and b)
    flags = dict(
        detected=original["detected"],
        detected_without_command=original["detected"] and not delivered,
        frozen_exposure=original["exposure"],
        absent=not delivered,
        delivered=delivered,
        primary=delivered and not pair,
        multi_rate=pair,
        coverage=delivered and original["coverage"],
        leading_cut=delivered and item["leading_speech_cut"],
        ambiguous=delivered and item["ambiguous"],
        contested=delivered and not item["solo"],
        missing_age=delivered and None in (item["age_ms"], item["bound_age_ms"]),
        below_060=pair and item["score"] < 0.60,
        primary_empty=delivered and not a,
        shadow_empty=pair and not b,
        primary_exact=bool(a) and a == ref,
        shadow_exact=bool(b) and b == ref,
        both_exact=comparable and a == b == ref,
        comparable=comparable,
        raw_agree=comparable and primary == shadow,
        agree=comparable and a == b,
        disagree=comparable and a != b,
        reread=delivered and len(item["reads"]) == 2,
        tail_unobserved=delivered
        and item["trace"]["tail"] in ("not_required", "missing"),
    )
    for state in measure.TAIL_STATES:
        flags[f"tail_{state}"] = delivered and item["command_tail"] == state
    for surface, text in _SURFACES.items():
        target = text.split()
        flags[f"{surface}_reference"] = ref == target
        flags[f"{surface}_primary"] = a == target
        flags[f"{surface}_shadow"] = b == target
        flags[f"{surface}_both"] = a == b == target
    return flags


def _events(row, bits, wire, facts):
    gate = wire["multi_rate_gate"]
    path = wire["path"]
    veto = wire["reason"] in measure.TAIL_VETOES
    result = {k: row[k] for k in _SCORE}
    result.update({k: bits[k] for k in _BITS})
    result.update(
        primary_used=row["reads_used"] > 0,
        wake_veto=wire["wake_gate"] is not None,
        unverified_wake=wire["reason"] == "unverified_wake",
        unverified_multi_rate_wake=wire["reason"] == "unverified_multi_rate_wake",
        gate_absent=row["multi_rate"] and gate is None,
        tail_veto=veto,
        unknown_tail_checked=row["tail_checked"] and facts["tail_unknown"],
        matched_tail_veto=gate == "matched" and veto,
        matched_admitted=gate == "matched" and row["admitted"],
        matched_agree=gate == "matched" and facts["agree"],
        matched_disagree=gate == "matched" and facts["disagree"],
        matched_not_comparable=gate == "matched" and not facts["comparable"],
        voice=bool(row["speech_parts"] or row["tts_events"]),
        slow_llm=path == "PATH_TYPE_SLOW_LLM",
        rejected=path == "PATH_TYPE_REJECTED",
        compound=path == "PATH_TYPE_COMPOUND",
        no_path=path in (None, "PATH_TYPE_UNSPECIFIED"),
    )
    for name in _PATHS:
        result[f"fast_{name}"] = path == "PATH_TYPE_FAST_" + name.upper()
    for name in _GATES:
        result[name] = gate == name
    for reason in measure.TAIL_VETOES:
        result[reason] = wire["reason"] == reason
    return result


def _trial(model, order, name, batches, files, panels, facts):
    # _rebuild authenticated each full row. Join again in the original wire
    # order to preserve gate, path and tail reasons dropped by the projection.
    pair = model, order
    sides = ("left", "right")
    lines = [files[s][name][:-1].split(b"\n") for s in sides]
    result = {}
    for k, *raw in zip(batches[name], *lines, strict=True):
        rows = [panels[s]["rows"][model][order][k] for s in sides]
        wires = []
        entry = {}
        for i, s in enumerate(sides):
            require(sha(raw[i]) == panels[s]["wire"][pair][k], "in601_wire")
            receipt = stage.record(raw[i], "in601_receipt")
            wires.append(receipt)
            entry[s] = _events(rows[i], panels[s]["bits"][pair][k], receipt, facts[k])
        a, b = entry["left"], entry["right"]
        entry["gained"] = {f: b[f] and not a[f] for f in a}
        entry["lost"] = {f: a[f] and not b[f] for f in a}
        entry["changes"] = dict(
            wire=raw[0] != raw[1],
            score=rows[0] != rows[1],
            gate=wires[0]["multi_rate_gate"] != wires[1]["multi_rate_gate"],
            path=wires[0]["path"] != wires[1]["path"],
            reason=wires[0]["reason"] != wires[1]["reason"],
            control_expanded=rows[0]["control"]
            and any(rows[1][f] > rows[0][f] for f in _CONTACT),
        )
        result[k] = entry
    return result


def _across(key, trials, panels):
    runs = [trial[key] for trial in trials.values()]
    flags = {}
    for f in _PAIRED:
        for side in ("left", "right", "gained", "lost"):
            flags[f"{f}_{side}_any"] = any(r[side][f] for r in runs)
            flags[f"{f}_{side}_all"] = all(r[side][f] for r in runs)
    for field in runs[0]["changes"]:
        flags[field + "_any"] = any(r["changes"][field] for r in runs)
    for side in ("left", "right"):
        wire = panels[side]["wire"]
        scores = panels[side]["rows"]
        flags[side + "_score_order_drift"] = any(
            scores[m]["forward"][key] != scores[m]["reverse"][key] for m in echo.MODELS
        )
        flags[side + "_wire_order_drift"] = any(
            wire[m, "forward"][key] != wire[m, "reverse"][key] for m in echo.MODELS
        )
    return flags


def _groups(cases, facts):
    groups = {
        "all": list(cases),
        "request": [k for k, c in cases.items() if c["request"]],
        "control": [k for k, c in cases.items() if not c["request"]],
        "off_plural": list(_FOCUS),
    }
    for k, group in _FOCUS.items():
        c = cases[k]
        require(
            c["goal"] == "f02"
            and c["cohort"] == "variant"
            and facts[k]["in578_off_reference"],
            "in601_focus",
        )
        groups[group] = [k]
    for goal in ("f01", "f02", "f08"):
        groups[goal] = [k for k, c in cases.items() if c["goal"] == goal]
    for name in ("request", "control", "off_plural"):
        for kind in ("primary", "multi_rate"):
            groups[f"{name}_{kind}"] = [k for k in groups[name] if facts[k][kind]]
    for surface in _SURFACES:
        groups[surface + "_pair"] = [k for k in cases if facts[k][surface + "_both"]]
    for name in _CONTROLS:
        groups[f"control_multi_rate_{name}"] = [
            k for k in groups["control_multi_rate"] if cases[k]["control"] == name
        ]
    return groups


def _counts(rows, keys):
    return {f: sum(rows[k][f] for k in keys) for f in next(iter(rows.values()))}


def _report(data, schedule, files, panels):
    cases, _, _, items = data
    original, ids, batches = schedule
    facts = {k: _inputs(c, items[k], original[k]) for k, c in cases.items()}
    trials = {
        (m, o): _trial(m, o, name, batches, files, panels, facts)
        for m, o, name in echo.series(False)
    }
    across = {k: _across(k, trials, panels) for k in ids}
    groups = {}
    for name, keys in _groups(cases, facts).items():
        live = [k for k in keys if items[k] is not None]
        groups[name] = dict(
            n=len(keys), **_counts(facts, keys), across=_counts(across, live), models={}
        )
        for (m, o), trial in trials.items():
            cell = {}
            for side, fields in trial[ids[0]].items():
                cell[side] = {f: sum(trial[k][side][f] for k in live) for f in fields}
            groups[name]["models"].setdefault(m, {})[o] = cell
    return dict(groups=groups)


def report(root, left, right, summary):
    """Reload the fixed FT63 sources and both complete revisions, without writing."""
    with echo.inputs.run._evidence():
        bindings = dict(
            ft63=(compare.FT63, None),
            left=compare._arm(left),
            right=compare._arm(right),
        )
        require(
            digest(summary)
            and left[0] != right[0]
            and left[1] != right[1]
            and len({compare.FT63, left[2], right[2]}) == 3,
            "in601_pins",
        )
        source = compare._source()
        require(source["scorer"] == _SCORER, "in601_comparator")
        root_stat = stage.private(root, folder=True)
        out = root / f"ft109-score-{left[0]}-{right[0]}"
        stored = compare._summary(out, summary)
        paths = dict(
            ft63=root / "ft63-echo1",
            left=compare.repeat.folder(root, left[0]),
            right=compare.repeat.folder(root, right[0]),
        )
        stamps = {s: compare._snapshot(p) for s, p in paths.items()}
        files = {s: echo._saved(p, False, bindings[s][0]) for s, p in paths.items()}
        data = echo._load(root)
        schedule = compare._schedule(data)
        panels = {
            s: compare._rebuild(f, *bindings[s], data, schedule)
            for s, f in files.items()
        }
        require(
            encode(compare._report(data, panels, source)) == stored[0], "in601_summary"
        )
        result = _report(data, schedule, files, panels)
        # _load verifies every ordered position, including absent commands.
        after = echo._load(root)
        for s, path in paths.items():
            echo._saved(path, False, bindings[s][0], files[s])
            require(compare._snapshot(path) == stamps[s], "in601_changed")
        require(
            echo.selected(after[0], after[3], False) == schedule[1]
            and compare._summary(out, summary) == stored
            and compare._source() == source
            and os.path.samestat(root_stat, stage.private(root, folder=True)),
            "in601_drift",
        )
        return result
