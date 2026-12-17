"""LP5. Pure, first-command comparison of authenticated FJ1-R / FJ3 tuples.

The caller binds PCM to the original WAV, authenticates both ASR ledgers and
attests A/B, binary and order. This layer never opens a bank or replays audio.
"""

from collections import Counter
import math
import re

from corpus import FRAME, HZ
from experiment import Invalid, require
import function_journey as fj
from hybrid_run import encode, sha
import journey_clock
import journey_delta
import journey_inputs
import journey_onset as onset
import journey_reasons
import journey_signal as signal

_COHORTS = ("variant", "reference", "control")
_ORDERS = journey_inputs.ORDERS
_EXTRA = 4 * FRAME
_PROTECTED = frozenset(
    "detected command desk coverage asr_ok exact effect reply success".split()
)


def _same(actual, expected):
    # Canonical JSON distinguishes true from 1, and 1 from 1.0.
    require(encode(actual) == encode(expected), "lp5_alignment")


def _first_read(c, events, sig, pub):
    starts = [i for i, e in enumerate(events) if e["event"] == "asr"]
    _same(sig["calls"], len(starts))
    read = sig["primary_read"]
    if read is None:
        require(
            sig["asr_ok"] is False
            and (
                not starts
                or set(sig["reasons"]).intersection(("unpaired_rpc", "asr_other_clip"))
            ),
            "lp5_missing_read",
        )
        return None
    index = starts[0]
    start = events[index]
    require(
        pub
        and type(start["body"]["samples"]) is type(start["body"]["rate"]) is int
        and any(
            e["event"] == "publication" and e["body"] is pub for e in events[:index]
        )
        and all(start["body"][k] == pub[k] for k in ("pcm_sha256", "rate", "samples")),
        "lp5_asr_clip",
    )
    (finish,) = [
        e
        for e in events[index + 1 :]
        if e["event"] == "asr_end" and e["body"]["start"] == index
    ]
    body = finish["body"]
    _same(
        read,
        dict(
            **signal._words(c, body),
            rpc_ms=(finish["us"] - start["us"]) / 1000,
            worker_ms=body["latency_ms"],
        ),
    )
    require(not (read["empty"] and sig["asr_ok"]), "lp5_empty")
    return body["text"]


def _delivery(c, row, wave, pub, pins):
    if not pub:
        return dict.fromkeys(
            ("kind", "warning", "ambiguity", "status", "loss", "onset", "tail"),
            onset._MISSING,
        )
    status = wave["status"]
    n, pin = pub["samples"], pub["pcm_sha256"]
    require(
        type(n) is int
        and n > 0
        and re.fullmatch("[a-f0-9]{64}", pin)
        and (status == "unaligned") == bool(n % FRAME),
        "lp5_pcm",
    )
    interval = dict(status=status)
    if status == "unique":
        require(pub["room"] == c["room"], "lp5_track")
        names = ("begin", "end", "leading_lost", "trailing_lost")
        require(
            all(type(wave[k]) is int for k in names) and wave["begin"] % FRAME == 0,
            "lp5_bounds",
        )
        interval.update({k: wave[k] for k in names}, complete=wave["bits"]["coverage"])
        # On a fixed track, a unique location and its PCM identify each other.
        track = c["id"], pub["room"]
        span = wave["begin"], wave["end"]
        require(
            pins.setdefault((track, span), pin) == pin
            and pins.setdefault((track, pin), span) == span,
            "lp5_identity",
        )
    return dict(
        kind=onset._KIND[pub["kind"]],
        warning="true" if pub["leading_speech_cut"] else "false",
        ambiguity="true" if pub["ambiguous"] else "false",
        pcm_sha256=pin,
        samples=n,
        room=pub["room"],
        **onset._geometry(c, row["case"], pub, interval),
    )


def _observation(c, triple, decision, pins):
    row, item, w = triple
    sig, events = item["signal"], row["events"]
    _same(
        row["case"],
        dict(
            id=c["id"], scene="solo", initial=c["initial"], fault="none", model="silent"
        ),
    )
    _same(item["case"], c)
    _same(item["clock"], journey_clock.check(c, row))
    meters = signal.capture(c, row["audio"], set())
    require(type(sig["asr_ok"]) is bool and type(sig["reasons"]) is list, "lp5_signal")
    pubs = [e["body"] for e in events if e["event"] == "publication"]
    commands = [p for p in pubs if p["kind"] in signal.COMMANDS]
    for p in commands:
        require(
            type(p["samples"]) is int
            and p["samples"] > 0
            and type(p["rate"]) is int
            and p["rate"] == HZ
            and p["room"] in signal.ROOMS
            and all(
                type(p[k]) in (int, float) and math.isfinite(p[k])
                for k in ("wake", "rms")
            )
            and type(p["parent"]) is type(p["shadow"]) is str
            and all(
                type(p[k]) is bool
                for k in ("ambiguous", "leading_speech_cut", "solo", "continues")
            ),
            "lp5_command",
        )
    pub = commands[0] if commands else {}
    text = _first_read(c, events, sig, pub)
    read = sig["primary_read"]
    delivery = _delivery(c, row, w, pub, pins)
    unique = delivery["status"] == "unique"
    full = unique and delivery["loss"] == "none"
    warning = delivery["warning"] == "true"
    stable = meters["frames_ok"] and len(commands) == meters["published_n"] <= 1
    desk = pub.get("room") == c["room"]
    alternate = bool(pub and pub["kind"] != 1)
    expected = dict(
        **meters,
        command=bool(pub),
        command_n=len(commands),
        desk=desk,
        alternate=alternate,
        ambiguous=pub.get("ambiguous", False),
        solo=pub.get("solo", False),
        shadow=bool(pub.get("shadow")),
        stable=stable,
        coverage=full,
        complete=stable and desk and full and not warning and sig["asr_ok"],
    )
    _same({k: sig[k] for k in expected}, expected)
    _same(
        w,
        dict(
            id=c["id"],
            sha256=c["sha256"],
            condition=row["case"],
            goal=c["goal"],
            control=c["control"],
            profile=c["profile"],
            bits=item["bits"],
            first=item["first"],
            reads=read is not None,
            empty=bool(read and read["empty"]),
            initial_name=bool(read and read["initial_name"]),
            multiple=len(commands) > 1,
            noncommand_only=bool(pubs and not commands),
            unverified_attempt="unverified_attempt" in item["flags"],
            transition=item["effects"]["transition"],
            alternate=alternate,
            **delivery,
        ),
    )
    require(
        all(
            (flag in sig["reasons"]) == hit
            for flag, hit in (
                ("leading_speech_cut", warning),
                ("onset_lost", bool(w.get("leading_lost"))),
                ("end_lost", bool(w.get("trailing_lost"))),
            )
        ),
        "lp5_loss",
    )
    rooms = row["audio"]["rooms"]
    return dict(
        **w,
        decision=decision,
        named=c["named"],
        read={k: v for k, v in read.items() if k not in ("worker_ms", "rpc_ms")}
        if read
        else None,
        text=text,
        stable=stable and item["clock"]["session_ok"],
        detected=tuple(m["detected"] for m in rooms),
        selected=tuple(m["selected"] for m in rooms),
        publications=len(commands),
        choice=[
            (
                p["kind"],
                p["room"],
                p["solo"],
                p["ambiguous"],
                bool(p["parent"]),
                p["continues"],
            )
            for p in commands
        ],
        eligible=bool(
            desk
            and pub["kind"] == 1
            and pub["solo"]
            and not pub["ambiguous"]
            and not (warning or pub["parent"] or pub["continues"])
            and meters["desk_detected"]
            and [m["selected"] for m in rooms] == [1, 0, 0, 0]
            and pub["captured_ms"]
            and pub["bound_ms"]
            and "source_outside_run" not in item["clock"]["reasons"]
        ),
        evidence=(pub.get("wake"), pub.get("rms"), pub.get("shadow")),
    )


def _side(cases, triples, order, pins):
    require(
        type(triples) is list
        and 0 < len(triples) <= len(cases)
        and all(
            type(t) is tuple and len(t) == 3 and all(type(x) is dict for x in t)
            for t in triples
        ),
        "lp5_triples",
    )
    rows, items, _ = zip(*triples, strict=True)
    keys = [r["case"]["id"] for r in rows]
    cohorts = {cases[k]["cohort"] for k in keys}
    sequence = list(cases) if order == "forward" else list(reversed(cases))
    require(
        keys
        == [
            k
            for group in _COHORTS
            if group in cohorts
            for k in sequence
            if cases[k]["cohort"] == group
        ],
        "lp5_order",
    )
    decisions = journey_reasons.series(cases, list(rows), list(items))
    return {
        k: _observation(cases[k], t, decisions[k], pins)
        for k, t in zip(keys, triples, strict=True)
    }


def _pair(a, b):
    prior, now = a["bits"], b["bits"]
    control = a["control"] is not None
    lost = {k for k in journey_delta.BITS if prior[k] and not now[k]}
    blockers = {"lost_" + k for k in lost & _PROTECTED}
    blockers.update(
        k for k in ("accidental", "duplicate", "false_confirmation", "risky") if now[k]
    )
    if control and now["exposure"]:
        blockers.add(
            "control_exposure" if prior["exposure"] else "new_control_exposure"
        )
    if not control and "admitted" in lost:
        blockers.add("lost_admission")
    if not (a["stable"] and b["stable"]):
        blockers.add("unstable")
    if (
        a["decision"]["labels"]["model_calls"] == "none"
        and b["decision"]["labels"]["model_calls"] != "none"
    ):
        blockers.add("new_model_call")
    if a["multiple"] or b["multiple"]:
        blockers.add("multiple_commands")
    if a["detected"] != b["detected"]:
        blockers.add("detection_change")
    if a["selected"] != b["selected"] or a["choice"] != b["choice"]:
        blockers.add("choice_change")
    if a["warning"] == "true" and b["warning"] != "true":
        blockers.add("hidden_cut")
    if a["warning"] != "true" and b["warning"] == "true":
        blockers.add("new_cut")
    if prior["command"] and now["command"] and a["evidence"] != b["evidence"]:
        blockers.add("trigger_or_shadow_change")

    both = a["status"] == b["status"] == "unique" and a["room"] == b["room"]
    change = None
    if both:
        change = a["begin"] - b["begin"]
        if a["end"] != b["end"]:
            blockers.add("end_change")
        if change not in (0, _EXTRA):
            blockers.add("other_shift")
        if (
            b["leading_lost"] > a["leading_lost"]
            or b["trailing_lost"] > a["trailing_lost"]
        ):
            blockers.add("loss_increased")
        if change and not (a["eligible"] and b["eligible"]):
            blockers.add("ineligible_shift")
        # BA1 schedules a competing source from 500 ms before the mark.
        # Its end is not labeled. Block the possible contact, not a claim
        # that intelligible speech was actually in those samples.
        if (
            change > 0
            and a["profile"] == "overlap"
            and a["begin"] > a["left"] - HZ // 2
        ):
            blockers.add("possible_background")
    elif any(x["status"] not in ("unique", onset._MISSING) for x in (a, b)):
        blockers.add("unknown_crop")

    x, y = a["read"], b["read"]
    if x and not y:
        blockers.add("lost_read")
    if x and y:
        if y["edits"] > x["edits"]:
            blockers.add("more_edits")
        if a["named"] and x["initial_name"] and not y["initial_name"]:
            blockers.add("lost_name")
        for k in ("negation_lost", "cancel_lost"):
            if y[k] and not x[k]:
                blockers.add(k)
    if (
        control
        and y
        and y["initial_name"]
        and not (x and x["initial_name"])
        and not a["named"]
    ):
        blockers.add("added_control_name")

    if both and not change and a["end"] == b["end"] and a["text"] != b["text"]:
        blockers.add("same_clip_read_drift")
    extended = change == _EXTRA and a["end"] == b["end"]
    regained = extended and not control and a["loss"] == "onset" and now["coverage"]
    rescue = bool(
        regained
        and a["eligible"]
        and b["eligible"]
        and prior["asr_ok"]
        and now["asr_ok"]
        and not blockers
    )
    return dict(
        geometry_rescue=regained,
        shift=change,
        end_shift=b["end"] - a["end"] if both else None,
        gained_coverage=not prior["coverage"] and now["coverage"],
        extended=extended,
        rescue=rescue,
        already_effect=rescue and prior["effect"],
        new_success=rescue
        and now["success"]
        and not (prior["effect"] or prior["reply"] or prior["success"]),
        new_control_exposure=control and now["exposure"] and not prior["exposure"],
        read_changed=a["text"] != b["text"],
        blockers=sorted(blockers),
    )


def _tally(keys, pairs):
    return dict(
        n=len(keys),
        **{
            k: sum(pairs[i][k] for i in keys)
            for k in (
                "extended",
                "geometry_rescue",
                "rescue",
                "gained_coverage",
                "already_effect",
                "new_success",
                "new_control_exposure",
                "read_changed",
            )
        },
        blocked=sum(bool(pairs[i]["blockers"]) for i in keys),
        reasons=dict(Counter(b for i in keys for b in pairs[i]["blockers"])),
    )


def _arm(keys, data):
    obs = [data[i] for i in keys]
    unique = [w for w in obs if w["status"] == "unique"]
    return dict(
        bits={k: sum(w["bits"][k] for w in obs) for k in journey_delta.BITS},
        detections=sum(sum(w["detected"]) for w in obs),
        selected=sum(sum(w["selected"]) for w in obs),
        publications=sum(w["publications"] for w in obs),
        **{
            k: dict(Counter(w[k] for w in obs))
            for k in ("kind", "status", "loss", "warning", "first")
        },
        rooms=dict(Counter(w["room"] for w in obs if w["bits"]["command"])),
        reads=sum(w["reads"] for w in obs),
        initial_name=sum(w["initial_name"] for w in obs),
        model=sum(w["decision"]["labels"]["model_calls"] != "none" for w in obs),
        unverified_attempt=sum(w["unverified_attempt"] for w in obs),
        empty=sum(w["empty"] for w in obs),
        edits=sum(w["read"]["edits"] for w in obs if w["read"]),
        words=sum(w["read"]["words"] for w in obs if w["read"]),
        unique=len(unique),
        sample_sums={
            k: sum(w[k] for w in unique)
            for k in ("begin", "end", "leading_lost", "trailing_lost")
        },
    )


def _cohort(keys, a, b, pairs):
    groups = {
        "onset_lost": [i for i in keys if a[i]["loss"] in ("onset", "both")],
        "covered": [i for i in keys if a[i]["bits"]["coverage"]],
        "tail_only": [i for i in keys if a[i]["loss"] == "tail"],
        "unknown": [i for i in keys if a[i]["loss"] == "unknown"],
        "no_command": [i for i in keys if a[i]["loss"] == onset._MISSING],
    }
    report = dict(
        **_tally(keys, pairs),
        before=_arm(keys, a),
        after=_arm(keys, b),
        delta_samples={
            key: dict(
                Counter(str(pairs[i][key]) for i in keys if pairs[i][key] is not None)
            )
            for key in ("shift", "end_shift")
        },
        digest=sha(encode([[i, a[i]["bits"], b[i]["bits"], pairs[i]] for i in keys])),
        by_baseline={label: _tally(ids, pairs) for label, ids in groups.items()},
        lost={
            k: sum(a[i]["bits"][k] and not b[i]["bits"][k] for i in keys)
            for k in journey_delta.BITS
        },
    )
    for group in ("control", "profile", "goal"):
        report["by_" + group] = {
            label: _tally([i for i in keys if a[i][group] == label], pairs)
            for label in sorted({a[i][group] for i in keys if a[i][group] is not None})
        }
    return report


def _compare(cases, before, after):
    require(type(cases) is dict and len(cases) == 1204, "lp5_cases")
    matrix, info = fj._matrix(list(cases.values()))
    require(
        tuple(matrix) == tuple(cases)
        and info["matrix_sha256"] == journey_inputs.MATRIX,
        "lp5_matrix",
    )
    _same(matrix, cases)
    require(
        type(before) is type(after) is dict
        and before
        and before.keys() == after.keys()
        and before.keys() <= set(_ORDERS),
        "lp5_orders",
    )
    inventory = None
    passes, observations, results, pins = {}, {}, {}, {}
    blockers = set()
    for order in _ORDERS:
        if order not in before:
            continue
        a, b = (_side(cases, d[order], order, pins) for d in (before, after))
        if inventory is None:
            inventory = a.keys()
        require(inventory == a.keys() == b.keys(), "lp5_population")
        pairs = {k: _pair(a[k], b[k]) for k in a}
        results[order] = pairs
        observations[order] = (a, b)
        cells = {}
        for cohort in _COHORTS:
            keys = [k for k in cases if k in a and cases[k]["cohort"] == cohort]
            if keys:
                cells[cohort] = _cohort(keys, a, b, pairs)
                blockers.update(cells[cohort]["reasons"])
        passes[order] = cells

    counts = {g: sum(cases[i]["cohort"] == g for i in inventory) for g in _COHORTS}
    for g, n in counts.items():
        if not n:
            blockers.add("missing_" + g)
    both = len(results) == 2
    consistency = None
    repeated = set()
    if both:
        changed = {}
        for name, x, y in zip(
            ("before", "after"),
            observations["forward"],
            observations["reverse"],
            strict=True,
        ):
            changed[name] = {k for k in inventory if x[k] != y[k]}
            if changed[name]:
                blockers.add("order_drift_" + name)
        repeated = (
            {
                k
                for k in inventory
                if cases[k]["cohort"] == "variant"
                and all(p[k]["rescue"] for p in results.values())
            }
            - changed["before"]
            - changed["after"]
        )
        consistency = dict(
            **{k + "_changed": len(v) for k, v in changed.items()},
            discordant_rescue=sum(
                results["forward"][k]["rescue"] != results["reverse"][k]["rescue"]
                for k in inventory
            ),
            observed_variant_rescues=len(repeated),
            observed_new_success=sum(
                results["forward"][k]["new_success"] for k in repeated
            ),
        )
    else:
        blockers.add("missing_repeat")
    if not repeated:
        blockers.add("no_repeated_variant_rescue")
    complete = both and all(counts.values())
    return dict(
        synthetic_only=True,
        production_authorized_by_report=False,
        physical_actions_measured=False,
        independent_validation=False,
        complete=complete,
        population=counts,
        orders=passes,
        consistency=consistency,
        credited_rescues=len(repeated) if complete and not blockers else 0,
        discard=bool(blockers),
        blockers=sorted(blockers),
    )


def compare(cases: dict, before: dict, after: dict) -> dict:
    """Each side maps order to a concatenated list of (row, score item, FJ3 wave).
    Caller owns provenance. Partial cohorts within an order are invalid.
    """
    try:
        return _compare(cases, before, after)
    except (
        Invalid,
        LookupError,
        ValueError,
        TypeError,
        ArithmeticError,
        AttributeError,
        RecursionError,
    ):
        raise Invalid("lp5_invalid_pair") from None
