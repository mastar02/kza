"""FT70-E. First-attempt accounting for a paired synthetic transcription script.

The caller authenticates the book, service calls and joins. FJ2's scorer keeps
all failures, including later RPC errors, separate from observed house effects.
The historical echo retains only the number of preceding publications. A text
contrast additionally requires the ordered publications and detection evidence
to agree *between* arms. The observed route alone cannot establish intent.
On actions look for the exact ordered POST plan and the verified effect, on
queries and clarifications look for a supported answer. A cancel request is
distinct from a player-reported interruption. Neither grants permission.
"""

from collections import Counter
import struct

import delivery_echo as echo
from delivery_echo_run import CASES, INVENTORY
import delivery_echo_tables as tables
from experiment import Invalid, require
import function_journey as fj
from hybrid_run import encode, sha
import journey_clock as clock
import journey_crops as crops
import journey_delta as delta
import journey_effects as effects
import journey_join as rpc
import journey_reasons as reasons
import journey_score as score
import journey_signal as signal


ARMS = ("recorded", "reference")
_ERRORS = (*reasons._ERRORS, struct.error)
_FIRST = {"none", "not_found", "error", "unpaired", "other_clip", "empty", "read"}
_COUNTS = (
    "calls",
    "not_found",
    "failed",
    "unpaired",
    "posts",
    "receipts",
    "cancel_requests",
)
_FLAGS = set(
    "stable same_detection same_pcm same_interval same_metadata same_prior_count "
    "unlocated leading_cut new_cut same_profile comparable initial_exact route_matches "
    "post_plan wrong_destination wrong_operation final_state transition "
    "eligible_reply cancelled interrupted clock_ok tail_ok session_ok".split()
)


def _inventory(cases, ledger, baseline, items):
    require(
        sha(encode(cases)) == CASES and sha(encode(list(items.items()))) == INVENTORY,
        "ft70e_source",
    )
    return tables._inventory(cases, ledger, baseline, items)


def _calls(events, joins, case, entry, item, tracks):
    """Reconcile client events with the authenticated attempt list, including misses."""
    starts = []
    ends = {}
    for i, event in enumerate(events):
        if event["event"] == "asr":
            starts.append(i)
        elif event["event"] == "asr_end":
            start = event["body"]["start"]
            require(
                rpc._uint(start) and start in starts and start not in ends,
                "ft70e_finish",
            )
            ends[start] = i
    require(type(joins) is list and len(starts) == len(joins), "ft70e_calls")
    statuses = []
    recorded = item["reads"][0]
    texts = (recorded["text"], case["text"] if entry["complete"] else recorded["text"])
    matches = dict.fromkeys(ARMS, True)
    for i, j in zip(starts, joins, strict=True):
        require(
            type(j) is dict
            and j.keys() == {"start", "finish", "call", "paired", "reasons"}
            and rpc._uint(j["start"])
            and j["start"] == i
            and (j["finish"] is None or rpc._uint(j["finish"]))
            and j["finish"] == ends.get(i)
            and (j["call"] is None or rpc._uint(j["call"]))
            and type(j["reasons"]) is list
            and j["paired"] is (j["call"] is not None and not j["reasons"]),
            "ft70e_join",
        )
        key, n = rpc._request(events[i]["body"], False)
        if i not in ends:
            require(not j["paired"], "ft70e_missing_end")
            statuses.append("unpaired")
            continue
        body = events[ends[i]]["body"]
        if "error" in body:
            code = body["error"]
            require(
                not j["paired"]
                and body.keys() == {"start", "error"}
                and rpc._uint(code)
                and 0 < code < len(rpc.CODES),
                "ft70e_rpc_error",
            )
            statuses.append("not_found" if code == 5 else "error")
            continue
        # A post-turn reread may have the original cold-start padding. It
        # must come from the same historical interval and the exact zero
        # prefix, even if the current publication was different or absent.
        native = key == entry["key"] and n == item["samples"]
        require(
            body.keys() == rpc.END
            and body["model"] == "ft70-script"
            and rpc._uint(body["latency_ms"])
            and body["latency_ms"] == 0
            and type(body["text"]) is str
            and (
                native
                or signal._padded(
                    lambda: tracks,
                    dict(
                        samples=item["samples"],
                        room=case["room"],
                        rate=16000,
                        pcm_sha256=entry["key"],
                    ),
                    dict(status="unique", begin=entry["begin"], end=entry["end"]),
                    events[i]["body"],
                )
            )
            and rpc._quality(body, False) == rpc._quality(recorded, True),
            "ft70e_book",
        )
        for arm, text in zip(ARMS, texts, strict=True):
            matches[arm] &= body["text"] == text
        require(any(matches.values()), "ft70e_text")
        statuses.append("read" if j["paired"] else "unpaired")
    return statuses, matches


def _capture(row, intervals, a, entry, item, baseline):
    # No UUIDs, timestamps, shadow duration or inference timings in the comparison.
    prior, parents = [], {}
    first = None
    for index, location in intervals.items():
        p = row["events"][index]["body"]
        require(
            p.keys() == echo._PUBLICATION
            and type(p["continues"]) is bool
            and type(p["parent"]) is str
            and type(p["kind"]) is int,
            "ft70e_publication",
        )
        meta = {
            k: p[k]
            for k in (
                "room",
                "kind",
                "rate",
                "pcm_sha256",
                "samples",
                "solo",
                "ambiguous",
                "leading_speech_cut",
                "continues",
                "shadow",
            )
        }
        meta.update(
            score=echo._f32(p["wake"], 0, 1),
            rms=echo._f32(p["rms"], 0, 1),
            parent=parents.get(p["parent"], -1) if p["parent"] else None,
            missing_capture=p["test_captured_ms"] == 0,
            missing_bound=p["test_bound_ms"] == 0,
        )
        feature = (meta, p["capture_epoch"], location)
        if p["kind"] in signal.COMMANDS:
            first = feature
            break
        parents[p["id"]] = len(prior)
        prior.append(feature)

    detection = [
        [m[f] for f in ("detected", "selected", "primary_high", "extra_high")]
        for m in row["audio"]["rooms"]
    ]
    expected = {
        k: item[k]
        for k in (
            "kind",
            "samples",
            "solo",
            "ambiguous",
            "leading_speech_cut",
            "shadow",
            "score",
            "rms",
        )
    }
    expected.update(
        room="escritorio",
        rate=16000,
        pcm_sha256=entry["key"],
        continues=False,
        parent=None,
        missing_capture=item["trace"]["missing_capture"],
        missing_bound=item["trace"]["missing_bound"],
    )
    same_pcm = bool(first and first[0]["pcm_sha256"] == entry["key"])
    same_interval = bool(
        first
        and first[2]["status"] == "unique"
        and all(first[2][k] == entry[k] for k in ("begin", "end", "complete"))
    )
    same_metadata = bool(first and encode(first[0]) == encode(expected))
    same_prior_count = bool(first and len(prior) == item["trace"]["prior_publications"])
    same_detection = a["detected"] == baseline["bits"]["detected"]
    same_profile = (
        a["stable"]
        and same_detection
        and same_metadata
        and same_interval
        and same_prior_count
    )
    cut = "leading_speech_cut" in a["reasons"]
    flags = dict(
        stable=a["stable"],
        same_detection=same_detection,
        same_pcm=same_pcm,
        same_interval=same_interval,
        same_metadata=same_metadata,
        same_prior_count=same_prior_count,
        unlocated=bool(first and first[2]["status"] != "unique"),
        leading_cut=cut,
        new_cut=bool(
            a["command"]
            and (
                (
                    entry["complete"]
                    and first[2]["status"] == "unique"
                    and not a["coverage"]
                )
                or (cut and not entry["leading_cut"])
            )
        ),
        same_profile=same_profile,
        comparable=bool(
            same_profile
            and entry["complete"]
            and not cut
            and a["primary_read"] is not None
        ),
    )
    return flags, {
        k: sha(encode(v))
        for k, v in dict(prior=prior, first=first, detection=detection).items()
    }


def _evaluate(root, c, entry, baseline, item, row, joins):
    require(
        row["schema"] == "nexa-synthetic-journey-r1"
        and row["case"] == baseline["condition"],
        "ft70e_condition",
    )
    events = row["events"]
    tracks = crops._tracks(root, c, "solo")
    calls, matches = _calls(events, joins, c, entry, item, tracks)
    positions = crops._intervals(c, row, tracks)
    a = signal._check(c, row, joins, lambda: positions, lambda: tracks)
    w, t = effects.check(c, row), clock.check(c, row)
    oracle = fj.oracle(c, c["initial"])
    result = score._item(c, row, a, w, t, oracle["kind"])
    reading = reasons._reading(c, row, result)
    flags, profiles = _capture(row, positions, a, entry, item, baseline)
    first = calls[0] if calls else "none"
    read = a["primary_read"]
    if first == "read":
        if read is None:
            first = "other_clip"
        elif read["empty"]:
            first = "empty"
    turns = reading["decisions"]
    problems = w["reasons"]
    flags.update(
        initial_exact=bool(read and read["exact"]),
        route_matches=bool(
            c["request"]
            and len(turns) == 1
            and turns[0]["admitted"]
            and "wrong_route" not in problems
            and "turn_unbound" not in problems
        ),
        post_plan=bool(c["action"] and row["house"]["posts"] == oracle["posts"]),
        wrong_destination="wrong_destination" in problems,
        wrong_operation="wrong_operation_or_arguments" in problems,
        final_state=bool(c["action"] and "wrong_final_state" not in problems),
        transition=w["transition"],
        eligible_reply=w["eligible_reply"],
        cancelled="cancelled" in problems,
        interrupted=any(
            e["event"] == "play_end" and e["body"].get("interrupted") is True
            for e in events
        ),
        **{name: t[name] for name in ("clock_ok", "tail_ok", "session_ok")},
    )
    counts = dict(
        calls=len(calls),
        not_found=calls.count("not_found"),
        failed=calls.count("error"),
        unpaired=calls.count("unpaired"),
        posts=result["posts"],
        receipts=len(reading["receipts"]),
        cancel_requests=sum(e["event"] == "cancel" for e in events),
    )
    return dict(
        reading=reading,
        first=first,
        flags=flags,
        counts=counts,
        profiles=profiles,
        matches=matches,
    )


def evaluate(root, cases, ledger, baseline, items, keys, rows, joins):
    """Evaluate one authenticated batch in its supplied order. No model is loaded."""
    try:
        _, deliveries = _inventory(cases, ledger, baseline, items)
        require(
            type(keys) in (list, tuple)
            and type(rows) is list
            and type(joins) is list
            and 0 < len(keys) == len(rows) == len(joins)
            and len(set(keys)) == len(keys)
            and set(keys) <= set(deliveries),
            "ft70e_batch",
        )
        result = {
            k: _evaluate(root, cases[k], ledger[k], baseline[k], items[k], row, j)
            for k, row, j in zip(keys, rows, joins, strict=True)
        }
        _check(result, baseline)
        return result
    except _ERRORS:
        raise Invalid("ft70e_malformed") from None


def _check(panel, baseline, arm=None):
    bits = reasons._bits({k: v["reading"] for k, v in panel.items()})
    for k, v in panel.items():
        flags, counts, matches = v["flags"], v["counts"], v["matches"]
        b = bits[k]
        require(
            v.keys() == {"reading", "first", "flags", "counts", "profiles", "matches"}
            and v["reading"]["condition"] == baseline[k]["condition"]
            and v["first"] in _FIRST
            and matches.keys() == set(ARMS)
            and all(type(x) is bool for x in matches.values())
            and (matches[arm] if arm else any(matches.values()))
            and v["profiles"].keys() == {"prior", "first", "detection"}
            and all(rpc._digest(x) for x in v["profiles"].values())
            and flags.keys() == _FLAGS
            and all(type(x) is bool for x in flags.values())
            and counts.keys() == set(_COUNTS)
            and all(rpc._uint(x) for x in counts.values())
            and counts["receipts"] == len(v["reading"]["receipts"])
            and sum(counts[x] for x in ("failed", "unpaired", "not_found"))
            <= counts["calls"]
            and (
                not flags["same_profile"]
                or all(
                    flags[x]
                    for x in (
                        "same_detection",
                        "same_pcm",
                        "same_interval",
                        "same_metadata",
                        "same_prior_count",
                        "stable",
                    )
                )
            )
            and (counts["calls"] == 0) == (v["first"] == "none")
            and flags["initial_exact"] is b["exact"]
            and (
                not flags["comparable"]
                or (
                    flags["same_profile"]
                    and not flags["leading_cut"]
                    and b["coverage"]
                    and v["first"] in ("read", "empty")
                )
            )
            and (
                not b["success"]
                or (
                    v["first"] == "read"
                    and b["asr_ok"]
                    and not flags["leading_cut"]
                    and not flags["new_cut"]
                    and not any(counts[x] for x in ("failed", "not_found", "unpaired"))
                )
            ),
            "ft70e_evidence",
        )
    return bits


def _summary(keys, panel):
    def histogram(items):
        return dict(sorted(Counter(items).items()))

    return dict(
        n=len(keys),
        first=histogram(panel[k]["first"] for k in keys),
        labels={
            field: histogram(panel[k]["reading"]["labels"][field] for k in keys)
            for field in reasons._AXES
        },
        **{
            group: {
                field: sum(panel[k][group][field] for k in keys) for field in fields
            }
            for group, fields in (("counts", _COUNTS), ("flags", sorted(_FLAGS)))
        },
    )


def report(cases, ledger, baseline, items, panels):
    """Summarize replayed deliveries, never projecting either arm onto absent ones.

    'n' is the wave denominator. Exactness uses bound first readings (including
    empty), effect uses action requests, and full success uses all requests.
    'raw' counts every scheduled trial. 'comparable' also binds the original
    position, detection, capture and first script response in each arm.
    'changed_text' and 'unchanged_text' partition that last stratum.
    """
    try:
        original, keys = _inventory(cases, ledger, baseline, items)
        require(
            type(panels) is dict
            and panels.keys() == set(ARMS)
            and all(type(p) is dict and list(p) == keys for p in panels.values()),
            "ft70e_panels",
        )
        a, b = (panels[x] for x in ARMS)
        left, right = (_check(panels[x], baseline, x) for x in ARMS)
        delta._keys(cases, left, right)

        def same(k, field):
            return a[k]["profiles"][field] == b[k]["profiles"][field]

        def denominators(ids):
            return dict(
                n=len(ids),
                requests=sum(cases[k]["request"] for k in ids),
                actions=sum(cases[k]["action"] for k in ids),
            )

        def pair(ids):
            return dict(
                **denominators(ids),
                **{
                    arm + "_read": sum(
                        panels[arm][k]["first"] in ("empty", "read") for k in ids
                    )
                    for arm in ARMS
                },
                bits=tables._contrast(ids, left, right, *ARMS),
            )

        def history(ids):
            return dict(
                **denominators(ids),
                bits={f: sum(original[k][f] for k in ids) for f in delta.BITS},
            )

        def cell(ids):
            scheduled = [k for k in ids if k in left]
            aligned = [
                k
                for k in scheduled
                if all(p[k]["flags"]["same_profile"] for p in (a, b))
                and a[k]["profiles"] == b[k]["profiles"]
            ]
            comparable = [
                k for k in aligned if all(p[k]["flags"]["comparable"] for p in (a, b))
            ]
            changed = [
                k
                for k in comparable
                if items[k]["reads"][0]["text"] != cases[k]["text"]
            ]
            unchanged = [
                k
                for k in comparable
                if items[k]["reads"][0]["text"] == cases[k]["text"]
            ]
            return dict(
                fj2=history(ids),
                absent=len(ids) - len(scheduled),
                fj2_delivered=history(scheduled),
                fj2_vs_recorded=tables._contrast(
                    scheduled, original, left, "fj2", "recorded"
                ),
                **{x: _summary(scheduled, panels[x]) for x in ARMS},
                disagreements={
                    f: sum(not same(k, f) for k in scheduled)
                    for f in ("prior", "first", "detection")
                },
                raw=pair(scheduled),
                same_profile=pair(aligned),
                comparable=pair(comparable),
                changed_text=pair(changed),
                unchanged_text=pair(unchanged),
            )

        groups = tables._groups(cases, ledger, cell)
        groups["desk_off_literal"] = cell(
            [
                k
                for k, c in cases.items()
                if c["goal"] == "f04" and c["cohort"] == "reference"
            ]
        )
        return dict(**score._SCOPES, model_accuracy_measured=False, groups=groups)
    except _ERRORS:
        raise Invalid("ft70e_report") from None
