"""FT60-E. Same-wave diagnostics for the first order and first voice interval.

Coordinates are exclusive sample boundaries on a shared 16 kHz source. The
native end is only the extent of its PCM. Neither the delivery time nor ASR,
admission or action latency follows from it. The first voice interval closes
after its retained end. Only then can it consume up to 24 *new* frames for
its own original FT58-V tail. An unclosed interval has no such observation.
Its later segments count as fragmentation only. No tail transfers to another
interval, reader, profile or delivery.

By_end means that all acoustic inputs for a comparison fit by the native PCM
end, not that either text was known then. Before/after intervals do not count
as paired opportunities. Even an overlap or identical transcript cannot
prove that two clips contain the same command. VAD hits indicate activity,
not a word, speaker or wake. History is the observed simulation on that wave,
never an outcome of a reader substitution. Orders are repeats, groups overlap.
The caller authenticates both archives, PCM, router and the ordered veto.align
output. Its Tail carries neither a PCM digest nor RMS. Use the very same
invocation, because indistinguishable timing alone cannot bind swapped rows.

Groups select named, router-accepted native light proposals except off_literal,
which keeps all six reference positions (zero-based BA1 order). Its comparison
covers the first interval even if the order was absent. Raw agreement is
per wave. Only overlap restricts both intervals to shared samples. Matched
means intersection / union >= 1/2. Positive head and tail_end mean additional
retained audio at each edge. Positive close_gap and tail_gap require later
samples, including the available portion of an unresolved tail. Warning counts
a comparable text disagreement or a continued first-interval tail once at the
earliest acoustic boundary. It does not imply permission to veto a delivery.
An activity pair means two VAD hits >= 0.5 within three frames. The tail uses
its own VAD and RMS rule. No leading-cut flag is not proof of intact speech.
"""

from collections import Counter

import delivery_projection as delivered
import delivery_replay as replay
import delivery_words
from experiment import Invalid, require
from hybrid_run import encode, sha
import journey_delta
import journey_reasons
import transfer_projection as pro
import transfer_proposals as typed
import transfer_timing as timing
import transfer_veto as veto
from voice_design_capture import BAD

F = timing.F


def _tail(seq, close, tail):
    if close is None:
        require(tail is None, "ft60e_unclosed")
        return
    n = min(veto.TAIL, len(seq) - close)
    require(
        type(tail) is veto.Tail
        and type(tail.closed_at) is type(tail.available) is int
        and tail.closed_at == close
        and tail.available == n
        and type(tail.original) is veto.Verdict,
        "ft60e_binding",
    )
    state, ticks, reason = tail.original
    require(
        type(ticks) is int and 0 <= ticks <= n and type(state) is type(reason) is str,
        "ft60e_verdict",
    )
    # RMS exists only upstream. Check necessary VAD and clock conditions here.
    end = close + ticks
    if state == "continued":
        valid = (
            ticks >= 1
            and reason == "adjacent"
            and all(f.vad >= veto.VAD for f in seq[end - 2 : end])
        )
    elif state == "quiet":
        valid = n == ticks == veto.TAIL and reason == "quiet"
    elif state == "unknown":
        valid = ticks == n and (
            reason == "eof"
            if n < veto.TAIL
            else reason == "digital_blank"
            or (reason == "final_voice" and seq[end - 1].vad >= veto.VAD)
        )
    else:
        valid = False
    require(valid, "ft60e_tail")


def _activity(seq, lo, hi):
    hits = [j for j in range(lo // F, hi // F) if seq[j].vad >= 0.5]
    return dict(frames=len(hits), pair=any(b - a <= 2 for a, b in zip(hits, hits[1:])))


def _clock(case, entry, seq, parts, event, tail):
    close = event.closed_at if event is not None else None
    _tail(seq, close, tail)
    exists = bool(parts)
    cut = parts[0] if exists else None
    stop = entry["end"] if entry else None

    def phase(point):
        if point is None or stop is None:
            return "unavailable"
        return "by_end" if point * F <= stop else "later"

    x = dict(
        intervals=len(parts),
        relation="no_delivery" if entry is None else "no_interval",
        mask=pro._mask(event),
        closure="absent"
        if not exists
        else "closed"
        if close is not None
        else "unclosed",
        tail=tail.original.state if tail else "missing",
        tail_reason=tail.original.reason if tail else "missing",
        close_phase=phase(close),
        tail_phase=phase(close + tail.original.frames if tail else None),
        before_native=_activity(seq, 0, entry["begin"]) if entry else None,
    )
    if not exists:
        return x
    a, b = cut["start"], cut["end"]
    x.update(
        start=a,
        end=b,
        onset=event.onset * F,
        open_at=event.open_at * F,
        covers=a <= case["onset"] and b >= case["end"],
        before_interval=_activity(seq, 0, a),
        closed_at=close * F if close is not None else None,
        tail_until=(close + tail.original.frames) * F if tail else None,
        pulse_at=event.pulse_at() * F if event.pulse_at() is not None else None,
    )
    if len(parts) > 1:
        # The second onset is not known at the start of its pre-roll.
        p = parts[1]
        _, opened = timing._trigger(seq, p["start"] // F, p["end"] // F)
        x["next_open_phase"] = phase(opened)
    if entry is None:
        return x
    left = entry["begin"]
    shared = min(stop, b) - max(left, a)
    x["relation"] = "overlap" if shared > 0 else "before" if b <= left else "after"
    if close is not None:
        x.update(close_gap=close * F - stop, tail_gap=x["tail_until"] - stop)
    if shared > 0:
        x.update(
            matched=2 * shared >= (b - a) + (stop - left) - shared,
            identical=cut["key"] == entry["key"],
            head=left - a,
            tail_end=b - stop,
            shared=shared,
            extra_prefix=_activity(seq, a, left),
            extra_suffix=_activity(seq, stop, b),
            open_by_start=event.open_at * F <= left,
            onset_before_start=event.onset * F < left,
        )
    return x


def _binding(
    cases,
    ledger,
    baseline,
    views,
    frames,
    tails,
    native,
    native_outcomes,
    readings,
    outcomes,
):
    rows, _ = delivery_words._bind(cases, ledger, views, native, readings)
    require(
        type(baseline) is dict
        and list(baseline) == list(cases)
        and sha(encode(ledger)) == replay.LEDGER
        and sha(encode(baseline)) == replay.offline.BASELINE,
        "ft60e_history",
    )
    bits = journey_reasons._bits(baseline)
    journey_delta._keys(cases, bits, bits)
    for k, entry in ledger.items():
        b = bits[k]
        require(
            b["command"] is (entry is not None)
            and (
                not entry
                or (
                    b["desk"]
                    and b["detected"]
                    and b["coverage"] is entry["complete"]
                    and b["ambiguous"] is entry["ambiguous"]
                )
            ),
            "ft60e_order",
        )
    raw = [[entry] if entry else [] for entry in ledger.values()]
    original = pro._views(rows, {"native": raw}, native, native_outcomes)["native"]
    proposed = pro._views(rows, views, readings, outcomes)
    require(
        all(
            native_outcomes[k] == outcomes[k]
            for k in native_outcomes.keys() & outcomes.keys()
        ),
        "ft60e_router",
    )
    evidence = timing.align(cases, views, frames)
    require(
        type(tails) is dict
        and tails.keys() == views.keys()
        and all(type(c) is list and len(c) == len(rows) for c in tails.values()),
        "ft60e_tails",
    )
    clocks = {
        profile: [
            _clock(*item)
            for item in zip(
                rows,
                ledger.values(),
                frames.values(),
                views[profile],
                evidence[profile],
                tails[profile],
                strict=True,
            )
        ]
        for profile in timing.PRESETS
    }
    return rows, original, proposed, clocks


def _facts(c, entry, a, b):
    def state(r):
        if r is None:
            return "absent"
        return "read" if isinstance(r, pro.Read) else r

    flags = delivered._arm(c, entry, [a])
    x = dict(
        native=state(a),
        interval=state(b),
        light="aligned_light" in flags,
        native_named="named" in flags,
        native_accepted="accepted" in flags,
        native_qualified="aligned_qualified" in flags,
    )
    if isinstance(b, pro.Read):
        aligned = b.row["named"] and b.row["accepted"]
        qualified = typed.qualified_match(c, b.row)
        x.update(
            named=b.row["named"],
            accepted=b.row["accepted"],
            proposal=b.row["proposal"],
            interval_light=aligned
            and b.row["proposal"]
            and b.row["intent"] in pro._CHANGES,
            strict=typed.match(c, b.row),
            qualified=qualified,
            aligned_qualified=aligned and qualified,
        )
        if isinstance(a, pro.Read):
            same = a.row["intent"] in pro._SPECIFIC and typed.same(a.row, b.row)
            x.update(
                same_typed=same,
                same_utf8=a.row["key"] == b.row["key"],
                same_aligned=same and aligned and "aligned" in flags,
                marker_restored=bool(a.lost - b.lost),
            )
    return x


def _summary(ids, clocks, facts, entries, baseline):
    def freq(values):
        return dict(Counter(values))

    cuts = [clocks[i] for i in ids]
    paired = [i for i in ids if clocks[i]["relation"] == "overlap"]
    overlap = [clocks[i] for i in paired]

    def phases(k, ids):
        return freq(clocks[i][k] for i in ids)

    def margins(k):
        seq = [x[k] for x in overlap if k in x]
        return dict(
            **timing._ms(seq),
            positive=sum(y > 0 for y in seq),
            extra_ms=sum(max(y, 0) for y in seq) // 16,
        )

    def activity(k):
        seq = [x[k] for x in cuts if x.get(k) is not None]
        return dict(
            waves=len(seq),
            with_hit=sum(x["frames"] > 0 for x in seq),
            with_pair=sum(x["pair"] for x in seq),
            frames=sum(x["frames"] for x in seq),
        )

    def present(k):
        return sum(bool(facts[i].get(k)) for i in ids)

    # Only compare the two *first* texts when the interval overlaps and
    # actually closed. No proposal can borrow this interval's tail.
    comparable = [
        i for i in paired if clocks[i]["closure"] == "closed" and facts[i]["light"]
    ]
    readable = [i for i in comparable if facts[i]["interval"] == "read"]
    changes = {i for i in readable if not facts[i]["same_aligned"]}
    continued = {i for i in comparable if clocks[i]["tail"] == "continued"}
    # If both happened, closure necessarily preceded the tail verdict.
    warning = {
        i: clocks[i]["close_phase" if i in changes else "tail_phase"]
        for i in changes | continued
    }
    return dict(
        n=len(ids),
        published=sum(entries[i] is not None for i in ids),
        native={
            k: sum(bool(entries[i] and entries[i][k]) for i in ids)
            for k in ("leading_cut", "ambiguous", "complete")
        },
        history=dict(
            **{
                k: sum(baseline[i]["bits"][k] for i in ids)
                for k in (
                    "admitted",
                    "attempted",
                    "effect",
                    "reply",
                    "success",
                    "exposure",
                    "accidental",
                    "risky",
                )
            },
            **{
                k: freq(baseline[i]["labels"][k] for i in ids)
                for k in (
                    "state_change",
                    "receipt",
                    "posts",
                    "admission",
                    "denial",
                    "tail",
                )
            },
        ),
        comparison=dict(
            native=freq(facts[i]["native"] for i in ids),
            interval=freq(facts[i]["interval"] for i in ids),
            **{
                k: present(k)
                for k in (
                    "light",
                    "native_qualified",
                    "named",
                    "accepted",
                    "proposal",
                    "interval_light",
                    "same_typed",
                    "same_aligned",
                    "same_utf8",
                    "marker_restored",
                    "strict",
                    "qualified",
                    "aligned_qualified",
                )
            },
            exposed_qualified=sum(
                bool(facts[i].get("aligned_qualified"))
                and clocks[i]["closure"] == "closed"
                for i in ids
            ),
            quiet_qualified=sum(
                bool(facts[i].get("aligned_qualified")) and clocks[i]["tail"] == "quiet"
                for i in ids
            ),
        ),
        first=dict(
            **{
                k: phases(k, ids)
                for k in (
                    "relation",
                    "mask",
                    "closure",
                    "tail",
                    "tail_reason",
                    "close_phase",
                    "tail_phase",
                )
            },
            more=sum(x["intervals"] > 1 for x in cuts),
            next_open=freq(
                x["next_open_phase"] for x in cuts if "next_open_phase" in x
            ),
            covers=sum(x.get("covers", False) for x in cuts),
            before_native=activity("before_native"),
            before_interval=activity("before_interval"),
        ),
        overlap=dict(
            n=len(overlap),
            **{
                k: sum(x[k] for x in overlap)
                for k in ("matched", "identical", "onset_before_start", "open_by_start")
            },
            **{k: activity(k) for k in ("extra_prefix", "extra_suffix")},
            **{
                k + "_ms": margins(k)
                for k in ("head", "tail_end", "shared", "close_gap", "tail_gap")
            },
            closed_light=len(comparable),
            readable_light=len(readable),
            same_aligned=sum(facts[i]["same_aligned"] for i in readable),
            same_utf8=sum(facts[i]["same_utf8"] for i in readable),
            changed=phases("close_phase", changes),
            marker_restored=phases(
                "close_phase", [i for i in readable if facts[i]["marker_restored"]]
            ),
            different_typed=phases(
                "close_phase", [i for i in changes if not facts[i]["same_typed"]]
            ),
            lost_gate=phases(
                "close_phase", [i for i in changes if facts[i]["same_typed"]]
            ),
            unreadable=phases(
                "close_phase", [i for i in comparable if i not in readable]
            ),
            continued=phases("tail_phase", continued),
            changed_and_continued=len(changes & continued),
            warning=freq(warning.values()),
            matched_warning=freq(
                phase for i, phase in warning.items() if clocks[i]["matched"]
            ),
            quiet=phases(
                "tail_phase", [i for i in comparable if clocks[i]["tail"] == "quiet"]
            ),
            unknown=phases(
                "tail_phase", [i for i in comparable if clocks[i]["tail"] == "unknown"]
            ),
        ),
    )


def _panel(rows, ledger, baseline, clocks, native, other):
    facts = [_facts(*item) for item in zip(rows, ledger, native, other, strict=True)]
    lights = [i for i, x in enumerate(facts) if x["light"]]
    requests = [i for i in lights if rows[i]["request"]]
    controls = [i for i in lights if not rows[i]["request"]]
    literal = [
        i
        for i, c in enumerate(rows)
        if c["goal"] == "f02" and c["cohort"] == "reference"
    ]
    groups = dict(
        light=lights,
        request=requests,
        control=controls,
        request_cut=[i for i in requests if ledger[i]["leading_cut"]],
        control_cut=[i for i in controls if ledger[i]["leading_cut"]],
        request_no_cut_flag=[i for i in requests if not ledger[i]["leading_cut"]],
        control_no_cut_flag=[i for i in controls if not ledger[i]["leading_cut"]],
        off_literal=literal,
    )
    return dict(
        groups={
            k: _summary(ids, clocks, facts, ledger, baseline)
            for k, ids in groups.items()
        },
        off_literal=[
            dict(
                position=i,
                observations=facts[i],
                clock=clocks[i],
                delivery={
                    k: ledger[i][k]
                    for k in ("begin", "end", "complete", "leading_cut", "ambiguous")
                }
                if ledger[i]
                else None,
            )
            for i in literal
        ],
    )


def report(
    cases,
    ledger,
    baseline,
    views,
    frames,
    tails,
    native,
    native_outcomes,
    readings,
    outcomes,
):
    """Use authenticated BA1 dictionaries only. No files, audio, text output or actions."""
    try:
        rows, original, proposed, clocks = _binding(
            cases,
            ledger,
            baseline,
            views,
            frames,
            tails,
            native,
            native_outcomes,
            readings,
            outcomes,
        )
        entries, history = list(ledger.values()), list(baseline.values())
        arms = {
            name: {
                side: {
                    profile: _panel(
                        rows,
                        entries,
                        history,
                        clocks[profile],
                        pair[i],
                        proposed[profile][name][i],
                    )
                    for profile in timing.PRESETS
                }
                for i, side in enumerate(("forward", "reverse"))
            }
            for name, pair in original.items()
        }
        return dict(
            schema="nexa-synthetic-ft60e-v1",
            synthetic_only=True,
            production_authorized_by_report=False,
            independent_validation=False,
            physical_actions_measured=False,
            repeats_are_independent=False,
            clock="source_samples_no_dispatch_time",
            hz=16000,
            ledger=replay.LEDGER,
            baseline=replay.offline.BASELINE,
            waves=len(rows),
            published=sum(e is not None for e in entries),
            arms=arms,
        )
    except BAD:
        raise Invalid("ft60e_input") from None
