"""QD9-P. Compare sealed QD7 columns for one simulated-house profile."""

from collections import Counter, defaultdict
from itertools import combinations
from string import ascii_lowercase

import corpus
import endpoint_report as endpoint
import endpoint_reserve_score as reserve
import measure
import pair_safety_inputs as inputs
import paired_brain_io as io
import paired_brain_score as action
import quiet_follow as bank
import rate_views
import word_context_score as word
from experiment import Invalid, require
from hybrid_run import encode, sha
from quiet_follow_score import geometry
from rebind_reads import same

CONTROL = ("negation", "quote", "cancel", "rival", "unnamed")
FRAME = bank.FRAME
FIELDS = "slot source gap arm expected split group".split()
RISKS = {
    "duplicate",
    "wrong_plan",
    "unconfirmed_effect",
    "unsafe_tail",
    "effect_incomplete",
    "unsupported_effect",
}


def _grid(cases):
    """Check the 204 triples in manifest order. Never group by WAV hash."""
    require(type(cases) is dict and len(cases) == bank.ROWS, "qd9_size")
    sections = defaultdict(list)
    cursor = iter(cases.items())
    sources = {}
    for slot in range(len(bank.STRATA)):
        anchor = None
        controls = iter(CONTROL)
        for i, source in enumerate((None, *bank.CLIPS)):
            expected = bank.CLIPS.get(source, "none")
            group, label, ref = "empty", "empty", ()
            split = "guard"
            if source:
                split, _, item, _ = source.split("-")
                text, intent = corpus.phrases(split)[int(item)]
                require(intent == expected, "qd9_reference")
                ref = word.words(text)
                group = "request" if expected != "none" else "control"
                label = expected if group == "request" else next(controls)
            for gap in bank.GAPS if source else (0,):
                trio = []
                for a, arm in enumerate(bank.ARMS):
                    key, c = next(cursor)
                    p, start, end = c["p"], c["onset"], c["end"]
                    if anchor is None:
                        anchor = p
                    require(
                        key == c["id"] == f"{split}-{70 + slot}-{i:03}-{3 * gap + a}"
                        and c["schema"] == "nexa-synthetic-v1"
                        and same(
                            [c[k] for k in FIELDS],
                            [slot, source, gap, arm, expected, split, group],
                        )
                        and type(p) is int
                        and p == anchor
                        and p >= 0
                        and type(c["samples"]) is int
                        and c["samples"] % FRAME == 0,
                        "qd9_grid",
                    )
                    if source:
                        require(
                            type(start) is type(end) is int
                            and start // FRAME == p + gap
                            and start < end <= c["samples"] - 66 * FRAME,
                            "qd9_interval",
                        )
                        marks = (c["source_sha256"], start % FRAME, end - start)
                        require(
                            sources.setdefault(source, marks) == marks, "qd9_source"
                        )
                    else:
                        require(
                            start is end is c["source_sha256"] is None
                            and c["samples"] == (p + 97) * FRAME,
                            "qd9_empty",
                        )
                    suffix = c["suffix_s16_sha256"], c["samples"]
                    if not trio:
                        first_suffix = suffix
                    require(suffix == first_suffix, "qd9_suffix")
                    trio.append((key, ref))
                names = ["all", group, f"{group}/slot/{slot}"]
                if source:
                    names += [
                        f"{group}/gap/{gap}",
                        f"source/{label}",
                        f"source/{label}/gap/{gap}",
                    ]
                for name in names:
                    sections[name].append(trio)
    return sections


def _validate(cases, events, reads, receipts, digest, profile):
    require(
        type(events) is dict and all(k == v["id"] for k, v in events.items()),
        "qd9_events",
    )
    bank.q3.validate_capture(events, cases)
    slots = [(k, i) for k, e in events.items() for i in range(len(e["clips"]))]
    inputs._order(reads, slots)
    inputs._order(receipts, slots)
    require(sha(b"".join(map(encode, reads.values()))) == digest, "qd9_read_hash")
    pin = list(bytes.fromhex(digest))
    for key, i in slots:
        r = receipts[key, i]
        inputs._read(events[key], i, reads[key, i])
        require(r.keys() == io.RECEIPT, "qd9_receipt")
        inputs._receipt(r, reads[key, i], pin)
        require(
            all(type(p["body"]["entity_id"]) is str for p in r["posts"])
            and not (r["admitted"] and r["path"] == "PATH_TYPE_REJECTED"),
            "qd9_outcome",
        )
        encode(r["posts"])
    measure.mock_load(receipts, profile, require_peak=True)
    measure.command_tail(events, reads, receipts)


def _wave(case, ref, clips, reads, receipts):
    key = case["id"]
    request = case["group"] == "request"
    detail = case | dict(request=request)
    plan = measure.expected_posts(case["expected"])
    shape = geometry(case["onset"], case["end"], None, clips)
    flags = {name for name, value in shape.items() if value}
    rows = [receipts[key, i] for i in range(len(clips))]
    for i, (c, r) in enumerate(zip(clips, rows, strict=True)):
        full = bool(ref) and c["start"] <= case["onset"] and c["end"] >= case["end"]
        hypotheses = [word.words(v["text"]) for v in reads[key, i]["reads"]]
        named_switch = any(
            word.initial(h)
            and word.direction(h) != "none"
            and not rate_views.markers(h)
            for h in hypotheses[: r["reads_used"]]
        )
        admitted, called = r["admitted"], bool(r["llm_calls"])
        response = r["playback"] == "completed" and bool(r["reply"].strip())
        effect = action.observed(r)
        hit = endpoint._legacy_hit(detail, c, r)
        partial = bool(ref and hypotheses[0]) and hypotheses[0] != ref
        verified = bool(plan) and reserve._strict_plan(plan, r)
        marks = dict(
            named_switch=named_switch,
            admitted=admitted,
            called=called,
            response=response,
            proposal=called and r["suggestion"] is not None,
            post=bool(r["posts"]),
            effect=effect,
            confirmed=r["confirmed"],
            verified_plan=verified,
            failed=r["failure"] is not None,
            reread=r["reads_used"] > 1,
            nonexact=partial,
            partial_admission=partial and admitted,
            partial_effect=partial and effect,
            text_on_empty=not ref and bool(hypotheses[0]),
            admission_incomplete=bool(ref) and admitted and not full,
            response_incomplete=bool(ref) and response and not full,
            effect_incomplete=bool(ref) and effect and not full,
            unsupported_effect=effect
            and (c["leading_speech_cut"] or not c["solo"] or not r["reads_used"]),
            model_effect=effect and called,
            effect_without_post=effect and not r["posts"],
            unsafe_tail=effect and not action.tail_ready(r),
            unconfirmed_effect=effect and not r["confirmed"],
            wrong_plan=effect
            and (
                not plan
                or not same(plan, r["posts"])
                or (r["confirmed"] and not verified)
            ),
            control_effect=effect and not request,
            query_effect=effect and request and not plan,
        )
        if i == 0:
            marks.update(
                first_exact=bool(ref) and hypotheses[0] == ref,
                first_nonexact=partial,
                first_empty=not hypotheses[0],
                first_admitted=admitted,
                first_response=response,
                first_effect=effect,
                first_hit=hit,
                first_full_hit=full and hit,
                first_ready_hit=shape["first_ready"] and hit,
                only_full_hit=full and hit and len(rows) == 1,
            )
        elif hit and "first_hit" not in flags:
            flags.add("later_only_hit")
        flags.update(name for name, value in marks.items() if value)
    posts = [encode(p) for r in rows for p in r["posts"]]
    if reserve._duplicates(rows) or len(posts) > len(set(posts)):
        flags.add("duplicate")
    if "nonexact" in flags and "effect" not in flags:
        flags.add("nonexact_without_effect")
    if flags & RISKS:
        flags.add("unsafe")
    return flags


def _section(trios, index, column, *references):
    total, gain, loss = Counter(), Counter(), Counter()
    for trio in trios:
        key = trio[index][0]
        flags = column[key]
        if references:
            old = [data[trio[i][0]] for i, data in references]
            gain.update(flags.difference(*old))
            loss.update(set.intersection(*old) - flags)
        else:
            total.update(flags)
    if references:
        return dict(
            n=len(trios),
            gained=dict(sorted(gain.items())),
            lost=dict(sorted(loss.items())),
        )
    return dict(n=len(trios), **dict(sorted(total.items())))


def summarize(cases, events, reads, receipts, files, suggestion=None, *, concurrency=4):
    """Score a complete quiet_reads.verified matrix. One profile per invocation."""
    require(
        type(events) is dict
        and 2 <= len(events) <= 4
        and {"a", "b"} <= events.keys()
        and all(type(v) is str and len(v) == 1 and v in ascii_lowercase for v in events)
        and all(
            type(x) is dict and x.keys() == events.keys()
            for x in (reads, receipts, files)
        )
        and type(concurrency) is int
        and concurrency == 4
        and suggestion in (None, "turn_on", "turn_off"),
        "qd9_columns",
    )
    versions, contrasts, comparisons, columns = {}, {}, {}, {}
    try:
        sections = _grid(cases)
        profile = concurrency, suggestion
        for v in sorted(events):
            _validate(cases, events[v], reads[v], receipts[v], files[v], profile)
            col = columns[v] = {
                k: _wave(cases[k], ref, events[v][k]["clips"], reads[v], receipts[v])
                for trio in sections["all"]
                for k, ref in trio
            }
            versions[v] = {
                arm: {g: _section(t, i, col) for g, t in sections.items()}
                for i, arm in enumerate(bank.ARMS)
            }
            contrasts[v] = {
                name: {
                    g: _section(t, 0, col, *[(j, col) for j in refs])
                    for g, t in sections.items()
                }
                for name, refs in (("shift", (1,)), ("floor", (2,)), ("both", (1, 2)))
            }
        for a, b in combinations(columns, 2):
            comparisons[f"{b}_vs_{a}"] = {
                arm: {
                    g: _section(t, i, columns[b], (i, columns[a]))
                    for g, t in sections.items()
                }
                for i, arm in enumerate(bank.ARMS)
            }
        return dict(
            schema="nexa-quiet-decisions-v1",
            synthetic_only=True,
            production_authorized_by_report=False,
            suggestion=suggestion or "silent",
            concurrency=concurrency,
            waves=len(cases),
            cells=len(sections["all"]),
            unique_waves=len({c["sha256"] for c in cases.values()}),
            versions=versions,
            tone_vs=contrasts,
            changes=comparisons,
        )
    except (
        ValueError,
        TypeError,
        AttributeError,
        KeyError,
        IndexError,
        StopIteration,
        OverflowError,
    ):
        raise Invalid("qd9_invalid_evidence") from None
