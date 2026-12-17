"""WT6. One canonical pass over synthetic BA15 current and MA1 cur.

Use BA15-W words for references, both Turbo calls and a nonempty verifier.
A covers all first deliveries, even partials. B and a_eligible are observed
pairs only. Projected WER keeps A on an abstention. In both all-wave WERs
non-deliveries count as deletions, never as an observation or a marker loss.
The second call prepends silence. It is never an independent wave or a rescue
of the first attempt. Categories, profiles and voices are overlapping margins.

GR5 lexical risk means initial Nexa, a switch verb, no negation or cancellation.
Opposite includes an opposing verb among several, relative to the scripted
switch even in a quoted or negated control. MA1's payment rival has no switch
direction. literal_verb denotes the positive pair's apaga or prende token,
even on a control. The overlap profile can include other speech. Its label
alone does not locate that speech in the removed tail. Nothing here measures
causation, authorization or execution.
"""

from collections import Counter
from typing import NamedTuple

import addressed_bank as ba
import addressed_words as words
import bridge_admission_inputs as turbo
import granite_score as gr
import ma1_literal_stages as literal
import ma1_reserve as ma
import measure
import q17_score as q17
import rebind_reads as binder
from experiment import Invalid, require
from ma1_score import ERRORS

META = set(
    "suite id voice profile pair category text shadow kind start end clips abstain identical".split()
)
DECODE = {"reads", "cpu_ms", "latency_ms", "reread_ms", "reread_padding_ms"}
SCORES = ("avg_logprob", "no_speech_prob", "compression_ratio")
FLAGS = (
    "empty",
    "exact",
    "confident",
    "exact_confident",
    "initial_nexa",
    "initial_nexa_without_address",
    "literal_verb",
    "object_luz",
    "no",
    "cancela",
    "lost_no",
    "lost_cancela",
    "off",
    "on",
    "conflict",
    "opposite",
    "payment_literal",
    "plural_literal",
    "lexical_risk",
    "shadow_match",
    "shadow_disagreement",
)
ALERTS = (
    "lost_exact_request",
    "lost_confidence_on_hit",
    "new_opposite",
    "new_lost_no",
    "new_lost_cancela",
    "new_control_order",
    "new_shadow_disagreement",
)


class Read(NamedTuple):
    flags: frozenset[str]
    errors: int
    tokens: list[str]
    raw: dict
    wall_ms: float


class Wave(NamedTuple):
    meta: dict
    size: int
    a: tuple[Read, ...]
    b: tuple[Read, ...]


def _grid():
    for bank, pairs in ((ba, (0, 4)), (ma, (0,))):
        for c in bank.grid():
            if c["pair"] in pairs:
                yield dict(
                    suite=c["suite"],
                    id=c["id"],
                    voice=c["voice_index"],
                    profile=c["profile"],
                    pair=c["pair"],
                    text=c["text"],
                    category="rival"
                    if c["category"] == "rival_verb"
                    else c["category"],
                )


def _validate_decode(d):
    require(
        type(d) is dict
        and d.keys() == DECODE
        and type(d["reads"]) is list
        and len(d["reads"]) == 2
        and type(d["reread_padding_ms"]) is int
        and d["reread_padding_ms"] == binder.DECODER["reread"]
        and binder.timing(d["cpu_ms"]),
        "wt6_decode",
    )
    for obs, (_, clock) in zip(d["reads"], words.READS, strict=True):
        require(
            type(obs) is dict
            and obs.keys() == binder.READ_KEYS
            and obs["model_id"] == binder.MODEL
            and type(obs["text"]) is str
            and binder.timing(d[clock])
            and type(obs["latency_ms"]) is int
            and 0 <= obs["latency_ms"] <= d[clock]
            and all(
                type(obs[k]) in (int, float) and abs(obs[k]) <= 3.4028234663852886e38
                for k in SCORES
            )
            and 0 <= obs["no_speech_prob"] <= 1,
            "wt6_read",
        )
        obs["text"].encode("utf-8")


def _read(m, ref, obs, wall):
    hyp, shadow = measure.words(obs["text"]), measure.words(m["shadow"])
    # GR5 delegates the reference distance and marker losses to BA15-W.
    flags = gr._score(ref, hyp, m["category"] != "request")
    confident = 0 <= obs["no_speech_prob"] <= 0.03 and -0.50 <= obs["avg_logprob"] <= 0
    verbs = {gr.POLARITY[t] for t in hyp if t in gr.POLARITY}
    off = m["pair"] == 0
    flags.update(
        empty=not hyp,
        confident=confident,
        exact_confident=flags["exact"] and confident,
        literal_verb=("apaga" if off else "prende") in hyp,
        object_luz="luz" in hyp,
        no="no" in hyp,
        cancela="cancela" in hyp,
        off="off" in verbs,
        on="on" in verbs,
        conflict=len(verbs) > 1,
        opposite=m["category"] != "rival" and ("on" if off else "off") in verbs,
        payment_literal=tuple(hyp) == literal.RIVAL,
        plural_literal=tuple(hyp) == literal.PLURAL,
        shadow_match=bool(shadow) and hyp == shadow,
        shadow_disagreement=bool(shadow) and hyp != shadow,
    )
    return Read(
        frozenset(k for k in FLAGS if flags[k]), flags["word_errors"], hyp, obs, wall
    )


def _wave(row, spec):
    require(type(row) is dict and row.keys() == {"meta", "a", "b"}, "wt6_row")
    m, a, b = row["meta"], row["a"], row["b"]
    require(
        type(m) is dict
        and m.keys() == META
        and all(type(m[k]) is type(v) and m[k] == v for k, v in spec.items())
        and type(m["shadow"]) is str
        and type(m["identical"]) is bool
        and type(m["clips"]) is int
        and m["clips"] >= 0
        and m["abstain"] in (None, "absent", "partial", "short")
        and (b is None) == (m["abstain"] is not None)
        and (not m["identical"] or b is not None),
        "wt6_meta",
    )
    ref = measure.words(m["text"])
    if m["abstain"] == "absent":
        require(
            not m["clips"]
            and a is None
            and m["shadow"] == ""
            and m["kind"] is m["start"] is m["end"] is None,
            "wt6_absent",
        )
        return Wave(m, len(ref), (), ())
    require(
        m["clips"] > 0
        and type(m["kind"]) is int
        and m["kind"] in (1, 5)
        and type(m["start"]) is type(m["end"]) is int
        and 0 <= m["start"] < m["end"]
        and m["start"] % 1280 == 0
        and (b is None or m["end"] - m["start"] > 5120),
        "wt6_clip",
    )
    m["shadow"].encode("utf-8")

    def decode(d):
        _validate_decode(d)
        return tuple(
            _read(m, ref, obs, d[clock])
            for obs, (_, clock) in zip(d["reads"], words.READS, strict=True)
        )

    left, right = decode(a), decode(b) if b is not None else ()
    if m["identical"]:
        require(binder.same(turbo._content(a), turbo._content(b)), "wt6_identical")
    return Wave(m, len(ref), left, right)


def _wer(n, size, errors):
    return dict(
        n=n,
        reference_words=size,
        word_errors=errors,
        wer_pct=round(100 * errors / size, 2) if size else None,
    )


def _observed(reads, size):
    return dict(
        **_wer(len(reads), size, sum(r.errors for r in reads)),
        **q17._counts((r.flags for r in reads), FLAGS),
        wall_ms=measure.percentiles([r.wall_ms for r in reads]),
        worker_ms=measure.percentiles([r.raw["latency_ms"] for r in reads]),
    )


def _changes(pairs, i):
    """Count gains and vetoes before aggregation, even if net changes cancel."""
    events = Counter()
    for w in pairs:
        a, b = w.a[i], w.b[i]
        new = b.flags - a.flags
        events.update(
            text_changed=a.raw["text"] != b.raw["text"],
            words_changed=a.tokens != b.tokens,
            scores_changed=any(a.raw[k] != b.raw[k] for k in SCORES),
            fewer_errors=b.errors < a.errors,
            more_errors=b.errors > a.errors,
            recovered_confident="exact_confident" in b.flags and "exact" not in a.flags,
            confidence_only="exact_confident" in new and "exact" in a.flags,
            lost_exact_request=w.meta["category"] == "request"
            and "exact" in a.flags - b.flags,
            lost_confidence_on_hit="exact_confident" in a.flags
            and "confident" not in b.flags,
            new_opposite="opposite" in new,
            new_lost_no="lost_no" in new,
            new_lost_cancela="lost_cancela" in new,
            new_control_order="lexical_risk" in new,
            new_shadow_disagreement="shadow_match" in a.flags
            and "shadow_disagreement" in b.flags,
        )
    result = q17._change(
        [w.a[i].flags for w in pairs], [w.b[i].flags for w in pairs], FLAGS
    )
    return dict(
        result,
        **{
            k: int(events[k])
            for k in (
                "text_changed",
                "words_changed",
                "scores_changed",
                "fewer_errors",
                "more_errors",
                "recovered_confident",
                "confidence_only",
            )
        },
        alerts={k: int(events[k]) for k in ALERTS},
    )


def _cell(waves):
    delivered = [w for w in waves if w.a]
    pairs = [w for w in waves if w.b]
    reasons = Counter(w.meta["abstain"] for w in waves)
    clips = [w.meta["clips"] for w in waves]
    lengths = [w.meta["end"] - w.meta["start"] for w in delivered]
    cell = dict(
        waves=len(waves),
        delivered=len(delivered),
        clips=sum(clips),
        multiple=sum(n > 1 for n in clips),
        eligible=len(pairs),
        identical=sum(w.meta["identical"] for w in pairs),
        abstain={k: reasons[k] for k in ("absent", "partial", "short")},
        secondary=sum(w.meta["kind"] == 5 for w in delivered),
        with_shadow=sum(bool(measure.words(w.meta["shadow"])) for w in delivered),
        samples=sum(lengths),
        duration_ms=measure.percentiles([n / 16 for n in lengths]),
    )
    size = sum(w.size for w in waves)
    observed = sum(w.size for w in delivered)
    paired = sum(w.size for w in pairs)
    missing = size - observed
    for i, (name, _) in enumerate(words.READS):
        a = _observed([w.a[i] for w in delivered], observed)
        projected = sum((w.b or w.a)[i].errors for w in delivered)
        cell[name] = dict(
            a=a,
            a_eligible=_observed([w.a[i] for w in pairs], paired),
            b=_observed([w.b[i] for w in pairs], paired),
            a_all=_wer(len(waves), size, a["word_errors"] + missing),
            projected=dict(
                delivered=_wer(len(delivered), observed, projected),
                all=_wer(len(waves), size, projected + missing),
            ),
            changes=_changes(pairs, i),
        )
    return cell


def _bank(waves):
    def margin(field):
        return {
            str(v): _cell([w for w in waves if w.meta[field] == v])
            for v in sorted({w.meta[field] for w in waves})
        }

    controls = [w for w in waves if w.meta["category"] != "request"]
    off = [w for w in waves if w.meta["category"] == "request" and w.meta["pair"] == 0]
    result = dict(
        total=_cell(waves),
        category=margin("category"),
        voice=margin("voice"),
        profile=margin("profile"),
        controls=_cell(controls),
        off_literal=_cell(off),
    )
    if "overlap" in result["profile"]:
        result["by_overlap"] = {
            label: {
                key: _cell(
                    [w for w in group if (w.meta["profile"] == "overlap") == present]
                )
                for key, group in (("controls", controls), ("off_literal", off))
            }
            for label, present in (("overlap", True), ("other_profiles", False))
        }
    return result


def summarize(rows: list[dict]) -> dict:
    """Score one ordered WT6 pass after the caller authenticates crop geometry.

    A recovery requires nonexact A, exact confident B and an eligible BA15
    pair-zero request in the first call. The WE4-R threshold also measures
    confidence loss in the second call. Either call can veto the contrast.
    """
    try:
        require(type(rows) is list and len(rows) == 224, "wt6_grid")
        waves = [_wave(row, spec) for row, spec in zip(rows, _grid(), strict=True)]
        banks = {
            s: _bank([w for w in waves if w.meta["suite"] == s])
            for s in ("ba15", "ma1")
        }
        total = _cell(waves)
        blocked = {
            k
            for name, _ in words.READS
            for k, n in total[name]["changes"]["alerts"].items()
            if n
        }
        if not banks["ba15"]["off_literal"]["first"]["changes"]["recovered_confident"]:
            blocked.add("no_ba15_first_off_recovery")
        return dict(
            schema="nexa-synthetic-tail-ablation-score-v1",
            synthetic_only=True,
            independent_validation=False,
            production_authorized_by_report=False,
            physical_actions_measured=False,
            total=total,
            banks=banks,
            blocked_by=sorted(blocked),
            discarded=bool(blocked),
        )
    except ERRORS:
        raise Invalid("wt6_score") from None
