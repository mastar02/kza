"""FT60-E. In-memory BA1 metadata, acoustic votes and router doubles."""

from collections import Counter

import pytest

import delivery_fence as d
from experiment import Invalid
from hybrid_run import encode, sha
import journey_inputs
from test_delivery_words import _columns
from test_transfer_projection import T, Y, U, result
import test_transfer_score as fixtures
import test_transfer_timing as synthetic

F = d.F
matrix = fixtures.matrix
ON = "Nexa, prendé la luz"


def _cuts(seq):
    parts, tails = {}, {}
    signal = [(f.vad, 0.01) for f in seq]
    for name in d.timing.PRESETS:
        p = synthetic.parts(seq, name)
        e = d.timing._timeline(seq, len(seq) * F, p, name)
        parts[name] = p
        tails[name] = (
            d.veto._observe(signal, p[0]["end"] // F, e.closed_at)
            if e and e.closed_at
            else None
        )
    return parts, tails


def _clock(hits, entry, name="short", n=100):
    seq = synthetic.fixture(hits, n)
    parts, tails = _cuts(seq)
    event = synthetic.first(seq, name)
    return d._clock(
        dict(onset=22 * F, end=40 * F), entry, seq, parts[name], event, tails[name]
    )


def _entry(start, stop):
    return dict(begin=start * F, end=stop * F, key="b" * 64)


def test_overlap_does_not_move_closure_or_start_the_tail_at_the_retained_end():
    # [17,24) closed at 28. Exactly 24 new observations end at 52.
    first = _clock((20, 21), _entry(22, 28))
    assert first["head"] == 5 * F and first["tail_end"] == -4 * F
    assert first["close_phase"] == "by_end" and first["tail_phase"] == "later"
    assert first["open_by_start"] and first["extra_prefix"] == dict(frames=2, pair=True)
    assert first["closed_at"] == 28 * F and first["tail_until"] == 52 * F
    assert first["tail"] == "quiet"
    assert _clock((20, 21), _entry(21, 27))["close_phase"] == "later"
    assert _clock((20, 21), _entry(21, 52))["tail_phase"] == "by_end"
    x = _clock((20, 21), _entry(10, 21))
    assert x["tail_end"] == 3 * F and x["extra_suffix"] == dict(frames=1, pair=False)
    assert not x["open_by_start"]


@pytest.mark.parametrize(
    "begin,end,relation", [(24, 30, "before"), (2, 17, "after"), (23, 30, "overlap")]
)
def test_disjoint_and_touching_are_not_overlaps(begin, end, relation):
    x = _clock((20, 21), _entry(begin, end))
    assert x["relation"] == relation
    assert ("shared" in x) == (relation == "overlap")
    assert not x.get("matched")


def test_no_tail_from_another_segment_or_from_the_other_profile():
    hits = (20, 21, 28, 29)
    short = _clock(hits, _entry(15, 29))
    pause = _clock(hits, _entry(15, 29), "pause")
    assert short["tail"] == "continued" and short["tail_until"] == 30 * F
    assert short["intervals"] == 2 and short["next_open_phase"] == "later"
    assert short["close_phase"] == "by_end" and short["tail_phase"] == "later"
    assert (
        pause["intervals"] == 1
        and pause["tail"] == "quiet"
        and pause["closed_at"] == 44 * F
    )
    assert _clock((20, 21), _entry(15, 25), n=27)["tail"] == "missing"
    assert _clock((20, 21), _entry(15, 25), n=28)["tail"] == "unknown"
    early = _clock((20, 21), _entry(15, 25), n=51)
    assert early["tail"] == "unknown" and early["tail_reason"] == "eof"
    assert _clock((), _entry(15, 25))["closure"] == "absent"
    assert _clock((20, 21), None)["tail_phase"] == "unavailable"


def _history(c, e, success):
    b = dict.fromkeys(d.journey_delta.BITS, False)
    decisions = []
    receipts = []
    if e:
        b.update(
            command=True,
            detected=True,
            desk=True,
            coverage=e["complete"],
            ambiguous=e["ambiguous"],
        )
        decisions.append(
            dict(
                admitted=success,
                path="PATH_TYPE_FAST_DOMOTICS" if success else "PATH_TYPE_REJECTED",
                reason="ok" if success else "preceding_speech_cut",
                wake_gate="absent",
                multi_rate_gate="absent",
            )
        )
    if success:
        b.update(admitted=True, attempted=True, effect=True, success=True, reply=True)
        receipts.append(dict(status="confirmed", leaves=["confirmed"]))
    labels = dict(
        **d.journey_reasons._decision_labels(decisions, receipts),
        first="success" if success else "denied" if e else "no_detection",
        turn_update="none",
        model_calls="none",
        posts="one" if success else "none",
        state_change="observed" if success else "none",
        playback="complete" if success else "silent",
        response="action" if success else "silent",
        prompt="none",
        reply="supported" if success else "not_proven",
        tail="quiet" if success else "missing",
    )
    return dict(
        condition=dict(
            id=c["id"], scene="solo", fault="none", model="silent", initial=c["initial"]
        ),
        bits=b,
        labels=labels,
        decisions=decisions,
        receipts=receipts,
    )


def _outcomes(texts):
    return {
        d.pro.router.key(t): result(
            t, named=t != U, intent="light_on" if t == ON else "light_off"
        )
        for t in texts
    }


@pytest.fixture(scope="module")
def bank(matrix):
    views, frames, tails = (
        {n: [] for n in d.timing.PRESETS},
        {},
        {n: [] for n in d.timing.PRESETS},
    )
    ledger, baseline, delivered, read = {}, {}, {}, {}
    literal = [
        k
        for k, c in matrix.items()
        if c["goal"] == "f02" and c["cohort"] == "reference"
    ]
    controls = [k for k, c in matrix.items() if not c["request"]][:5]
    left = Counter(reference=39, variant=88, control=180)
    patterns = [
        range(30, 57),
        (*range(28, 37), 45, 46),
        (5, 6, 80, 81),
        (70, 71),
        (),
        range(30, 57),
    ]
    for k, c in matrix.items():
        idx = (
            literal.index(k)
            if k in literal
            else controls.index(k)
            if k in controls
            else None
        )
        e = None
        if (k in literal[:-1]) or (k not in literal and left[c["cohort"]]):
            if k not in literal:
                left[c["cohort"]] -= 1
            begin = (29 if k == literal[2] else 33) * F
            end = 61 * F
            key = sha(encode([k, begin, end]))
            delivered[key] = T if idx is not None else U
            e = dict(
                key=key,
                begin=begin,
                end=end,
                kind=1,
                leading_cut=k != literal[2],
                ambiguous=False,
                complete=begin <= c["onset"] and c["end"] <= end,
            )
        ledger[k] = e
        baseline[k] = _history(c, e, k == literal[2])
        seq = synthetic.fixture(
            patterns[idx] if idx is not None else (), c["samples"] // F
        )
        frames[k] = seq
        cuts, rows = _cuts(seq)
        for name, parts in cuts.items():
            for j, p in enumerate(parts):
                p["key"] = sha(encode([k, p["start"], p["end"]]))
                read[p["key"]] = (
                    T if j else [Y if name == "short" else U, ON, T, T, U, T][idx]
                )
            views[name].append(parts)
            tails[name].append(rows[name])
    native, readings = _columns(delivered), _columns(read)
    i = list(matrix).index(controls[1])
    key = views["short"][i][0]["key"]
    readings["q17"][0][key] = dict(status="truncated", tokens=64, text=T)
    readings["nano"][1][key] = dict(status="ok", tokens=None, text=T)
    return (
        matrix,
        ledger,
        baseline,
        views,
        frames,
        tails,
        native,
        _outcomes([T, U]),
        readings,
        _outcomes([T, Y, U, ON]),
    )


@pytest.fixture
def inputs(bank, monkeypatch):
    cases, ledger, baseline, views, frames, tails, native, a, readings, b = bank
    monkeypatch.setattr(journey_inputs, "MATRIX", fixtures.FAKE)
    monkeypatch.setattr(d.replay, "LEDGER", sha(encode(ledger)))
    monkeypatch.setattr(d.replay.offline, "BASELINE", sha(encode(baseline)))
    return dict(
        cases=cases,
        ledger=ledger.copy(),
        baseline=baseline.copy(),
        views={k: v.copy() for k, v in views.items()},
        frames=frames.copy(),
        tails={k: v.copy() for k, v in tails.items()},
        native=native.copy(),
        native_outcomes=a.copy(),
        readings=readings.copy(),
        outcomes=b.copy(),
    )


def test_complete_campaign_distinguishes_overlap_timing_and_history(inputs):
    out = d.report(**inputs)
    assert out["waves"] == 1204 and out["published"] == 312
    assert out["synthetic_only"] and not out["physical_actions_measured"]
    assert (
        not out["production_authorized_by_report"]
        and not out["repeats_are_independent"]
    )
    raw = encode(out)
    assert len(raw) < 16 * 1024 * 1024
    assert all(
        s.encode() not in raw for s in [T, Y, U, ON, next(iter(inputs["cases"]))]
    )
    assert len(out["arms"]) == 6
    arms = out["arms"]
    t = arms["turbo"]["forward"]
    assert t == arms["turbo"]["reverse"]
    g = t["short"]["groups"]
    assert g["light"]["n"] == g["request"]["n"] + g["control"]["n"] == 10
    assert g["control"]["n"] == g["control_cut"]["n"] == 5
    assert g["control"]["history"]["effect"] == 0
    assert g["control"]["history"]["denial"] == {"preceding_speech_cut": 5}
    assert g["request"]["history"]["effect"] == g["request"]["history"]["success"] == 1
    assert g["request"]["history"]["state_change"] == {"observed": 1, "none": 4}
    c = g["control"]
    assert c["first"]["relation"] == dict(overlap=2, before=1, after=1, no_interval=1)
    assert c["first"]["more"] == 2
    assert c["first"]["next_open"] == dict(by_end=1, later=1)
    assert c["overlap"]["n"] == 2
    assert c["overlap"]["head_ms"]["extra_ms"] == (6 + 8) * 80
    assert c["first"]["tail_reason"] == dict(quiet=3, adjacent=1, missing=1)
    assert (
        c["comparison"]["same_utf8"] == 2
    )  # Two unrelated clips also had identical texts.
    assert c["overlap"]["same_utf8"] == 0
    assert c["overlap"]["changed"] == c["overlap"]["different_typed"] == {"by_end": 1}
    assert c["overlap"]["continued"] == {"by_end": 1}
    assert c["overlap"]["changed_and_continued"] == 1
    assert (
        c["overlap"]["warning"] == {"by_end": 1}
        and c["overlap"]["matched_warning"] == {}
    )
    assert g["control_no_cut_flag"]["n"] == 0
    assert g["request_no_cut_flag"]["history"]["effect"] == 1
    assert c["overlap"]["quiet"] == {"later": 1}
    assert c["overlap"]["same_aligned"] == 1 and c["overlap"]["same_utf8"] == 0
    assert c["overlap"]["extra_prefix"]["with_pair"] == 2
    assert t["pause"]["groups"]["control"]["overlap"]["lost_gate"] == {"later": 1}
    assert arms["q17"]["forward"]["short"]["groups"]["control"]["overlap"][
        "unreadable"
    ] == {"by_end": 1}
    assert not arms["nano"]["reverse"]["short"]["groups"]["control"]["overlap"][
        "changed"
    ]
    # No replacement by the correct second interval when the first was wrong.
    literal = t["short"]["off_literal"]
    assert len(literal) == 6
    assert literal[1]["clock"]["intervals"] == 2
    assert not literal[1]["observations"]["qualified"]
    assert literal[4]["observations"]["interval"] == "absent"
    assert (
        literal[5]["delivery"] is None
        and literal[5]["observations"]["aligned_qualified"]
    )
    assert g["off_literal"]["published"] == 5 and g["off_literal"]["n"] == 6


def test_half_union_is_inclusive_and_extra_pcm_is_not_automatically_voice():
    # [17,24) and [10,24) share exactly 7 of 14 frames.
    assert _clock((20, 21), _entry(10, 24))["matched"]
    assert not _clock((20, 21), _entry(9, 24))["matched"]
    x = _clock((20, 21), _entry(19, 24))
    assert x["head"] == 2 * F and x["extra_prefix"] == dict(frames=0, pair=False)
    assert x["before_native"] == dict(frames=0, pair=False)


def test_out_of_place_or_impossible_tail_never_counts():
    seq = synthetic.fixture((20, 21), 90)
    _, tails = _cuts(seq)
    t = tails["short"]
    assert t.closed_at == 28
    for wrong in (
        None,
        tails["pause"],
        t._replace(available=23),
        t._replace(original=d.veto.Verdict("quiet", 23, "quiet")),
        t._replace(original=d.veto.Verdict("continued", True, "adjacent")),
        t._replace(original=d.veto.Verdict("continued", 2, "adjacent")),
        t._replace(original=d.veto.Verdict("unknown", 24, "eof")),
        t._replace(original=d.veto.Verdict("unknown", 24, "final_voice")),
        t._replace(original=d.veto.Verdict("quiet", 24, "injected")),
    ):
        with pytest.raises(Invalid):
            d._tail(seq, 28, wrong)
    with pytest.raises(Invalid):
        d._tail(seq, None, t)
    d._tail(
        seq, 28, t._replace(original=d.veto.Verdict("unknown", 24, "digital_blank"))
    )


@pytest.mark.parametrize(
    "fault",
    [
        "missing_native",
        "missing_read",
        "history",
        "ledger",
        "delivery_mismatch",
        "frame_clock",
        "reordered",
        "interval",
        "switch_tail",
        "missing_tail",
        "tail_on_absent",
        "bad_route",
        "crossed_outcome",
        "extra_outcome",
        "short_grid",
    ],
)
def test_cannot_reassign_acoustic_or_transcript_evidence(inputs, monkeypatch, fault):
    cases, ledger, baseline = inputs["cases"], inputs["ledger"], inputs["baseline"]
    k = next(
        k for k, c in cases.items() if c["cohort"] == "reference" and c["goal"] == "f02"
    )
    i = list(cases).index(k)
    if fault == "missing_native":
        inputs["native"].pop("nano")
    elif fault == "missing_read":
        reads = inputs["readings"]
        pair = reads["cohere"]
        rev = pair[1].copy()
        rev.pop(inputs["views"]["short"][i][0]["key"])
        reads["cohere"] = pair[0], rev
    elif fault == "history":
        baseline[k] = dict(
            baseline[k], labels=dict(baseline[k]["labels"], denial="injected")
        )
    elif fault == "ledger":
        ledger[k] = dict(ledger[k], leading_cut=False)
    elif fault == "delivery_mismatch":
        baseline[k] = dict(baseline[k], bits=dict(baseline[k]["bits"], command=False))
        monkeypatch.setattr(d.replay.offline, "BASELINE", sha(encode(baseline)))
    elif fault == "frame_clock":
        inputs["frames"][k] = inputs["frames"][k][:-1]
    elif fault == "reordered":
        baseline[k] = baseline.pop(k)
    elif fault == "interval":
        p = inputs["views"]["pause"][i][0]
        inputs["views"]["pause"][i] = [dict(p, closed=False)]
    elif fault == "switch_tail":
        inputs["tails"]["short"][i] = inputs["tails"]["pause"][i]
    elif fault == "missing_tail":
        inputs["tails"]["short"][i] = None
    elif fault == "tail_on_absent":
        t = inputs["tails"]["short"]
        t[t.index(None)] = t[i]
    elif fault == "bad_route":
        inputs["outcomes"][d.pro.router.key(T)] = result(T, named=1)
    elif fault == "crossed_outcome":
        inputs["native_outcomes"][d.pro.router.key(T)] = result(T, intent="light_on")
    elif fault == "extra_outcome":
        inputs["native_outcomes"][d.pro.router.key(Y)] = result(Y)
    else:
        assert fault == "short_grid"
        inputs["tails"]["short"].pop()
    with pytest.raises(Invalid):
        d.report(**inputs)
