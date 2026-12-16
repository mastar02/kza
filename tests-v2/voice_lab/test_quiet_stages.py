"""Artificial QD11-E fixtures. No model, stored audio or recorded decision."""

from copy import deepcopy

import pytest

import quiet_stages as s
import test_quiet_decisions as fixture
import test_quiet_trigger_score as trigger_fixture
from experiment import Invalid

Q = s.q
F = Q.FRAME
REF = Q.word.words("Nexa, apagá la luz")
OFF = "tune-70-001-93"
CLOCK = "tune-70-005-93"
CONTROL = "guard-70-006-93"


def observation(text, *, start=0, end=5 * F, second=None):
    case = dict(id="wave", onset=F + 1, end=4 * F - 1)
    clip = dict(
        start=start, end=end, solo=True, leading_speech_cut=False, command_tail="quiet"
    )
    row = dict(
        id="wave",
        clip=0,
        samples=end - start,
        reread_padding_ms=320,
        reads=[dict(text=text), dict(text=text if second is None else second)],
    )
    return s.first(case, REF, [clip], row)


@pytest.mark.parametrize(
    "text,expected",
    [
        ("", "empty"),
        ("Antes Nexa apagá la luz", "missing_name"),
        ("Nesa apagá la luz", "missing_name"),
        ("Nexa no apagues la luz", "negative"),
        ("Nexa prendé la luz", "opposite"),
        ("Nexa prendé y apagá la luz", "multiple_verbs"),
        ("Nexa apagá y apagá la luz", "multiple_verbs"),
        ("Nexa, la luz", "missing_verb"),
        ("Nexa apagá el escritorio", "missing_target"),
        ("Nexa apaga la luz del escritorio", "other_words"),
        ("¡NEXA! Apagá la luz.", "exact_match"),
    ],
)
def test_first_neutral_gap_is_not_an_interpretation(text, expected):
    marks, _ = observation(text, second="Nexa apagá la luz")
    assert s.stage(REF, marks) == expected
    assert s.stage(REF, marks, "reread") == "exact_match"
    assert ("reread.gained_exact" in marks) == (expected != "exact_match")
    assert ("same_words" in marks) == (expected == "exact_match")


def test_polarity_mentions_verb_gaps_and_targets_keep_their_scope():
    mixed, _ = observation("Nexa prendé y apagá la luz")
    assert "neutral.contains_opposite" in mixed
    assert {"neutral.direction", "neutral.opposite"}.isdisjoint(mixed)
    wrong, _ = observation("Nexa prendé la luz")
    assert {"neutral.opposite", "neutral.target", "neutral.body_verb_only_gap"} <= wrong
    named, _ = observation("Nexa, la luz")
    assert "neutral.body_verb_only_gap" in named
    assert "neutral.name" in named
    prefixed, _ = observation("Cita Nexa apagá la luz")
    assert "neutral.name_anywhere" in prefixed and "neutral.name" not in prefixed
    control = Q.word.words("Nexa no enciendas la luz del escritorio")
    flags = s.lexical(control, Q.word.words("Nexa encendé la luz"))
    assert {
        "negative_lost",
        "direction",
        "named_switch",
    } <= flags and "target" not in flags
    flags = s.lexical(
        Q.word.words("Nexa qué hora es"), Q.word.words("Nexa qué hora es")
    )
    assert {"target", "exact"} <= flags and {"direction", "missing_verb"}.isdisjoint(
        flags
    )


def test_fractional_signed_margins_and_no_touch_at_either_edge():
    a, wide = observation("A")
    b, short = observation("B", start=F + 2, end=4 * F - 2)
    assert "full" in a and {"late", "short", "overlap"} <= b and "full" not in b
    assert s.stage(REF, b) == "partial"
    hist = s.context([0, 1], [(wide, short), ({}, wide)])
    assert hist["a"]["before"] == {"1.00078125": 1}
    assert hist["b"]["after"] == {"-0.00078125": 1, "1.00078125": 1}
    assert hist["delta"]["before"] == {"-1.0015625": 1}
    assert hist["delta"]["duration"] == {"-2.003125": 1}
    for kw in [dict(end=F + 1), dict(start=4 * F - 1)]:
        marks, _ = observation("A", **kw)
        assert s.stage(REF, marks) == "outside"
    assert s.first({}, REF, [], None) == ({"missing"}, {})
    with pytest.raises(Invalid, match="slot"):
        s.first({}, REF, [], {})


def test_first_loss_ignores_a_preexisting_nonexact_form():
    a, _ = observation("Nexa, apaga la luz por favor")
    b, _ = observation("Nexa, apaga la luz por favor")
    assert s.stage(REF, b, lost_from=a | {"first_admitted"}) == "not_admitted"


@pytest.fixture(scope="module")
def grid():
    voices = [fixture.source(k) for k in Q.bank.CLIPS]
    return {
        r["id"]: r
        for r, _, _ in Q.bank.grid(Q.bank.witnesses(fixture.fixture_rows()), voices)
    }


@pytest.fixture
def matrix(grid, monkeypatch):
    data = fixture.batch(grid)
    c = grid[OFF]
    fixture.publish(data, "a", OFF, start=c["onset"] - 2 * F, end=c["end"] + F)
    fixture.publish(
        data,
        "b",
        OFF,
        "none",
        text="Nexa prendé la luz",
        start=c["onset"] - F,
        end=c["end"] + 2 * F,
        reads_used=2,
        reads_requested=2,
    )
    data[2]["b"][OFF, 0]["reads"][1]["text"] = "Nexa apagá la luz"
    for k in "ab":
        fixture.publish(data, k, CLOCK, tail="continued")
    fixture.publish(data, "a", CONTROL, "none", start=70 * F, end=80 * F, text="")
    fixture.publish(data, "a", CONTROL, "off", start=100 * F, text="Nexa apagá la luz")

    # Only interval identity is faked here. The frozen reader verifies PCM.
    def digest(_, case, clips):
        return [s.sha(s.encode([case["sha256"], c["start"], c["end"]])) for c in clips]

    monkeypatch.setattr(s.trigger.geometry, "check_clip", digest)
    return fixture.seal(data)


def test_full_grid_balances_all_attempts_including_earlier_empty_delivery(matrix):
    cases, events, reads, receipts, files = matrix
    Q.summarize(cases, events, reads, receipts, files)
    refs, groups = s.layout(cases)
    obs, sizes, signals = s.signals(cases, events, reads, refs, groups, None)
    for family in Q.bank.ARMS:
        assert {
            name: signals[family][name]["n"] for name in ("request", "control", "empty")
        } == dict(request=100, control=100, empty=4)
        assert all(signals[family][name]["n"] == 20 for name in (*s.GROUPS, *Q.CONTROL))
    off = signals["tone"]["off_here"]
    assert off["paired"]["same_duration"] == 1 and not off["paired"]["same_pcm"]
    assert off["neutral_stages"] == {
        "missing_to_missing": 19,
        "exact_match_to_opposite": 1,
    }
    assert off["both_full"]["lost"]["neutral.exact"] == 1
    assert off["full_exact_lost"]["frames"]["delta"]["before"] == {"-1": 1}
    assert off["b"]["reread.gained_exact"] == 1 and not off["lost"]["reread.exact"]
    assert signals["tone"]["time"]["paired"]["same_pcm"] == 1
    a = signals["tone"]["control"]["a"]
    assert a["neutral.empty"] == a["multiple"] == 1 and not a["neutral.named_switch"]
    result = s.outcomes(cases, events, reads, receipts, refs, groups, obs, sizes)[
        "tone"
    ]
    assert result["off_here"]["first_full_hit_loss"] == {"opposite": 1}
    assert result["off_here"]["second_on_loss"] == {"used_exact": 1}
    assert result["off_here"]["on_loss"]["b"]["neutral.opposite"] == 1
    assert (
        result["time"]["b"]["first_full_hit"] == 1
        and not result["time"]["b"]["first_ready"]
    )
    control = result["control"]["a"]
    assert (
        control["control_effect"] == 1
        and not control["first_effect"]
        and not control["first_hit"]
    )
    raw = s.encode([signals, result])
    assert all(
        word not in raw for word in (b"Nexa", b"luz", OFF.encode(), CONTROL.encode())
    )


def test_mismatched_shared_reads_pcm_and_ordinal_are_rejected(matrix, monkeypatch):
    cases, events, reads, *_ = matrix
    refs, groups = s.layout(cases)

    def run():
        return s.signals(cases, events, reads, refs, groups, None)

    row = reads["b"][CLOCK, 0]
    row["clip"] = False
    with pytest.raises(Invalid, match="first"):
        run()
    row["clip"] = 0
    row["reads"][1]["text"] = "different"
    with pytest.raises(Invalid, match="shared"):
        run()
    monkeypatch.setattr(s.trigger.geometry, "check_clip", lambda *_: ["same"] * 2)
    with pytest.raises(Invalid, match="unique"):
        run()


def test_no_other_campaign_is_eligible(tmp_path):
    out = tmp_path / "qd11e-test.json"
    for args in (
        dict(arms=s.ARMS[::-1]),
        dict(arms=s.ARMS[:1]),
        dict(reader=(s.READS[0], "f" * 64)),
        dict(receipts=("different", s.HOUSE[1])),
    ):
        with pytest.raises(Invalid, match="campaign"):
            s.run(tmp_path, out, **args)
        assert not out.exists()


def test_recount_trigger_and_check_original_metadata_and_side(
    tmp_path, grid, monkeypatch
):
    root = tmp_path.resolve()
    a, b = (root / arm[1] for arm in s.ARMS)
    a.mkdir()
    b.mkdir()
    _, left, right, frames, counters = trigger_fixture.observation()
    events = {"a": dict.fromkeys(grid, left), "b": dict.fromkeys(grid, right)}
    activity = {
        key: dict(id=key, sha256=c["sha256"], activity=frames)
        for key, c in grid.items()
    }
    side = {
        key: dict(counters, id=key, index=i, sha256=c["sha256"])
        for i, (key, c) in enumerate(grid.items())
    }
    for path, items in [
        (a / "activity.jsonl", activity),
        (b / "capture.jsonl.qd10.jsonl", side),
    ]:
        path.write_bytes(b"".join(map(s.encode, items.values())))
    monkeypatch.setattr(s.trigger, "CLOCK", len(grid) * len(frames))
    monkeypatch.setattr(s.trigger.reads, "ACTIVITY", s.exp.digest(a / "activity.jsonl"))
    monkeypatch.setattr(
        s.trigger.reads, "inventory", lambda *_: {"b": {"label": b.name}}
    )
    monkeypatch.setattr(s, "SIDE", s.exp.digest(path))
    meta = dict.fromkeys(
        ("manifest", "activity", "qd5", "qd6", "arms", "order", "traces_sha256"),
        "fixture",
    )
    report = dict(
        schema="nexa-quiet-trigger-summary-v1",
        synthetic_only=True,
        actions_measured=False,
        production_authorized_by_report=False,
        protocol=s.trigger.PROTOCOL,
        sidecar=s.SIDE,
        inputs=meta,
        **s.trigger.summarize(grid, events, activity, side),
    )
    summary = root / s.TRIGGER[0]
    summary.write_bytes(s.encode(report))
    monkeypatch.setattr(s, "TRIGGER", (summary.name, s.exp.digest(summary)))
    s.capture(root, grid, events, meta)
    with pytest.raises(Invalid, match="capture"):
        s.capture(root, grid, events, dict(meta, order=["b", "a"]))
    path.write_bytes(b"{}")
    with pytest.raises(Invalid, match="side"):
        s.capture(root, grid, events, meta)


def test_rebuild_all_receipts_then_verify_exact_output_and_reject_drift(
    matrix, tmp_path, monkeypatch
):
    root = tmp_path.resolve()
    cases, events, reads, receipts, files = matrix
    meta = dict(source=dict(git="f" * 40), files=files, arms={})
    bodies = {}
    recorded = {}
    for mode, suggestion in s.house.proof.MODES.items():
        rs = deepcopy(receipts)
        for arm, entries in rs.items():
            for r in entries.values():
                r["suggestion"] = suggestion
            bodies[f"{arm}-{mode}.jsonl"] = b"".join(map(s.encode, entries.values()))
        recorded[mode] = Q.summarize(cases, events, reads, rs, files, suggestion)

    def save(name, report):
        body = s.encode(
            dict(report, synthetic_only=True, production_authorized_by_report=False)
        )
        key = getattr(s, name)[0]
        (root / key).write_bytes(body)
        monkeypatch.setattr(s, name, (key, s.sha(body)))

    base = dict(
        schema="nexa-quiet-report-v1",
        producer=meta["source"]["git"],
        reads_sha256=s.READS[1],
        receipts_sha256=s.HOUSE[1],
        decisions=recorded,
        files=files,
        arms={},
    )
    save("DECISIONS", base)
    save("TRIGGER", {})
    monkeypatch.setattr(s, "inputs", lambda _: (cases, events, reads, meta, bodies))
    monkeypatch.setattr(s, "capture", lambda *_: None)
    monkeypatch.setattr(s, "source", lambda: {"fixture": True})
    monkeypatch.setattr(s.trigger, "frozen", lambda *_: None)
    out = root / "qd11e-example.json"
    pin = s.run(root, out)
    assert s.run(root, out, pin) == pin == s.sha(out.read_bytes())
    with pytest.raises(Invalid, match="exists"):
        s.run(root, out)
    with pytest.raises(Invalid, match="pin"):
        s.run(root, out, "0" * 64)
    out.write_bytes(b"{}")
    with pytest.raises(Invalid, match="output"):
        s.run(root, out, s.sha(b"{}"))
    second = root / "qd11e-drift.json"
    recorded["turn_off"]["waves"] = True
    save("DECISIONS", base)
    with pytest.raises(Invalid, match="decisions"):
        s.run(root, second)
    assert not second.exists()
    (root / s.DECISIONS[0]).write_bytes(b"{}")
    with pytest.raises(Invalid, match="original"):
        s.run(root, second)
    assert not second.exists()
