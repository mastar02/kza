"""No audio assets or services. Synthetic verifier proof and veto checks."""

import copy
import json

import pytest

import verifier_compare as sc
import verifier_io as vp
from experiment import Invalid


def phase():
    reads = [
        dict(name=k, left_ms=x, right_ms=640 - x, text=t, latency_ms=i * 10.5)
        for i, ((k, x), t) in enumerate(
            zip(vp.ARMS.items(), ("same", "", "control", "same"), strict=True)
        )
    ]
    return dict(
        id="tune-1-002-0",
        clip=0,
        sha256="wave",
        start=0,
        end=3840,
        pcm_f32le_sha256="pcm",
        reads=reads,
    )


def observe(row):
    return vp.observation(
        row, "tune-1-002-0", dict(start=0, end=3840), "pcm", "wave", "same"
    )


@pytest.mark.parametrize(
    "key,value",
    [
        ("clip", False),
        ("clip", 1),
        ("sha256", "other"),
        ("id", "tune-1-003-0"),
        ("end", 3840.0),
        ("start", 1280),
        ("reads", []),
        ("pcm_f32le_sha256", "other"),
        ("extra", 0),
    ],
)
def test_exact_clip_identity(key, value):
    with pytest.raises(Invalid):
        observe(phase() | {key: value})


@pytest.mark.parametrize(
    "key,value",
    [
        ("text", None),
        ("name", "control"),
        ("left_ms", 280.0),
        ("right_ms", 280),
        ("latency_ms", True),
        ("latency_ms", float("nan")),
        ("latency_ms", -1),
        ("latency_ms", float("inf")),
        ("text", "x" * 16385),
        ("extra", 0),
    ],
)
def test_invalid_column(key, value):
    row = phase()
    row["reads"][1][key] = value
    with pytest.raises(Invalid):
        observe(row)


@pytest.mark.parametrize("column", [0, 3])
def test_unstable_reference_stops_before_scoring(column):
    data = phase()
    data["reads"][column]["text"] = "same "
    with pytest.raises(Invalid, match="vp2_unstable_reference"):
        observe(data)


@pytest.mark.parametrize(
    "arm,wanted", [("base", "same"), ("candidate", ""), ("control", "control")]
)
def test_same_first_read_even_when_candidate_empty(arm, wanted):
    row = phase()
    columns = {row["id"]: observe(row)}
    clips = [
        dict(kind=1, shadow="", shadow_ms=0),
        dict(kind=5, shadow="same", shadow_ms=500),
    ]
    events = [
        dict(id=k, clips=[c]) for c, k in zip(clips, ("other", row["id"]), strict=True)
    ]
    frozen = [
        dict(id=e["id"], reads=[{"text": "control"}, {"text": "same"}], **e["clips"][0])
        for e in events
    ]
    prior = copy.deepcopy((events, frozen))
    data = vp.variant(events, frozen, columns, arm)
    assert (events, frozen) == prior
    receipts = [json.loads(x) for x in data["reads.jsonl"].splitlines()]
    copies = [json.loads(x) for x in data["capture.jsonl"].splitlines()]
    assert receipts == [frozen[0], frozen[1] | dict(shadow=wanted)]
    assert copies == [
        events[0],
        events[1] | dict(clips=[clips[1] | dict(shadow=wanted)]),
    ]
    with pytest.raises(Invalid):
        vp.variant(events, frozen, columns, "repeat")


def test_input_location_and_seal(tmp_path):
    root = tmp_path.resolve()
    original = root / "original"
    data = b'{"check":1}\n'
    vp.save(original, data)
    with pytest.raises(FileExistsError):
        vp.save(original, b"replace")
    assert vp.checked(original, vp.sha(data)) == [{"check": 1}]
    assert original.stat().st_mode & 0o077 == 0
    fake = root / "alias"
    fake.symlink_to(original)
    with pytest.raises(Invalid):
        vp.checked(fake)
    with pytest.raises(Invalid):
        vp.checked(original, vp.sha(b"q"))
    for raw in (b'{"a":1,"a":2}\n', b'{"a":1e999}\n', b'{"a":42}'):
        original.write_bytes(raw)
        with pytest.raises(Invalid):
            vp.checked(original)


def test_polarity_and_full_text_are_independent():
    right = "Nexa apagá la luz"
    wrong = "Nexa prendé la luz"
    assert sc.lexical(right, right, right, "off")["agreement_correct"]
    assert sc.lexical(right, right, "", "off")["missing_verb"]
    assert sc.lexical(right, right, wrong, "off")["turbo_exact_disagreement"]
    assert sc.lexical(right, wrong, wrong, "off")["agreement_wrong"]
    assert sc.lexical(right, right, wrong, "off")["inverted_verb"]
    assert not sc.lexical(right, "", "", "off")["agreement_wrong"]


def test_total_includes_silent_requests_and_unpublished():
    cases = {
        k: dict(request=True, expected=label)
        for k, label in (("a", "off"), ("b", "off"), ("c", "room_off"))
    }
    inputs = (cases, [], [], {})
    frames = sc.decisions(
        inputs,
        {},
        {"cases": dict.fromkeys(cases, "wake"), "unsafe": [], "duplicates": []},
        "base",
    )
    counts = sc.summarize(cases, frames)
    assert counts["requests"] == {"waves": 3, "requested": 3}
    assert counts["request_off"]["waves"] == 2
    assert counts["request_room_off"]["waves"] == 1


def test_paired_loss_and_control_exposure_despite_equal_totals():
    cases = {
        "a": dict(request=True, expected="off"),
        "b": dict(request=True, expected="on"),
        "c": dict(request=False),
    }
    before = {"a": set(), "b": {"correct"}, "c": set()}
    after = {"a": {"correct"}, "b": set(), "c": {"matched_gate"}}
    delta = sc.changes(cases, before, after)
    assert delta == {
        "gain": ["a"],
        "gain_local_off": ["a"],
        "lost": ["b"],
        "new_control_exposure": ["c"],
        "added_matched_gate": ["c"],
    }
    assert set(sc.issues("tune", delta, {"candidate": {"at_budget": 0}})) == {
        "lost",
        "new_control_exposure",
    }
    with pytest.raises(Invalid):
        sc.changes(cases, before, {})
    after["a"] = {"unsafe", "duplicate", "inverted_verb"}
    delta = sc.changes(cases, before, after)
    flags = sc.issues("holdout", delta, {"candidate": {"at_budget": 1}})
    assert {
        "no_local_off_gain",
        "unsafe",
        "duplicate",
        "inverted_verb",
        "budget",
    } <= set(flags)


def test_inherited_inversion_blocks_without_counting_as_a_new_failure():
    rows = {"k": {"inverted_verb"}}
    delta = sc.changes({"k": {"request": True, "expected": "off"}}, rows, rows)
    assert delta == {"inverted_verb": ["k"], "inherited_inverted_verb": ["k"]}
    assert "inverted_verb" in sc.issues("tune", delta, {"candidate": {"at_budget": 0}})
    with pytest.raises(Invalid):
        sc.lexical("", "", "", None)


def test_budget_is_inclusive_and_control_cannot_rescue_the_candidate():
    a = observe(phase())
    a["candidate"]["latency_ms"] = 1800.0
    times = sc.times({"id": a})
    assert times["candidate"]["p99"] == 1800.0 and times["control"]["at_budget"] == 0
    assert sc.issues("guard", {}, times) == ["budget"]
    assert sc.issues("holdout", {}, times) == ["no_local_off_gain", "budget"]
