"""SS132-E. Invented geometry, clips and replies, with the actual VD86 matrix."""

from copy import deepcopy
import json

import pytest

import delivery_echo_run as echo
from experiment import Invalid
import fresh_detection as fresh
import fresh_matrix
from hybrid_run import encode, sha
import measure
import separation_echo as ss
import separation_rescue_echo as replay
import test_delivery_echo_receipts as rig
from test_separation_echo import _clip, _read
import voice_design_outcomes as vd

matrix = rig.matrix
ORDERS = ("forward", "reverse")
F = 1280


@pytest.fixture(scope="module")
def cases():
    rows = {}
    for j, source in enumerate(fresh_matrix.cases()):
        if j in (40, 126):
            continue
        start = 30 * F + source["seed"] % 4 * 320
        end = start + 44 * F
        for p, profile in enumerate(("near", "far", "overlap", "music")):
            slot = 4 * j + p
            k = fresh.label(slot)
            c = {
                f: v for f, v in source.items() if f not in ("language", "instruction")
            }
            rows[k] = dict(
                c,
                schema="nexa-synthetic-v1",
                source_id=source["id"],
                id=k,
                profile=profile,
                room="escritorio",
                named=measure.words(source["text"])[:1] == ["nexa"],
                initial=vd._policy(source)["initial"],
                action=bool(measure.expected_posts(source["expected"])),
                control=None if source["request"] else source["family"],
                slot=slot,
                samples=((end + F - 1) // F + 66) * F,
                onset=start,
                end=end,
                active_onset=start + 320,
                active_end=end - 640,
            )
    assert len(rows) == 1528
    return rows


def _trial(cases, keys):
    clips = {k: _clip(1 if i % 2 else 0) for i, k in enumerate(keys)}
    passes = {o: {k: _read(cases[k]["text"]) for k in keys} for o in ORDERS}
    passes["reverse"][keys[-1]]["text"] = ""
    return clips, passes


@pytest.fixture(scope="module")
def sample(cases):
    selected = {}
    for k, c in cases.items():
        selected.setdefault((c["goal"], c["named"]), k)
    assert len(selected) == 14
    keys = sorted(
        [*selected.values(), fresh.label(49), fresh.label(770), fresh.label(1535)]
    )
    return _trial(cases, keys)


def _double(cases, clips, passes, matrix, calls, *, risk=False):
    # Compare the entire outgoing payload and scores against registered FT63
    # controls, without using the SS132 adapter to construct the expected wire.
    actions = {}
    schedule = []
    for order in ORDERS:
        ordered = list(clips) if order == "forward" else list(reversed(clips))
        schedule.extend(
            (order, ordered[i : i + 512]) for i in range(0, len(ordered), 512)
        )

    def execute(batch):
        order, keys = schedule[len(calls)]
        replies = []
        assert batch.endswith(b"\n")
        calls.append((order, batch))
        for k, line in zip(keys, batch.splitlines(), strict=True):
            case = cases[k]
            clip = clips[k]
            ref, _, row = rig._attempt(
                matrix, case["goal"], case["initial"], clip["kind"]
            )
            # Policy and initial state agree, but the observation is VD86's.
            ref.update({n: case[n] for n in ("samples", "onset", "end")})
            payload = ss._payload(ref, clip, passes[order][k])
            if risk and not case["request"]:
                _, _, row = rig._attempt(matrix, "f02", case["initial"], clip["kind"])
            row["command_tail"] = payload["command_tail"]
            if risk and case["goal"] == "f01":
                row.update(reads_requested=2, missing_read=True)
            rig._seal(ref, payload, row)
            key = ref["id"]
            actions[order, k] = echo.evaluate(encode(row), {key: ref}, {key: payload})[
                key
            ]
            rig._seal(case, payload, row)
            assert encode(payload)[:-1] == line
            replies.append(encode(row))
        return b"".join(replies)

    return execute, actions


@pytest.fixture(scope="module")
def archive(cases, sample, matrix):
    calls = []
    execute, expected = _double(cases, *sample, matrix, calls)
    before = sha(encode([cases, sample]))
    result = replay.evaluate(cases, *sample, execute)
    assert before == sha(encode([cases, sample]))
    assert [o for o, _ in calls] == list(ORDERS)
    files, inputs, scores = result
    assert list(files) == list(inputs) == ["forward.jsonl", "reverse.jsonl"]
    assert inputs == {o + ".jsonl": sha(b) for o, b in calls}
    assert list(scores) == list(ORDERS)
    for order in ORDERS:
        assert list(scores[order]) == list(sample[0])
        assert scores[order] == {k: expected[order, k] for k in sample[0]}
    return result


def test_all_policies_and_named_and_unnamed_controls_round_trip(cases, sample, archive):
    files, _, scores = archive
    assert replay.evaluate(cases, *sample, pytest.fail, stored=files) == archive
    for k, row in scores["forward"].items():
        c = cases[k]
        assert row["reads_provided"] == 1 and row["multi_rate"] == (
            sample[0][k]["kind"] == 5
        )
        assert all(type(v) in (int, bool) for v in row.values())
        assert row["control"] is not c["request"]
        assert row["hit"] == (c["request"] and c["goal"] != "f09")
        assert row["confirmed"] == c["action"]
        assert not row["accidental"]
    assert {
        cases[k]["named"] for k, r in scores["forward"].items() if r["control"]
    } == {True, False}
    assert {cases[k]["split"] for k in sample[0]} == {"design", "evaluation"}


def test_real_batch_boundary_keeps_global_reverse_and_seals(cases, matrix):
    keys = list(cases)[:513]
    clips, passes = _trial(cases, keys)
    calls = []
    execute, _ = _double(cases, clips, passes, matrix, calls)
    result = replay.evaluate(cases, clips, passes, execute)
    files, inputs, scores = result
    assert [(o, b.count(b"\n")) for o, b in calls] == [
        (o, n) for o in ORDERS for n in (512, 1)
    ]
    for order in ORDERS:
        assert list(scores[order]) == keys
        assert inputs[order + ".jsonl"] == sha(
            b"".join(b for o, b in calls if o == order)
        )
    assert replay.evaluate(cases, clips, passes, None, stored=files) == result


def test_no_credit_for_unavailable_reread_or_contested_actuation(cases, sample, matrix):
    clips, passes = deepcopy(sample)
    for i, field in enumerate(
        (
            dict(leading_speech_cut=True),
            dict(solo=False),
            dict(command_tail="continued"),
            dict(command_tail="unknown"),
        ),
        start=1,
    ):
        clips[list(clips)[i]].update(field)
    execute, expected = _double(cases, clips, passes, matrix, [], risk=True)
    _, _, scores = replay.evaluate(cases, clips, passes, execute)
    for order in ORDERS:
        rows = scores[order]
        assert rows == {k: expected[order, k] for k in clips}
        assert rows[fresh.label(0)]["missing_read"] and not rows[fresh.label(0)]["hit"]
        for k in list(clips)[1:5]:
            assert rows[k]["accidental"] and not rows[k]["hit"]
        for k, r in rows.items():
            if not cases[k]["request"]:
                assert r["control_effect"] and r["accidental"] and not r["hit"]


def test_alias_and_order_include_the_eight_unavailable_slots(cases, sample):
    moved = cases.copy()
    moved[fresh.label(160)] = moved.pop(fresh.label(164))
    for bad in (dict(reversed(cases.items())), moved, dict(list(cases.items())[:-1])):
        with pytest.raises(Invalid, match="^ss132e_population$"):
            replay.evaluate(bad, *sample, pytest.fail)


@pytest.mark.parametrize(
    ("change", "reason"),
    [
        (dict(native_order="forward"), "labels"),
        (dict(text="fixture"), "labels"),
        (dict(initial="on_on"), "labels"),
        (dict(source_id="vd86-v0-00"), "labels"),
        (dict(profile="near"), "labels"),
        (dict(split="blind"), "labels"),
        (dict(control=None), "labels"),
        (dict(request=0), "labels"),
        (dict(slot=1534.0), "labels"),
        (dict(goal="f02"), "labels"),
        (dict(room="living"), "labels"),
        (dict(samples=12300), "marks"),
        (dict(active_onset=True), "marks"),
        (dict(active_end=50000), "marks"),
        (dict(end=100 * F), "marks"),
        (dict(active_onset=30 * F + 5 * 320), "profiles"),
    ],
)
def test_even_unselected_positions_must_match_matrix(cases, sample, change, reason):
    k = fresh.label(1534)
    assert k not in sample[0]
    with pytest.raises(Invalid, match=f"^ss132e_{reason}$"):
        replay.evaluate(cases | {k: cases[k] | change}, *sample, pytest.fail)


def test_both_passes_validated_before_first_call(cases, sample):
    clips, passes = sample
    back = passes["reverse"]
    other = dict(reversed(back.items()))
    for wrong, tapes in (
        (dict(reversed(clips.items())), passes),
        (clips | {fresh.label(504): _clip(0)}, passes),
        ({}, {o: {} for o in ORDERS}),
        (clips, {"forward": passes["forward"]}),
        (clips, passes | {"reverse": other}),
        (clips, passes | {"reverse": {"extra": _read("")} | back}),
    ):
        with pytest.raises(Invalid, match="^ss132e_alignment$"):
            replay.evaluate(cases, wrong, tapes, pytest.fail)
    last = next(iter(back))
    for change, reason in (
        (dict(text="\0"), "ft63i_text"),
        (dict(score=1.0), "ss120e_read"),
        (dict(no_speech_prob=float("nan")), "ft63i_number"),
    ):
        wrong = passes | {"reverse": back | {last: back[last] | change}}
        with pytest.raises(Invalid, match=f"^{reason}$"):
            replay.evaluate(cases, clips, wrong, pytest.fail)
    for change, reason in (
        (dict(kind=1.0), "ft63j_input"),
        (dict(start=True), "ss120e_capture"),
        (dict(end=500 * F), "ss120e_capture"),
        (dict(arm="clean"), "ss120e_clip"),
        (dict(command_tail="other"), "ft63j_input"),
    ):
        with pytest.raises(Invalid, match=f"^{reason}$"):
            replay.evaluate(
                cases, clips | {last: clips[last] | change}, passes, pytest.fail
            )


def test_source_and_wire_rejections(cases, sample, archive):
    files = archive[0]
    name = "forward.jsonl"
    raw = files[name]
    for wrong in (None, {name: raw}, files | {"extra": raw}):
        with pytest.raises(Invalid, match="^ss132e_source$"):
            replay.evaluate(cases, *sample, None, stored=wrong)
    lines = raw.splitlines(keepends=True)
    first = json.loads(lines[0])
    rest = b"".join(lines[1:])

    def corrupt(**changes):
        return encode(first | changes) + rest

    for bad, reason in (
        (raw[:-1], "ft63_frame"),
        (bytearray(raw), "ft63_frame"),
        (raw + b"\r\n", "ft63_frame"),
        (rest, "ft63_count"),
        (raw + lines[0], "ft63_count"),
        (lines[1] + lines[0] + b"".join(lines[2:]), "ft63_row"),
        (files["reverse.jsonl"], "ft63_row"),
        (b'{"key":"a","key":"b"}\n' + rest, "ft63_record"),
        (corrupt(input_sha256="0" * 64), "ft63_row"),
        (corrupt(reason=1), "ft63j_turn"),
        (corrupt(shadow="unexpected"), "fj1_fields"),
        (corrupt(confirmed=1), "ft63j_evidence"),
        (corrupt(reads_used=2), "ft63j_evidence"),
    ):
        with pytest.raises(Invalid, match=f"^{reason}$"):
            replay.evaluate(cases, *sample, pytest.fail, stored=files | {name: bad})


def test_seals_bind_distinct_payloads_but_not_arm_or_order(cases, sample, archive):
    files = archive[0]
    f = files["forward.jsonl"].splitlines(keepends=True)
    r = files["reverse.jsonl"].splitlines(keepends=True)
    assert f[0] == r[-1] and f[-1] != r[0]
    # A missing tail, changed read or offset-independent field cannot reuse
    # the original signed response. Identical stimuli need outer order seals.
    f[-1] = r[0]
    with pytest.raises(Invalid, match="^ft63_row$"):
        replay.evaluate(
            cases, *sample, None, stored=files | {"forward.jsonl": b"".join(f)}
        )


def test_two_profiles_with_identical_wire_fields_cannot_exchange_identities(
    cases, matrix
):
    keys = [fresh.label(0), fresh.label(1)]
    clips, passes = _trial(cases, keys)
    clips[keys[1]] = clips[keys[0]].copy()
    calls = []
    execute, _ = _double(cases, clips, passes, matrix, calls)
    files, _, _ = replay.evaluate(cases, clips, passes, execute)
    left, right = map(json.loads, calls[0][1].splitlines())
    assert left.pop("key") != right.pop("key") and left == right
    name = "forward.jsonl"
    lines = files[name].splitlines(keepends=True)
    with pytest.raises(Invalid, match="^ft63_row$"):
        replay.evaluate(
            cases, clips, passes, None, stored=files | {name: lines[1] + lines[0]}
        )


def test_no_fallback_when_a_registered_class_is_unavailable(cases, sample, monkeypatch):
    monkeypatch.setattr(replay, "_grid", lambda _split: ())
    with pytest.raises(Invalid, match="^ss132e_control$"):
        replay.evaluate(cases, *sample, pytest.fail)
