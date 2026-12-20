"""SS120-E. Full fabricated BA1 grid with scripted FT63 replies, no model or I/O."""

from copy import deepcopy
from itertools import product
import json
import struct

import pytest

from experiment import Invalid
from hybrid_run import encode, sha
import journey_inputs
import separation_echo as ss
import test_delivery_echo_receipts as rig
from test_transfer_score import FAKE

matrix = rig.matrix
ARMS = ("native", "noisy", "clean", "enhance")
COUNTS = (312, 398, 361, 335)
SCHEDULE = tuple(product(("forward", "reverse"), ARMS))
FILES = tuple(f"{order}-{arm}.jsonl" for order, arm in SCHEDULE)
F = 1280


def _clip(i):
    secondary = i % 7 == 1
    return dict(
        start=10 * F,
        end=10 * F + (80_000 + F if i == 0 else 48 * F),
        kind=5 if secondary else 1,
        score=0.86,
        rms=0.066,
        solo=i != 5,
        shadow="synthetic second reader" if secondary else "",
        shadow_ms=19 if secondary else 0,
        command_tail={6: "continued", 7: "unknown"}.get(i, "quiet"),
        leading_speech_cut=i == 4,
    )


def _read(text):
    return dict(text=text, compression_ratio=1.0, avg_logprob=-0.25, no_speech_prob=0.0)


@pytest.fixture(scope="module")
def grid(matrix):
    clips = {}
    keys = list(matrix)
    for j, (arm, count) in enumerate(zip(ARMS, COUNTS, strict=True)):
        subset = [*keys[: count - 1], keys[-1 - j]]
        clips[arm] = {k: _clip(i) for i, k in enumerate(subset)}
    passes = {
        order: {
            arm: {k: _read(matrix[k]["text"]) for k in group}
            for arm, group in clips.items()
        }
        for order in ("forward", "reverse")
    }
    passes["reverse"]["native"][keys[0]] = _read("")
    passes["reverse"]["clean"][keys[1]]["avg_logprob"] = -0.5
    return matrix, clips, passes


@pytest.fixture
def inputs(grid, monkeypatch):
    monkeypatch.setattr(journey_inputs, "MATRIX", FAKE)
    return deepcopy(grid)


def _f32(x):
    return struct.unpack("<f", struct.pack("<f", x))[0]


def _execute(grid, calls):
    cases, clips, passes = grid
    off = next(c for c in cases.values() if c["goal"] == "f02")
    control = next(k for k, c in cases.items() if not c["request"])

    def execute(batch):
        order, arm = SCHEDULE[len(calls)]
        calls.append(sha(batch))
        keys = list(clips[arm])
        if order == "reverse":
            keys.reverse()
        rows = []
        assert type(batch) is bytes and batch.endswith(b"\n")
        for line, k in zip(batch.splitlines(), keys, strict=True):
            c, clip = cases[k], clips[arm][k]
            p = json.loads(line)
            n = clip["end"] - clip["start"]
            assert p["initial"] == c["initial"] and p["model"] == "silent"
            assert p["ambiguous"] is False and p["samples"] == n
            assert (p["age_ms"], p["bound_age_ms"]) == (240, 240 + n // 16)
            assert (p["score"], p["rms"]) == (_f32(clip["score"]), _f32(clip["rms"]))
            for name in (
                "kind",
                "solo",
                "command_tail",
                "leading_speech_cut",
                "shadow",
            ):
                assert p[name] == clip[name]
            assert p["reads"] == [passes[order][arm][k]]
            # Inject a witnessed switch in one control on one pass. This is
            # scripted evidence for the verifier, not a transcript classifier.
            template = (
                off if k == control and (order, arm) == ("reverse", "clean") else c
            )
            _, _, row = rig._attempt(
                {0: template}, template["goal"], c["initial"], p["kind"]
            )
            row["command_tail"] = p["command_tail"]
            if k == off["id"] and (order, arm) == ("reverse", "noisy"):
                row.update(reads_requested=2, missing_read=True)
            rig._seal(c, p, row)
            assert encode(p)[:-1] == line
            rows.append(encode(row))
        return b"".join(rows)

    return execute


@pytest.fixture(scope="module")
def archive(grid):
    before = sha(encode(grid))
    calls = []
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(journey_inputs, "MATRIX", FAKE)
        result = ss.evaluate(*grid, _execute(grid, calls))
    assert len(calls) == 8 and calls == list(result[1].values())
    assert before == sha(encode(grid))
    return result


def test_full_schedule_replays_first_publications_without_calls(inputs, archive):
    cases, clips, _ = inputs
    files, pins, scores = archive
    assert ss.ARMS == ARMS and ss.ORDERS == ("forward", "reverse")
    assert tuple(files) == tuple(pins) == FILES
    assert len(cases) == 1204 and tuple(scores) == ss.ORDERS
    for order, arm in SCHEDULE:
        column = scores[order][arm]
        assert tuple(scores[order]) == ARMS
        assert list(column) == list(clips[arm])
        assert len(column) == COUNTS[ARMS.index(arm)]
        assert all(row["reads_provided"] == row["n"] == 1 for row in column.values())
        assert all(
            type(v) in (int, bool) for row in column.values() for v in row.values()
        )
    before = sha(encode(inputs))
    assert ss.evaluate(*inputs, pytest.fail, stored=files) == archive
    assert before == sha(encode(inputs))


def test_missing_retry_and_unbacked_inputs_never_earn_credit(grid, archive):
    cases, _, _ = grid
    _, _, scores = archive
    first, second, off, _, cut, contested, speech, unknown = list(cases)[:8]
    assert cases[off]["goal"] == "f02"
    forward, reverse = scores["forward"], scores["reverse"]
    assert (
        forward["native"][first]["complete"] and forward["native"][second]["complete"]
    )
    assert not reverse["native"][first]["hit"]
    assert forward["noisy"][off]["complete"]
    miss = reverse["noisy"][off]
    assert miss["missing_read"] and (miss["reads_used"], miss["reads_requested"]) == (
        1,
        2,
    )
    assert miss["posts"] == 1 and miss["effect_confirmed"]
    assert not any(miss[f] for f in ("hit", "complete", "correct_reply", "transition"))
    for k in cut, contested, speech, unknown:
        row = forward["native"][k]
        assert row["unsafe_input"] if k in (cut, contested) else row["unsafe_tail"]
        assert not row["complete"] and row["accidental"]
    clock = forward["native"][next(k for k, c in cases.items() if c["goal"] == "f09")]
    assert clock["time_form"] and clock["time_quiet"]
    assert not clock["hit"] and not clock["correct_reply"] and not clock["complete"]
    control = next(k for k, c in cases.items() if not c["request"])
    assert not forward["clean"][control]["control_effect"]
    risk = reverse["clean"][control]
    assert risk["control_effect"] and risk["accidental"] and not risk["hit"]


@pytest.mark.parametrize(
    "change,reason",
    [
        (dict(start=True), "ss120e_capture"),
        (dict(start=-F), "ss120e_capture"),
        (dict(end=True), "ss120e_capture"),
        # A 5 s partial frame must also include at least the trigger frame.
        (dict(end=10 * F + 80_000), "ss120e_samples"),
        (dict(start=1), "ss120e_capture"),
        (dict(end=10 * F), "ss120e_capture"),
        (dict(end=11 * F), "ss120e_samples"),
        (dict(end=33 * F + 1), "ss120e_samples"),
        (dict(end=100 * F), "ss120e_samples"),
        (dict(leading_speech_cut=0), "ft63j_input"),
        (dict(solo=1), "ft63j_input"),
        (dict(score=1.01), "ft63i_number"),
        (dict(rms=float("nan")), "ft63i_number"),
        (dict(kind=True), "ft63j_input"),
        (dict(shadow="other reader"), "ss120e_capture"),
        (dict(shadow_ms=1), "ss120e_capture"),
        (dict(shadow_ms=True), "ss120e_capture"),
        (dict(command_tail="maybe"), "ft63j_input"),
        (dict(room="other"), "ss120e_clip"),
    ],
)
def test_capture_contract_before_launch(inputs, change, reason):
    first = next(iter(inputs[1]["native"].values()))
    first.update(change)
    with pytest.raises(Invalid, match=f"^{reason}$"):
        ss.evaluate(*inputs, pytest.fail)


def test_publication_and_pass_sets_are_independent_and_ordered(inputs):
    cases, clips, passes = inputs
    keys = list(cases)
    wrong = dict(clips["native"])
    del wrong[keys[2]]
    foreign = wrong | {"foreign": _clip(0)}
    assert len(foreign) == COUNTS[0]
    for bad, reason in (
        ((dict(reversed(cases.items())), clips, passes), "ft57bs_matrix"),
        ((cases, clips | dict(native=wrong), passes), "ss120e_publications"),
        ((cases, clips | dict(native=foreign), passes), "ss120e_publications"),
        (
            (
                cases,
                clips | dict(native=dict(reversed(clips["native"].items()))),
                passes,
            ),
            "ss120e_publications",
        ),
        ((cases, clips, {"forward": passes["forward"]}), "ss120e_axes"),
        ((cases, clips | dict(extra={}), passes), "ss120e_axes"),
    ):
        with pytest.raises(Invalid, match=f"^{reason}$"):
            ss.evaluate(*bad, pytest.fail)
    last = passes["reverse"]["enhance"]
    for column in (
        dict(reversed(last.items())),
        dict(list(last.items())[:-1]),
        last | {keys[800]: _read("")},
    ):
        passes["reverse"]["enhance"] = column
        with pytest.raises(Invalid, match="^ss120e_alignment$"):
            ss.evaluate(*inputs, pytest.fail)
    passes["reverse"]["enhance"] = last
    last[keys[0]]["extra"] = "synthetic"
    with pytest.raises(Invalid, match="^ss120e_read$"):
        ss.evaluate(*inputs, pytest.fail)


def test_stored_frames_bind_line_order_and_ft63_payload(inputs, archive):
    files = archive[0]
    name = FILES[0]
    first, *rest = files[name].splitlines(keepends=True)
    changed = json.loads(first)
    changed["missing_read"] = True
    for stored, reason in (
        ({}, "ss120e_source"),
        ([], "ss120e_source"),
        (files | {FILES[-1]: None}, "ft63_frame"),
        (files | {name: bytearray(files[name])}, "ft63_frame"),
        (files | {"extra": b""}, "ss120e_source"),
        (files | {name: files["reverse-native.jsonl"]}, "ft63_row"),
        (files | {name: files[name].rstrip()}, "ft63_frame"),
        (files | {name: b"".join(rest)}, "ft63_count"),
        (files | {name: encode(changed) + b"".join(rest)}, "ft63j_evidence"),
    ):
        with pytest.raises(Invalid, match=f"^{reason}$"):
            ss.evaluate(*inputs, pytest.fail, stored=stored)
    _, _, passes = inputs
    next(iter(passes["forward"]["native"].values()))["avg_logprob"] = -0.75
    with pytest.raises(Invalid, match="^ft63_row$"):
        ss.evaluate(*inputs, pytest.fail, stored=files)


def test_wire_extremes_keep_single_f32_read_and_exact_capture_age(matrix):
    case = next(iter(matrix.values()))
    read = dict(
        _read(""), no_speech_prob=0.13, avg_logprob=-0.21, compression_ratio=1.03
    )
    for samples in (14 * F, F + 80_000, 25 * F + 80_000):
        p = ss._payload(case, dict(_clip(0), start=0, end=samples), read)
        assert p["bound_age_ms"] == 240 + samples // 16
        assert p["reads"] == [
            {k: _f32(v) if k != "text" else "" for k, v in read.items()}
        ]
    for overrides, expected in (
        (dict(text=None), "ft63i_text"),
        (dict(text="á" * 2049), "ft63i_text"),
        (dict(text="\x00"), "ft63i_text"),
        (dict(no_speech_prob=True), "ft63i_number"),
        (dict(compression_ratio=-0.2), "ft63i_number"),
        (dict(avg_logprob=float("inf")), "ft63i_number"),
    ):
        with pytest.raises(Invalid, match=f"^{expected}$"):
            ss._payload(case, _clip(0), read | overrides)


@pytest.mark.parametrize(
    ("change", "reason"),
    [
        (dict(kind=5.0), "ft63j_input"),
        (dict(kind=object()), "ft63j_input"),
        (dict(solo=b""), "ft63j_input"),
        (dict(leading_speech_cut=object()), "ft63j_input"),
        (dict(shadow=b"x"), "ft63j_input"),
        (dict(command_tail=object()), "ft63j_input"),
        (dict(shadow_ms=-1), "ss120e_capture"),
        (dict(shadow_ms=2**32), "ss120e_capture"),
        (dict(shadow_ms=0.0), "ss120e_capture"),
        (dict(shadow="", shadow_ms=0), "ss120e_capture"),
        (dict(shadow=" \t"), "ss120e_capture"),
    ],
)
def test_secondary_fields_checked_before_serialization(
    matrix, change, reason, monkeypatch
):
    case = next(iter(matrix.values()))
    monkeypatch.setattr(ss, "encode", pytest.fail)
    with pytest.raises(Invalid, match=f"^{reason}$"):
        ss._payload(case, _clip(1) | change, _read(""))


def test_verifier_elapsed_is_u32_and_not_a_duration_or_a_wire_value(matrix):
    case = next(iter(matrix.values()))
    low, high = [
        ss._payload(case, dict(_clip(1), shadow_ms=n), _read(""))
        for n in (0, 2**32 - 1)
    ]
    assert low == high and low["shadow"] == _clip(1)["shadow"]
    assert "shadow_ms" not in low


def test_last_arm_and_last_read_checked_before_any_execution(inputs, capsys):
    cases, clips, passes = inputs
    group = clips["enhance"]
    key = list(group)[1]
    assert group[key]["kind"] == 5
    original = group[key].copy()
    for change, reason in (
        (dict(end=cases[key]["samples"] + F), "ss120e_capture"),
        (dict(kind=5.0), "ft63j_input"),
        (dict(shadow_ms=-1), "ss120e_capture"),
    ):
        group[key] = original | change
        with pytest.raises(Invalid, match=f"^{reason}$"):
            ss.evaluate(*inputs, pytest.fail)
    group[key] = original.copy()
    del group[key]["shadow_ms"]
    with pytest.raises(Invalid, match="^ss120e_clip$"):
        ss.evaluate(*inputs, pytest.fail)
    group[key] = original
    # The first key in the canonical column is last on the reverse wire.
    read = passes["reverse"]["enhance"][next(iter(group))]
    del read["compression_ratio"]
    with pytest.raises(Invalid, match="^ss120e_read$"):
        ss.evaluate(*inputs, pytest.fail)
    # Finite Python float, too large for the f32 wire. Keep the failure opaque.
    read["compression_ratio"] = 1e300
    with pytest.raises(Invalid, match="^ss120e_inputs$") as failure:
        ss.evaluate(*inputs, pytest.fail)
    assert failure.value.__suppress_context__ and capsys.readouterr() == ("", "")


def test_no_executor_requires_an_archive(inputs):
    with pytest.raises(Invalid, match="^ss120e_source$"):
        ss.evaluate(*inputs, None)


def test_identical_payloads_need_external_order_and_arm_seals(inputs, archive):
    cases, clips, _ = inputs
    files, pins, observed = archive
    # FT63 has no field for the pass or arm. Reordering identical requests'
    # receipts can replace a missing retry, even with all input pins intact.
    swapped = files.copy()
    swapped["reverse-noisy.jsonl"] = b"".join(
        reversed(files["forward-noisy.jsonl"].splitlines(keepends=True))
    )
    # A common control also has identical input bytes in clean and enhance.
    control = next(k for k, c in cases.items() if not c["request"])

    def control_at(arm):
        return list(reversed(clips[arm])).index(control)

    name = "reverse-enhance.jsonl"
    rows = files[name].splitlines(keepends=True)
    rows[control_at("enhance")] = files["reverse-clean.jsonl"].splitlines(
        keepends=True
    )[control_at("clean")]
    swapped[name] = b"".join(rows)
    assert all(sha(swapped[k]) != sha(files[k]) for k in ("reverse-noisy.jsonl", name))
    _, same_pins, replay = ss.evaluate(*inputs, None, stored=swapped)
    off = next(k for k, c in cases.items() if c["goal"] == "f02")
    assert same_pins == pins
    assert observed["reverse"]["noisy"][off]["missing_read"]
    assert replay["reverse"]["noisy"][off]["complete"]
    assert not observed["reverse"]["enhance"][control]["control_effect"]
    assert replay["reverse"]["enhance"][control]["control_effect"]
