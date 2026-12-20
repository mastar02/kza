"""LP154-I. Synthetic FT97 receipts, sparse positions and a little-endian reader."""

from copy import deepcopy
import struct

import numpy as np
import pytest

from experiment import Invalid
from hybrid_run import encode, sha
import onset_evidence as ft97
import sealed_frames as lab
from test_dual_phase_events import publish
import test_onset_evidence as fixtures

F = 1280


def _unpack(block, i, slot, event, activity):
    assert type(block) is bytes
    assert struct.unpack_from("<II", block) == (i, event["frames"])
    end = 8 + event["frames"] * 16
    assert len(block) == end + 2 * slot[1].size
    assert list(struct.iter_unpack("<4f", block[8:end])) == [
        (vad, rms, p, s)
        for (vad, rms), (p, s, _) in zip(
            activity["activity"], event["trace"], strict=True
        )
    ]
    units = np.frombuffer(block, dtype="<i2", offset=end)
    assert np.array_equal(units.astype("<f4") / 32768, slot[1])


@pytest.mark.parametrize(
    "suite,total,available",
    [("ba1", 1204, 1204), ("vd54", 240, 236), ("vd86", 1536, 7)],
)
def test_sealed_replay(tmp_path, monkeypatch, suite, total, available):
    root = tmp_path.resolve()
    if suite == "ba1":
        seal, pins = fixtures._ba1(root, monkeypatch)
    elif suite == "vd54":
        seal, pins = fixtures._vd54(root, monkeypatch)
    else:
        seal, pins = fixtures._vd86(root)
    pin = ft97.evaluate(root, suite, seal, pins)
    slots, events, activities, summary = lab.verified(root, suite, pin)
    assert sha(encode(summary)) == pin
    assert summary["groups"]["all"]["readable"] == available
    stream = lab.blocks(suite, slots, events, activities)
    wire = bytearray(next(stream))
    assert wire == struct.pack("<8sII", b"LP154v1\0", total, available)
    for i, slot in enumerate(slots):
        if slot[1] is not None:
            block = next(stream)
            _unpack(block, i, slot, events[i], activities[i])
            wire.extend(block)
    assert next(stream, None) is None

    # Preserve the actual FT97 reader and LP154 packer. The miniature VD86
    # fixture is a valid FT97 schedule but lacks the required 1528 waves.
    with monkeypatch.context() as mp:
        mp.setitem(lab._STREAMS, suite, (len(wire), sha(wire)))
        if suite == "vd86":
            with pytest.raises(Invalid, match="lp156_stream"):
                lab.sealed_stream(root, suite, pin)
            # Exercise all seven fixture waves after enforcing the refusal
            # above. Only the external schedule and stream pin are simulated.
            mp.setitem(
                lab._HOLES,
                suite,
                tuple(i for i, (_, pcm, _) in enumerate(slots) if pcm is None),
            )
        result = lab.sealed_stream(root, suite, pin)
        assert type(result) is bytes and result == wire
        with pytest.raises(Invalid, match="lp156_stream"):
            lab.sealed_stream(root, suite, "0" * 64)

    # The result is authenticated by reconstruction, even if an altered
    # report is supplied with a matching new hash.
    report = root / f"ft97-{suite}" / "summary.json"
    bad = encode(dict(summary, eligible_positions=[0]))
    report.write_bytes(bad)
    with pytest.raises(Invalid, match="ft97_report"):
        lab.verified(root, suite, sha(bad))

    if suite != "ba1":
        hole = next(i for i, s in enumerate(slots) if s[1] is None)
        present = next(i for i, s in enumerate(slots) if s[1] is not None)
        for observations in (events, activities):
            assert observations[present] is not None
            observations[hole] = observations[present]
            with pytest.raises(Invalid, match="lp154_hole"):
                lab.blocks(suite, slots, events, activities)
            observations[hole] = None
        if suite == "vd54":
            _vd54_bounds(slots.copy(), events.copy(), activities.copy())
            events[0]["id"] = activities[0]["id"] = ft97.adapter.label(240)
        else:
            c, x, m = slots[present]
            slots[present] = c, x, dict(m, pcm_sha256=m["sha256"])
            with pytest.raises(Invalid, match="vd86w_pcm"):
                lab.blocks(suite, slots, events, activities)
            slots[present] = c, x, m
            slots[hole][2]["slot"] += 1
        with pytest.raises(Invalid):
            lab.blocks(suite, slots, events, activities)


@pytest.fixture(scope="module")
def design(tmp_path_factory):
    root = tmp_path_factory.mktemp("lp156-synthetic").resolve()
    with pytest.MonkeyPatch.context() as mp:
        seal, pins = fixtures._vd54(root, mp)
        return ft97.verified(root, "vd54", seal, pins)[:3]


def test_vd54_identity_and_raw_pcm_digest(design):
    slots, events, activities = map(list, design)
    case, x, m = slots[0]
    # Independently check the original S16LE payload, not the WAV, its F32
    # expansion, or a later command clip.
    codes = (x * 32768).astype("<i2").tobytes()
    assert sha(codes) == m["pcm_sha256"] != m["sha256"]
    assert sha(ft97.to_wave(codes)) == m["sha256"]
    slots[0] = case, x, dict(m, pcm_sha256=m["sha256"])
    with pytest.raises(Invalid, match="ft97_pcm"):
        lab.blocks("vd54", slots, events, activities)

    for change in (
        dict(status="missing"),
        dict(profile="far"),
        dict(wav="other.wav"),
        dict(active_onset=m["onset"] - 1),
        dict(active_end=m["end"] + 1),
        dict(active_end=m["active_onset"]),
    ):
        slots[0] = case, x, dict(m, **change)
        with pytest.raises(Invalid, match="lp154_vd54"):
            lab.blocks("vd54", slots, events, activities)
    slots[0] = dict(case, seed=case["seed"] + 1), x, m
    with pytest.raises(Invalid, match="lp154_vd54"):
        lab.blocks("vd54", slots, events, activities)
    slots[0] = case, x, m
    absent = slots[90][0]
    slots[90] = absent, None, m
    with pytest.raises(Invalid, match="lp154_hole"):
        lab.blocks("vd54", slots, events, activities)


def test_vd54_unknown_mark(design):
    slots, events, activities = map(list, design)
    case, x, m = slots[0]
    slots[0] = case, x, dict(m, unregistered=True)
    with pytest.raises(Invalid, match="lp154_vd54"):
        lab.blocks("vd54", slots, events, activities)


@pytest.mark.parametrize("move", [True, False])
def test_vd54_hole_identity_even_with_correct_count(design, move):
    slots, events, activities = map(list, design)
    case, x, m = slots[0]
    # Either shift a hole, keeping exactly 236 readable slots, or add one.
    # Bind the replacement to its new alias on both input channels.
    if move:
        absent = slots[90][0]
        slots[90] = absent, x, dict(m, wav=f"forward-{absent['id']}-near.wav")
        for rows in events, activities:
            rows[90] = dict(rows[0], id=ft97.adapter.label(90))
    slots[0] = case, None, None
    events[0] = activities[0] = None
    with pytest.raises(Invalid, match="lp154_twins"):
        lab.blocks("vd54", slots, events, activities)


def _vd54_bounds(slots, events, activities):
    case, _, marks = slots[0]
    for count in (187, 188):
        units = np.full(count * F, 4096, "<i2")
        key = ft97.adapter.label(0)
        (c, x, _), events[0], activities[0] = _entry({"id": key}, units)
        m = dict(marks, samples=x.size, sha256=c["sha256"], pcm_sha256=sha(units))
        slots[0] = case, x, m
        if count == 187:
            stream = lab.blocks("vd54", slots, events, activities)
            next(stream)
            assert len(next(stream)) == 481720
        else:
            with pytest.raises(Invalid, match="lp154_pcm"):
                lab.blocks("vd54", slots, events, activities)


def _entry(case, units):
    raw = units.tobytes()
    pcm = units.astype("<f4") / 32768
    pcm.setflags(write=False)
    c = dict(
        case, samples=pcm.size, onset=0, end=pcm.size, sha256=sha(ft97.to_wave(raw))
    )
    event = fixtures.idle(c)
    act = fixtures._activity(pcm, c["id"], c["sha256"])
    return (c, pcm, c), event, act


@pytest.fixture(scope="module")
def bank():
    rows = []
    for split in ft97.prefix.SPLITS:
        for case in fixtures._manifest(split):
            case.update(ft97.prefix.inputs.fj._annotation(case))
            rows.append(_entry(case, np.full(F, len(rows) + 1, dtype="<i2")))
    return tuple(zip(*rows, strict=True))


@pytest.fixture
def inputs(bank):
    slots, events, acts = map(list, bank)
    first = slots[0][0].copy()
    slots[0] = (first, slots[0][1], first)
    events[0], acts[0] = deepcopy((events[0], acts[0]))
    return slots, events, acts


@pytest.mark.parametrize("amount", [1, 312])
def test_case_format_s16_codes_and_frame_order_are_frozen(inputs, amount):
    slots, events, acts = inputs
    codes = np.resize(np.array([-32768, 32767, -1, 0, 1], "<i2"), amount * F)
    slots[0], events[0], acts[0] = _entry(slots[0][0], codes)
    data = slots[0][1]
    owner = data.copy()
    view = owner.view()
    view.setflags(write=False)
    slots[0] = (slots[0][0], view, slots[0][2])
    events[0]["trace"][0] = [0.125, 1.0, 17.75]
    events[0].update(peak=0.125, secondary=1.0, max_wake_ms=17.75)
    acts[0]["activity"][0][0] = 0.75
    expected = b"".join(
        struct.pack("<4f", *levels, *trace[:2])
        for levels, trace in zip(acts[0]["activity"], events[0]["trace"], strict=True)
    )
    stream = lab.blocks("ba1", *inputs)
    # Both before and after taking the header, input changes must be inert.
    owner.fill(0.0)
    events[0]["trace"][0][1] = 0.0
    assert next(stream) == b"LP154v1\0\xb4\x04\0\0\xb4\x04\0\0"
    acts[0]["activity"][0][0] = 0.0
    slots.clear()
    first = next(stream)
    assert first == struct.pack("<II", 0, amount) + expected + codes.tobytes()
    assert len(first) == 8 + amount * 2576


@pytest.mark.parametrize(
    "which",
    [
        "slots",
        "events",
        "activities",
        "reorder",
        "alias",
        "cohort",
        "request",
        "profile",
        "text",
        "split",
        "empty",
        "new_key",
        "key",
        "null",
        "late",
        "digest",
        "wav",
        "geometry",
    ],
)
def test_no_header_for_incomplete_or_misbound_inputs(inputs, which):
    slots, events, acts = inputs
    case = slots[0][0]
    if which in ("slots", "events", "activities"):
        {"slots": slots, "events": events, "activities": acts}[which].pop()
    elif which == "reorder":
        for rows in inputs:
            rows[0], rows[1] = rows[1], rows[0]
    elif which == "alias":
        case["id"] = events[0]["id"] = acts[0]["id"] = slots[1][0]["id"]
    elif which in ("profile", "text", "split", "request", "cohort"):
        case[which] = "CANARY"
    elif which == "empty":
        slots[0] = (case, None, case)
        events[0] = acts[0] = None
    elif which == "new_key":
        acts[0]["canary"] = True
    elif which == "key":
        events[0]["canary"] = "CANARY"
    elif which == "null":
        events[0] = None
    elif which == "late":
        acts[-1] = None
    elif which == "digest":
        acts[0]["sha256"] = "0" * 64
    elif which == "wav":
        acts[0]["sha256"] = events[0]["sha256"] = case["sha256"] = "0" * 64
    elif which == "geometry":
        case["end"] = F + 1
    with pytest.raises(Invalid) as failure:
        lab.blocks("ba1", *inputs)
    assert "CANARY" not in str(failure.value)


@pytest.mark.parametrize(
    "which",
    [
        "float64",
        "big",
        "writable",
        "rank",
        "stride",
        "empty",
        "too_long",
        "partial",
        "nan",
        "same_rms",
    ],
)
def test_invalid_pcm(inputs, which):
    slots, events, acts = inputs
    case, x, _ = slots[0]
    if which == "too_long":
        slots[0], events[0], acts[0] = _entry(case, np.zeros(313 * F, "<i2"))
    else:
        bad = {
            "float64": x.astype("<f8"),
            "big": x.astype(">f4"),
            "writable": x.copy(),
            "rank": x[None],
            "stride": x[::-1],
            "empty": x[:0],
            "partial": x[:-1],
        }.get(which, x.copy())
        if which in ("nan", "same_rms"):
            bad[-1] = float("nan") if which == "nan" else -x[-1]
        if which != "writable":
            bad.setflags(write=False)
        slots[0] = (case, bad, case)
    with pytest.raises(Invalid):
        lab.blocks("ba1", *inputs)


@pytest.mark.parametrize(
    "value,reason",
    [(-0.0, "ft97_pcm"), (0.5 / 32768, "not_pcm16"), (-0.5 / 32768, "not_pcm16")],
)
def test_pcm_zero_and_half_unit_keep_truncated_codes_and_rms(inputs, value, reason):
    slots, events, acts = inputs
    (case, zero, _), events[0], acts[0] = _entry(slots[0][0], np.zeros(F, "<i2"))
    x = zero.copy()
    x[-1] = value
    x.setflags(write=False)
    assert not np.array_equal(x.view("<u4"), zero.view("<u4"))
    # Even a truncating reader would get identical S16 codes, hash and RMS.
    codes = (x * 32768).astype("<i2")
    assert not codes.any() and sha(ft97.to_wave(codes.tobytes())) == case["sha256"]
    assert acts[0]["activity"] == [[0.0, 0.0]]
    slots[0] = case, x, case
    with pytest.raises(Invalid, match=reason):
        lab.blocks("ba1", *inputs)


@pytest.mark.parametrize(
    "column,value,reason",
    [
        (0, False, "ft97_level"),
        (0, 0, "ft97_level"),
        (0, 1, "ft97_level"),
        (0, 1.125, "ft97_level"),
        (0, 0.3, "ft97_level"),
        (0, float("nan"), "ft97_level"),
        (0, -0.0, "lp154_score"),
        (1, -0.0, "ft97_level"),
        (1, 0, "ft97_level"),
        (1, False, "ft97_level"),
        (1, float("nan"), "ft97_level"),
        (1, float("inf"), "ft97_level"),
        (1, 1e-50, "ft97_level"),
        (1, 0.5, "ft97_level"),
        (2, -0.1, "bad_capture"),
        (2, True, "bad_capture"),
        (3, None, "bad_capture"),
        (2, float("nan"), "bad_capture"),
        (3, float("nan"), "bad_capture"),
        (3, float("inf"), "bad_capture"),
        (3, 1.5, "bad_capture"),
        (2, 0, "lp154_score"),
        (3, 1, "lp154_score"),
        (2, 0.1, "lp154_score"),
        (3, 0.1, "lp154_score"),
        (2, -0.0, "lp154_score"),
        (3, -0.0, "lp154_score"),
        (4, -1.0, "invalid_trace"),
        (4, 1e100, "lp154_clock"),
    ],
)
def test_malformed_frame_or_invalid_clock(inputs, column, value, reason):
    slots, events, acts = inputs
    slots[0], events[0], acts[0] = _entry(slots[0][0], np.zeros(F, "<i2"))
    if column < 2:
        acts[0]["activity"][0][column] = value
    else:
        events[0]["trace"][0][column - 2] = value
        events[0][("peak", "secondary", "max_wake_ms")[column - 2]] = value
    with pytest.raises(Invalid, match=reason):
        lab.blocks("ba1", *inputs)


@pytest.mark.parametrize(
    "field,value,reason",
    [
        ("trace", [], "bad_capture"),
        ("trace", [[0.0, 0.0]], "bad_capture"),
        ("trace", [[0.0, 0.0, 1.0, 0.0]], "bad_capture"),
        ("frames", True, "bad_capture"),
        ("peak", 0.5, "invalid_trace"),
        ("activity", [], "ft97_pcm"),
        ("activity", [[0.0]], "ft97_level"),
        ("activity", [[0.0, 1 / 32768, 0.0]], "ft97_level"),
    ],
)
def test_frame_shape_and_maxima(inputs, field, value, reason):
    _, events, acts = inputs
    target = acts if field == "activity" else events
    target[0][field] = value
    with pytest.raises(Invalid, match=reason):
        lab.blocks("ba1", *inputs)


def _summary(root):
    root.chmod(0o700)
    folder = root / "ft97-ba1"
    folder.mkdir(mode=0o700)
    return folder, dict(
        schema="nexa-synthetic-ft97-v1",
        suite="ba1",
        synthetic_only=True,
        production_authorized_by_report=False,
        seal="c" * 64,
        activity={
            k + ".jsonl": str(i) * 64
            for i, k in enumerate(("tune", "holdout", "guard"))
        },
    )


@pytest.mark.parametrize(
    "bad",
    [
        "suite",
        "schema",
        "authority",
        "synthetic",
        "extra",
        "missing",
        "wrong_pin",
        "no_pin",
        "seal",
        "activity",
        "nested_pin",
        "files",
    ],
)
def test_invalid_receipt_never_drives_a_read(tmp_path, monkeypatch, bad):
    root = tmp_path.resolve()
    folder, summary = _summary(root)
    if bad in ("suite", "schema", "seal", "activity"):
        summary[bad] = "CANARY"
    elif bad == "nested_pin":
        summary["activity"]["tune.jsonl"] = "T" * 64
    elif bad == "authority":
        summary["production_authorized_by_report"] = 0
    elif bad == "synthetic":
        summary["synthetic_only"] = 1
    elif bad == "extra":
        summary["activity"]["extra.jsonl"] = "c" * 64
    elif bad == "missing":
        del summary["activity"]["holdout.jsonl"]
    elif bad == "files":
        fixtures._write(folder, "extra", b"extra")
    pin = fixtures._write(folder, "summary.json", encode(summary))
    if bad == "wrong_pin":
        pin = "a" * 64
    elif bad == "no_pin":
        pin = None
    monkeypatch.setattr(
        ft97, "verified", lambda *a, **k: pytest.fail("untrusted input")
    )
    with pytest.raises(Invalid) as failure:
        lab.verified(root, "ba1", pin)
    assert "CANARY" not in str(failure.value)


def test_supplied_order_and_summary_replacement_during_rebuild(tmp_path, monkeypatch):
    root = tmp_path.resolve()
    folder, summary = _summary(root)
    raw = encode(summary)
    pin = fixtures._write(folder, "summary.json", raw)
    calls = []

    def reader(*args, verify):
        calls.append((*args, verify))
        # Identical bytes at a new inode are also a change.
        fixtures._write(folder, "replacement", raw)
        (folder / "replacement").replace(folder / "summary.json")
        return [], [], [], summary

    monkeypatch.setattr(ft97, "verified", reader)
    with pytest.raises(Invalid, match="lp154_changed"):
        lab.verified(root, "ba1", pin)
    assert calls == [
        (root, "ba1", summary["seal"], ["0" * 64, "1" * 64, "2" * 64], pin)
    ]


@pytest.mark.parametrize("other", ["BA1", "ba1/", "../vd54", "other", None, []])
def test_only_closed_suite_names(tmp_path, other):
    with pytest.raises(Invalid):
        lab.verified(tmp_path, other, "0" * 64)
    with pytest.raises(Invalid):
        lab.blocks(other, [], [], [])


def test_publication_preserves_full_wave_but_omits_text_and_time(inputs):
    slots, events, acts = inputs
    slots[0], events[0], acts[0] = _entry(slots[0][0], np.full(F * 80, 4096, "<i2"))
    clip = publish(events[0])
    stream = lab.blocks("ba1", *inputs)
    next(stream)
    first = next(stream)
    _unpack(first, 0, slots[0], events[0], acts[0])
    assert clip["shadow"].encode() not in first
    clip.update(shadow="CANARY", shadow_ms=18)
    events[0]["trace"][0][2] = events[0]["max_wake_ms"] = 4.0
    again = lab.blocks("ba1", *inputs)
    next(again)
    assert next(again) == first
    clip["rms"] = 0.1
    with pytest.raises(Invalid):
        lab.blocks("ba1", *inputs)


def test_vd54_real_mark_fields_include_the_replica_diagnostics():
    case = lab.voice_design_matrix.cases()[0]
    raw = np.full(lab.mix.NATIVE_FRAME, 0.03125, "<f4")
    record = dict(status="ok", stop=[1], samples=raw.size, sha256=sha(raw))
    marks, wav = ft97.bank._wave(case, raw, record, "forward", "near")
    assert marks["status"] == "ok"
    assert sha(wav) == marks["sha256"]
    assert sha(wav[44:]) == marks["pcm_sha256"]
    assert sha(raw) == marks["raw_sha256"]
    rows = [dict(id=case["id"], marks=marks.copy()) for _ in range(480)]
    ft97.bank._compare(rows)
    assert rows[0]["marks"].keys() == lab._VD54_MARKS


@pytest.mark.parametrize(
    "suite,slots,holes,frames,digest",
    [
        (
            "ba1",
            1204,
            (),
            156963,
            "963cf00b5672dbd0e47a41cea7e52a8ebadc775974655cfd945d817c43e95448",
        ),
        (
            "vd54",
            240,
            (90, 91, 144, 145),
            32578,
            "70333a31d46e4b67fc50f432a95d8419a472d64c5e5fae597381512eacf23386",
        ),
        (
            "vd86",
            1536,
            (160, 161, 162, 163, 504, 505, 506, 507),
            213428,
            "4fb69b0b271134ca9b92a7253515c9e0b8e6e5ef058e99b03d653b3c490158c9",
        ),
    ],
)
def test_bank_envelope_checks_exact_positions_before_packing(
    monkeypatch, tmp_path, suite, slots, holes, frames, digest
):
    assert lab.__all__ == ("sealed_stream",)
    assert lab._STREAMS[suite] == (
        16 + 8 * (slots - len(holes)) + 2576 * frames,
        digest,
    )
    schedule = [(None, None if i in holes else object(), None) for i in range(slots)]
    calls = []

    def pack(*args):
        calls.append(True)
        return iter((b"test", b"fixture"))

    monkeypatch.setattr(lab, "verified", lambda *_: (schedule, [], [], {}))
    monkeypatch.setattr(lab, "blocks", pack)
    monkeypatch.setitem(lab._STREAMS, suite, (11, sha(b"testfixture")))
    assert lab.sealed_stream(tmp_path, suite, "1" * 64) == b"testfixture"
    last = schedule.pop()
    with pytest.raises(Invalid, match="lp156_stream"):
        lab.sealed_stream(tmp_path, suite, "1" * 64)
    schedule.extend([last, last])
    with pytest.raises(Invalid, match="lp156_stream"):
        lab.sealed_stream(tmp_path, suite, "1" * 64)
    schedule.pop()
    if holes:
        schedule[0], schedule[holes[-1]] = schedule[holes[-1]], schedule[0]
    else:
        schedule[0] = (None, None, None)
    with pytest.raises(Invalid, match="lp156_stream"):
        lab.sealed_stream(tmp_path, suite, "1" * 64)
    assert len(calls) == 1


def test_seal_rejects_coherent_score_change_and_wrong_length(
    monkeypatch, inputs, tmp_path
):
    slots, events, acts = inputs
    raw = b"".join(lab.blocks("ba1", slots, events, acts))
    monkeypatch.setattr(lab, "verified", lambda *_: (*inputs, {}))
    monkeypatch.setitem(lab._STREAMS, "ba1", (len(raw) + 1, sha(raw)))
    with pytest.raises(Invalid, match="lp156_stream"):
        lab.sealed_stream(tmp_path, "ba1", "0" * 64)
    monkeypatch.setitem(lab._STREAMS, "ba1", (len(raw), sha(raw)))
    assert lab.sealed_stream(tmp_path, "ba1", "0" * 64) == raw
    events[-1] = deepcopy(events[-1])
    events[-1]["trace"][-1][0] = events[-1]["peak"] = 0.125
    changed = b"".join(lab.blocks("ba1", slots, events, acts))
    assert len(raw) == len(changed) and sha(raw) != sha(changed)
    with pytest.raises(Invalid, match="lp156_stream"):
        lab.sealed_stream(tmp_path, "ba1", "0" * 64)


@pytest.mark.parametrize("failure", [Invalid, ValueError, KeyError, OSError])
def test_stream_errors_are_opaque(failure, monkeypatch, tmp_path):
    def fail(*args):
        raise failure("CANARY")

    monkeypatch.setattr(lab, "verified", fail)
    with pytest.raises(Invalid) as rejected:
        lab.sealed_stream(tmp_path, "ba1", "0" * 64)
    assert rejected.value.args == ("lp156_stream",)
    assert rejected.value.__context__ is rejected.value.__cause__ is None
