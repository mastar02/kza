"""VD54-F. Synthetic native receipts, PCM and four fabricated capture streams."""

from copy import deepcopy
import json
import os
from types import SimpleNamespace

import numpy as np
import pytest

from experiment import Invalid
from hybrid_run import encode, sha
from test_voice_design_bank import _write
from test_dual_phase_events import idle, publish
import voice_design_adapter as adapter
import voice_design_bank as bank
import voice_design_capture as audit
import voice_design_run as native


def _prepare(root, active=True):
    root = root.resolve()
    root.chmod(0o700)
    pins = []
    for order in native.PASSES:
        folder = native._path(root, order)
        folder.mkdir(mode=0o700)
        signals = []
        for c in native.assignments(order):
            raw, stop = b"", [1, native.EOS]
            if active and c["id"] in (
                "vd54-v0-00",
                "vd54-v1-01",
                "vd54-v1-03",
                "vd54-v2-26",
            ):
                pcm = np.zeros(3 * native.STEP, dtype="<f4")
                pcm[native.STEP : 2 * native.STEP] = 0.125
                raw, stop = pcm.tobytes(), [4, native.EOS]
            elif active and c["id"] == "vd54-v1-10":
                raw, stop = (
                    np.full(native.STEP, 0.00001, dtype="<f4").tobytes(),
                    [2, native.EOS],
                )
            if raw:
                _write(folder / (c["id"] + ".f32"), raw)
            signals.append(
                native._row(c, raw, stop, dict(wall_ns=10, cpu_ns=20, peak_kib=100))
            )
        pins.append(
            _write(
                folder / bank.INDEX,
                encode(dict(**native.recipe(order), load_ns=100, rows=signals)),
            )
        )
    b = bank.build(root, *pins)
    e = adapter.prepare(root, *pins, b)
    return (root, *pins, b, e)


def _clip(event, slot, kind, *, start=16, end=64, tick=36, prefix=0):
    clip = publish(event, kind, first=start, last=end, tick=tick)
    x = slot[3][(start + prefix) * 1280 : end * 1280]
    clip["rms"] = float(
        np.float32(np.linalg.norm(x.astype(np.float64)) / np.sqrt(len(x)))
    )
    return clip


@pytest.fixture(scope="module")
def lab(tmp_path_factory):
    args = _prepare(tmp_path_factory.mktemp("vd54"))
    slots = adapter.load(*args)
    events = {}
    for i, slot in enumerate(slots):
        if slot[3] is not None:
            events[i] = idle(dict(slot[-1], id=adapter.label(i)))
    _clip(events[0], slots[0], 1)
    _clip(events[82], slots[82], 5, prefix=9)
    _clip(events[83], slots[83], 1, start=31, tick=42)
    _clip(events[86], slots[86], 5)["leading_speech_cut"] = True
    return SimpleNamespace(args=args, slots=slots, events=events)


def _write_runs(lab, folder, changes=None):
    folder = folder.resolve()
    folder.chmod(0o700)
    paths = []
    for n, run in enumerate(("a1", "b1", "b2", "a2")):
        records = deepcopy(lab.events)
        for row in records.values():
            row["max_wake_ms"] = float(n + 1)
            row["trace"] = [[p, s, float(n + 1)] for p, s, _ in row["trace"]]
            for clip in row["clips"]:
                if clip["kind"] == 5:
                    clip["shadow_ms"] += n
        if changes:
            changes(run, records)
        lines = list(map(encode, records.values()))
        path = folder / (run + ".jsonl")
        _write(path, b"".join(lines[::-1] if n > 1 else lines))
        paths.append(path)
    return paths


def test_raw_order_return_and_four_timed_runs_match_without_text(lab, tmp_path, capsys):
    paths = _write_runs(lab, tmp_path)
    report, (a, b) = audit.acquire(*lab.args, paths)
    assert len(a) == len(b) == 480
    assert a[82]["clips"][0]["shadow"] == "synthetic-sentinel"
    assert (a[82]["max_wake_ms"], b[82]["max_wake_ms"]) == (1, 2)
    assert a[100] is b[100] is None and a[212]["clips"] == []
    assert report["acquisition_order"] == ["a1", "b1", "b2", "a2"]
    assert report["repeats_match"] and report["variants_match"]
    assert not report["duplicate_bytes"]
    assert all(
        v["equal"] and not v["differences"] for v in report["comparisons"].values()
    )
    for run, path in zip(report["acquisition_order"], paths, strict=True):
        assert report["captures"][run]["sha256"] == sha(path.read_bytes())
    groups = report["groups"]
    assert groups["all"]["slots"] == 480 and groups["all"]["readable"] == 16
    assert groups["all"]["status"] == {"ok": 16, "silent": 460, "vd54_no_activity": 4}
    assert report["unavailable"]["vd54_no_activity"] == [100, 101, 340, 341]
    assert groups["off_literal"]["slots"] == 8 and groups["off"]["slots"] == 72
    assert groups["off_literal/near"]["slots"] == 4
    assert groups["payment_literal"]["slots"] == 8
    assert groups["goal/f02"]["slots"] == 48
    assert groups["off_room"]["slots"] == 24 and groups["off_local"]["slots"] == 48
    assert groups["controls"]["slots"] == groups["requests"]["slots"] == 240
    assert groups["split/evaluation"]["slots"] == 320
    assert groups["evaluation/near/controls"]["slots"] == 80
    assert groups["profile/far"]["slots"] == groups["synthesis/forward"]["slots"] == 240
    for run in report["acquisition_order"]:
        off = groups["off_literal"]["runs"][run]
        assert off["published"] == off["first_active"] == 2
        assert off["first_full"] == off["command"] == off["multi_rate"] == 1
        room = groups["off_room"]["runs"][run]
        assert (
            room["cut"] == room["first_active"] == 1
            and not room["first_active_quiet_uncut"]
        )
        assert groups["family/payment"]["runs"][run]["published"] == 0
    root, f, r, bank_pin, e = lab.args
    args = [
        str(root),
        "--forward",
        f,
        "--reverse",
        r,
        "--bank",
        bank_pin,
        "--adapter",
        e,
        *map(str, paths),
    ]
    assert audit.main(args) == 0
    out, err = capsys.readouterr()
    assert not err and out.encode() == encode(report)
    assert json.loads(out) == report
    assert (
        "synthetic-sentinel" not in out and "Nexa" not in out and str(root) not in out
    )
    assert audit.main(args[:-1]) == 2
    assert capsys.readouterr() == ("", '{"error":"vd54f_invalid"}\n')


def test_discrepancies_survive_alignment_without_replacing_a_first_read(lab, tmp_path):
    def alter(run, rows):
        if run == "a2":
            # Only the sub-peak coordinate differs, even under equal maxima.
            rows[0]["trace"][7][0] = 0.125
        if run == "b2":
            rows[82]["clips"][0].update(
                command_tail="continued", shadow="other-sentinel"
            )
            rows[83]["clips"][0]["leading_speech_cut"] = True
            _clip(rows[212], lab.slots[212], 5)
        if run.startswith("b"):
            rows[86]["clips"].clear()
            rows[86]["dropped"] = 1

    report, (a, b) = audit.acquire(*lab.args, _write_runs(lab, tmp_path, alter))
    assert not report["repeats_match"] and not report["variants_match"]
    assert a[0]["trace"][7][0] == 0 and not b[212]["clips"]
    assert a[86]["clips"] and not b[86]["clips"]
    changes = report["comparisons"]
    (single,) = changes["a1_a2"]["differences"]
    assert single["slot"] == 0 and single["primary_frames"] == 1
    assert single["event_fields"] == ["trace"]
    assert changes["a1_b1"]["changed"] == 1 and changes["a2_b2"]["changed"] == 5
    text, cut, control = changes["b1_b2"]["differences"]
    assert text["clip_fields"] == {"command_tail": 1, "shadow": 1}
    assert "first_active_quiet_uncut" in cut["lost"]
    assert not control["request"] and "multi_rate" in control["gained"]
    assert report["groups"]["controls"]["runs"]["b2"]["published"] == 1
    assert b"other-sentinel" not in encode(report)


def test_second_publication_never_repairs_first_coverage(lab, tmp_path):
    def alter(run, rows):
        _clip(rows[0], lab.slots[0], 5, start=66, end=94, tick=78)
        first = rows[0]["clips"][0]
        first["command_tail"] = "unknown"
        first["leading_speech_cut"] = True

    report, _ = audit.acquire(*lab.args, _write_runs(lab, tmp_path, alter))
    row = report["groups"]["split/design"]["runs"]["a1"]
    assert (
        row["multiple"]
        == row["published"]
        == row["command_clips"]
        == row["multi_rate_clips"]
        == 1
    )
    assert row["tail_unknown"] == 1 and not row["first_quiet_uncut"]


@pytest.mark.parametrize(
    "fault",
    [
        "id",
        "hash",
        "frames",
        "threshold",
        "clip_kind",
        "clip_start",
        "clip_end",
        "clip_duration",
        "score",
        "rms",
        "command_shadow",
        "shadow_time",
        "shadow_utf8",
        "tail",
        "cut",
        "count",
        "timing",
        "max_time",
        "peak",
        "extra",
        "trace_length",
        "trace_width",
        "trace_bool",
        "trace_range",
    ],
)
def test_reject_bad_native_values(lab, fault):
    events = deepcopy(lab.events)
    event = events[0]
    clip = event["clips"][0]
    if fault == "id":
        event["id"] = adapter.label(1)
    elif fault == "hash":
        event["sha256"] = "f" * 64
    elif fault == "frames":
        event["frames"] += 1
    elif fault == "threshold":
        event["threshold"] = 0.4
    elif fault == "clip_kind":
        clip["kind"] = 2
    elif fault == "clip_start":
        clip["start"] += 1
    elif fault == "clip_end":
        clip["end"] = lab.slots[0][-1]["samples"] + 1280
    elif fault == "clip_duration":
        clip["end"] -= 1
    elif fault == "score":
        clip["score"] = 0.9
    elif fault == "rms":
        clip["rms"] = 0.8
    elif fault == "command_shadow":
        clip["shadow"] = "unpermitted"
    elif fault == "shadow_time":
        clip["shadow_ms"] = True
    elif fault == "shadow_utf8":
        events[82]["clips"][0]["shadow"] = "\ud800"
    elif fault == "tail":
        clip["command_tail"] = "bad"
    elif fault == "cut":
        clip["leading_speech_cut"] = 0
    elif fault == "count":
        event["selected"] = 0
    elif fault == "timing":
        event["trace"][5][2] = -1.0
    elif fault == "max_time":
        event["max_wake_ms"] = 3.0
    elif fault == "peak":
        event["peak"] = 0.9
    elif fault == "extra":
        event["phase_arm"] = "dual"
    elif fault == "trace_length":
        events[212]["trace"].pop()
    elif fault == "trace_width":
        event["trace"][5].append(0.5)
    elif fault == "trace_bool":
        event["trace"][5][0] = False
    elif fault == "trace_range":
        event["trace"][5][0] = 1.5
    with pytest.raises(Invalid):
        audit._stream(lab.slots, b"".join(map(encode, events.values())), False)


@pytest.mark.parametrize(
    "fault",
    ["missing", "extra", "reorder", "duplicate", "key", "lf", "nonfinite", "blank"],
)
def test_preserve_line_count_order_and_json_schema(lab, fault):
    lines = list(map(encode, lab.events.values()))
    if fault == "missing":
        lines.pop()
    elif fault == "extra":
        lines.append(lines[-1])
    elif fault == "reorder":
        lines.reverse()
    elif fault == "duplicate":
        lines[-1] = lines[-2]
    elif fault == "key":
        lines[-1] = b'{"clips":[],' + lines[-1][1:]
    elif fault == "lf":
        lines[-1] = lines[-1].rstrip()
    elif fault == "nonfinite":
        lines[-1] = lines[-1].replace(b'"peak":0.0', b'"peak":1e600')
    elif fault == "blank":
        lines[0] = b"\n"
    with pytest.raises(Invalid):
        audit._stream(lab.slots, b"".join(lines), False)


@pytest.mark.parametrize(
    "fault",
    [
        "missing",
        "incomplete",
        "repeat",
        "link",
        "symlink",
        "mode",
        "swapped",
        "adapter",
    ],
)
def test_private_complete_abba_only(lab, tmp_path, fault):
    paths = _write_runs(lab, tmp_path)
    args = lab.args
    if fault == "missing":
        paths[3].unlink()
    elif fault == "incomplete":
        paths.pop()
    elif fault == "repeat":
        paths[1] = paths[0]
    elif fault in ("link", "symlink"):
        paths[1].unlink()
        (os.link if fault == "link" else os.symlink)(paths[0], paths[1])
    elif fault == "mode":
        paths[1].chmod(0o644)
    elif fault == "swapped":
        paths[0], paths[3] = paths[3], paths[0]
    elif fault == "adapter":
        args = (*args[:-1], "0" * 64)
    with pytest.raises(Invalid):
        audit.acquire(*args, paths)


def test_distinct_files_with_identical_bytes_are_visible(lab, tmp_path):
    paths = _write_runs(lab, tmp_path)
    paths[1].write_bytes(paths[0].read_bytes())
    report, _ = audit.acquire(*lab.args, paths)
    assert report["duplicate_bytes"] == [["a1", "b1"]]
    assert (
        not report["independent_validation"] and not report["binary_identity_verified"]
    )


@pytest.mark.parametrize("source", [True, False])
def test_same_byte_replacement_after_read_zeroes_trust(
    lab, tmp_path, monkeypatch, source
):
    paths = _write_runs(lab, tmp_path)
    original = audit.stage.locked
    target = (
        lab.args[0] / adapter.FOLDER / "reverse" / adapter.MANIFEST
        if source
        else paths[0]
    )
    changed = False

    def replace(path, pin=None):
        nonlocal changed
        raw = original(path, pin)
        if path == paths[3] and not changed:
            other = tmp_path.resolve() / "new"
            _write(other, target.read_bytes())
            other.replace(target)
            changed = True
        return raw

    monkeypatch.setattr(audit.stage, "locked", replace)
    with pytest.raises(Invalid, match="vd54f_changed"):
        audit.acquire(*lab.args, paths)
    assert changed


def test_no_signals_are_neither_rejections_nor_proof_of_agreement(lab, tmp_path):
    with pytest.raises(Invalid):
        audit.acquire(*lab.args, [])
    args = _prepare(tmp_path, active=False)
    report, (a, b) = audit.acquire(*args, [])
    assert report["comparisons"] == report["captures"] == {}
    assert report["unavailable"] == {"silent": list(range(480))}
    assert report["variants_match"] is report["repeats_match"] is None
    assert a == b == [None] * 480
    assert report["groups"]["all"] == dict(
        slots=480, readable=0, status={"silent": 480}, runs={}
    )
