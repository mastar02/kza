"""Negative cases for the sealed, synthetic LP157 acquisition and comparison."""

from copy import deepcopy
import hashlib
from pathlib import Path
import struct
import subprocess

import pytest

from experiment import Invalid
from hybrid_run import encode
import sealed_effects as effects
import sealed_replay as lab
import sealed_wire as wire


def _tiny():
    return b"".join(
        [struct.pack("<8sII", b"LP154v1\0", 240, 236)]
        + [
            struct.pack("<II", i, 1) + bytes(2576)
            for i in range(240)
            if i not in (90, 91, 144, 145)
        ]
    )


def test_layout_uses_little_endian_and_hashes_index_count_levels_and_samples():
    raw = _tiny()
    plan = wire.layout(raw)
    assert len(plan) == 240
    assert [i for i, v in enumerate(plan) if v is None] == [90, 91, 144, 145]
    for k, i in enumerate(i for i, v in enumerate(plan) if v is not None):
        lo = 16 + k * 2584
        assert plan[i] == wire.Record(
            i, 1, hashlib.sha256(raw[lo : lo + 2584]).hexdigest()
        )


@pytest.mark.parametrize(
    "bad",
    (
        "short",
        "truncated",
        "extra",
        "mutable",
        "header",
        "slot",
        "gap",
        "long",
        "empty",
    ),
)
def test_bad_packet_is_not_an_observation(bad):
    packet = bytearray(_tiny())
    if bad == "slot":
        struct.pack_into("<I", packet, 16, 1)
    if bad == "gap":
        struct.pack_into("<I", packet, 16 + 90 * 2584, 90)
    if bad == "long":
        struct.pack_into("<I", packet, 20, 188)
    if bad == "empty":
        struct.pack_into("<I", packet, 20, 0)
    if bad == "header":
        packet[0] = 0
    raw = bytes(packet)
    raw = {
        "short": raw[:12],
        "mutable": packet,
        "truncated": raw[:-1],
        "extra": raw + b"!",
    }.get(bad, raw)
    with pytest.raises(Invalid, match="lp157_"):
        wire.layout(raw)


PIN = "3" * 64
PLAN = [wire.Record(0, 80, "2" * 64), None, wire.Record(2, 80, "4" * 64)]


def _arm(enabled):
    return dict(
        enabled=enabled,
        detected=1,
        selected=1,
        published=1,
        dropped=0,
        guard=0,
        replies=[],
        no_speech=0,
        incomplete=0,
        followups=0,
        clips=[
            dict(
                parent=None,
                kind=1,
                start=1280 if enabled else 2560,
                end=51_840,
                score=0.5,
                rms=0.125,
                matches=1,
                solo=True,
                ambiguous=False,
                leading_speech_cut=False,
            )
        ],
    )


def _rows():
    return [
        dict(
            i=r.position,
            bytes_sha256=r.digest,
            frames=r.frames,
            arms=[_arm(False), _arm(True)],
        )
        for r in PLAN
        if r
    ]


def _transport(order="ab", data=None):
    rows = _rows() if data is None else data
    output = [
        b"",
        b"running 1 test",
        b"test frozen_levels::frozen_bank ... ",
        f"LP154 SOURCE {PIN} {order}".encode(),
    ]
    for r in rows:
        if order == "ba":
            r = dict(r, arms=r["arms"][::-1])
        output += [b"", b"LP154 " + encode(r).rstrip()]
    output += [
        b"LP154 END 2",
        b"ok",
        b"",
        b"test result: ok. 1 passed; 0 failed; 0 ignored; 0 measured; 159 filtered out; finished in 0.01s",
        b"",
        b"",
    ]
    return b"\n".join(output)


def _outputs():
    return {k: _transport(k) for k in ("ab", "ba")}


def test_both_orders_normalize_with_exact_control_and_holes():
    rows = _rows()
    encoded = wire.normalized(_outputs(), PIN, PLAN)
    assert encoded == encode(dict(rows=rows))
    assert wire.dense(encoded, PLAN) == [rows[0], None, rows[1]]


@pytest.mark.parametrize(
    ("old", "new"),
    (
        (b"LP154 END 2", b"LP154 END 3"),
        (PIN.encode(), b"4" * 64),
        (b"test frozen_levels::frozen_bank", b"test other"),
        (b"LP154 END", b"hidden\nLP154 END"),
        (b"LP154 {", b'LP154 {"i":0,'),
        (b"LP154 {", b"LP154 {\xff"),
        (b"0 failed", b"1 failed"),
        (b" ba\n", b" ab\n"),
        (b'"i":2', b'"i":0'),
        (b'"frames":80', b'"frames":81'),
    ),
)
def test_malformed_transport_never_becomes_a_result(old, new):
    outputs = _outputs()
    assert old in outputs["ba"]
    outputs["ba"] = outputs["ba"].replace(old, new, 1)
    with pytest.raises(Invalid, match="lp157_"):
        wire.normalized(outputs, PIN, PLAN)


@pytest.mark.parametrize(
    ("key", "value"),
    (
        ("start", 1),
        ("end", 51199),
        ("matches", 2),
        ("matches", True),
        ("end", 1280),
        ("end", 1280 * 81),
        ("score", 1),
        ("score", 0.1),
        ("rms", -0.0),
        ("ambiguous", 1),
        ("solo", "False"),
        ("leading_speech_cut", None),
        ("kind", 2),
        ("phone", "secret"),
    ),
)
def test_reject_invalid_clip_on_both_read_paths(key, value):
    entries = _rows()
    entries[0]["arms"][1]["clips"][0][key] = value
    with pytest.raises(Invalid, match="lp157_clip"):
        wire.dense(encode(dict(rows=entries)), PLAN)
    with pytest.raises(Invalid, match="lp157_clip"):
        wire.normalized(dict(ab=_transport(), ba=_transport("ba", entries)), PIN, PLAN)


@pytest.mark.parametrize(
    ("key", "value"),
    (
        ("enabled", 1),
        ("detected", 0),
        ("dropped", -1),
        ("published", 0),
        ("selected", 0),
        ("followups", 2),
        ("guard", True),
        ("guard", 81),
        ("other", None),
    ),
)
def test_deny_malformed_aggregate(key, value):
    entries = _rows()
    entries[1]["arms"][1][key] = value
    with pytest.raises(Invalid, match="lp157_arm"):
        wire.dense(encode(dict(rows=entries)), PLAN)


@pytest.mark.parametrize(
    "key", ("followups", "guard", "cut", "score", "order", "slot_digest", "missing")
)
def test_control_or_treatment_drift_is_not_averaged(key):
    entries = _rows()
    a = entries[0]["arms"][0]
    if key in ("followups", "guard"):
        a[key] = 1
    elif key == "cut":
        a["clips"][0]["leading_speech_cut"] = True
    elif key == "score":
        a["clips"][0]["rms"] = 0.25
    elif key == "order":
        entries[0]["arms"].reverse()
    elif key == "slot_digest":
        entries[1]["bytes_sha256"] = "a" * 64
    elif key == "missing":
        entries.pop()
    with pytest.raises(Invalid, match="lp157_"):
        wire.normalized(
            {"ab": _transport(), "ba": _transport("ba", entries)}, PIN, PLAN
        )


@pytest.mark.parametrize(
    "fault",
    (
        "unknown",
        "self",
        "cut",
        "interrupted",
        "duplicate",
        "shadow",
        "ambiguous",
        "bad_reply",
        "solo_reply",
        "ambiguous_reply",
        "secondary_parented",
        "nonpositive",
    ),
)
def test_parent_must_be_an_earlier_eligible_command_used_once(fault):
    entries = _rows()
    a = entries[0]["arms"][1]
    parent = a["clips"][0]
    child = dict(parent, kind=3, parent=0, score=0.0, solo=False)
    a["replies"] = [child]
    a["followups"] = 1
    wire.dense(encode(dict(rows=entries)), PLAN)
    if fault == "unknown":
        child["parent"] = 7
    if fault == "self":
        parent["parent"] = 0
    if fault == "cut":
        parent["leading_speech_cut"] = True
    if fault == "interrupted":
        child["parent"] = None
    if fault == "shadow":
        parent["kind"] = 5
    if fault == "ambiguous":
        parent["ambiguous"] = True
    if fault == "bad_reply":
        child["score"] = 0.5
    if fault in {"solo_reply", "ambiguous_reply"}:
        child[fault.split("_")[0]] = True
    if fault == "secondary_parented":
        a.update(published=2, selected=2, detected=2, followups=0, replies=[])
        a["clips"].append(dict(parent, kind=5, parent=0))
    if fault == "nonpositive":
        child["end"] = 0
    if fault == "duplicate":
        a.update(published=2, selected=2, detected=2)
        a["clips"].append(dict(parent, parent=0))
    reason = (
        "followup"
        if fault.endswith("_reply") or fault == "interrupted"
        else "clip"
        if fault == "nonpositive"
        else "parent"
    )
    with pytest.raises(Invalid, match="lp157_" + reason):
        wire.dense(encode(dict(rows=entries)), PLAN)


def _bundle(monkeypatch):
    monkeypatch.setitem(effects.ft97.COUNTS, "vd54", 3)
    case = dict(request=True, split="design", cohort="reference", goal="f02")
    m = dict(profile="near", onset=1900, end=48800)
    slots = [
        (case, object(), m),
        (case, None, None),
        (dict(case, request=False, cohort="control"), object(), m),
    ]
    rows = wire.dense(encode(dict(rows=_rows())), PLAN)
    events = [
        dict(deepcopy(rows[0]["arms"][0]), frames=80),
        None,
        dict(deepcopy(rows[2]["arms"][0]), frames=80),
    ]
    return ["vd54", slots, events, rows, deepcopy(rows)]


def test_bookkeeping_is_paired_and_missing_is_never_a_capture(monkeypatch):
    args = _bundle(monkeypatch)
    base = effects.compare(*args)
    assert (
        base["matches_historical_projection"]
        and not base["production_authorized_by_report"]
    )
    assert base["groups"]["request"]["population"] == dict(
        scheduled=2, observed=1, unavailable=1
    )
    assert base["groups"]["request"]["candidate_vs_current"]["same"] == 1
    assert base["groups"]["off_literal"]["current_vs_disabled"]["gained_complete"] == 1
    assert (
        base["groups"]["request"]["current_vs_disabled"]["overlap_gained_samples"]
        == 660
    )
    assert base["groups"]["split/design/request"] == base["groups"]["request"]
    assert base["groups"]["profile/far/all"]["population"]["unavailable"] == 1
    args[2][0]["dropped"] = 1
    args[4][0]["arms"][1]["clips"][0]["start"] = 2560
    args[4][2]["arms"][1]["clips"][0]["leading_speech_cut"] = True
    report = effects.compare(*args)
    assert not report["matches_historical_projection"]
    assert report["changes"]["historical_drift"] == [0]
    assert report["changes"]["candidate_vs_current"] == [0, 2]
    assert report["groups"]["control"]["candidate_vs_current"]["newly_cut"] == 1
    assert report["groups"]["all"]["candidate_vs_current"]["lost_complete"] == 1
    assert (
        report["groups"]["request"]["candidate_vs_current"]["new_incomplete_no_cut"]
        == 1
    )
    assert (
        report["groups"]["request"]["candidate_vs_current"]["overlap_lost_samples"]
        == 660
    )


@pytest.mark.parametrize(
    "defect", ("digest", "hole", "control", "count", "frame", "length")
)
def test_bad_population_cannot_be_compared(monkeypatch, defect):
    args = _bundle(monkeypatch)
    other = args[-1]
    if defect == "digest":
        other[0]["bytes_sha256"] = "9" * 64
    if defect == "hole":
        other[1] = other[0]
    if defect == "control":
        other[2]["arms"][0]["guard"] = 1
    if defect == "frame":
        other[0]["frames"] += 1
    if defect == "count":
        other[0] = None
    if defect == "length":
        other.pop()
    with pytest.raises(Invalid, match="lp157_"):
        effects.compare(*args)


def test_one_changed_trigger_cannot_hide_behind_equal_totals(monkeypatch):
    args = _bundle(monkeypatch)
    for i in (0, 2):
        arm = args[3 if i == 0 else 4][i]["arms"][1]
        arm.update(published=0, selected=0, detected=0, clips=[])
    result = effects.compare(*args)["groups"]["all"]
    assert result["current"]["published"] == result["candidate"]["published"] == 1
    assert (
        result["candidate_vs_current"]["first_gained"]
        == result["candidate_vs_current"]["first_lost"]
        == 1
    )


def test_invocation_is_closed_and_verifies_before_and_after(monkeypatch):
    # Only the subprocess contract is being tested. No process is started.
    monkeypatch.setattr(wire, "layout", lambda x: PLAN)
    monkeypatch.setattr(lab, "sha", lambda x: PIN)
    target = dict(git="3" * 40, sha256="4" * 64)
    times = []
    monkeypatch.setattr(lab, "_target", lambda *args: times.append("target") or target)

    def run(cmd, **kw):
        assert kw["input"] == b"stream"
        assert cmd == [
            Path("/fake"),
            "--ignored",
            "--exact",
            "frozen_levels::frozen_bank",
            "--nocapture",
            "--test-threads=1",
        ]
        env = kw["env"]
        assert env.keys() == {
            "PATH",
            "LC_ALL",
            "CUDA_VISIBLE_DEVICES",
            "NEXA_LP154_ORDER",
        }
        assert env["CUDA_VISIBLE_DEVICES"] == ""
        times.append(env["NEXA_LP154_ORDER"])
        return subprocess.CompletedProcess(
            cmd, 0, stdout=_transport(times[-1]), stderr=b""
        )

    monkeypatch.setattr(subprocess, "run", run)
    assert lab._capture(Path("/"), Path("/fake"), b"stream", target) == encode(
        dict(rows=_rows())
    )
    assert times == ["target", "ab", "target", "target", "ba", "target"]


@pytest.mark.parametrize("bad", ("fail", "stderr", "post", "slots", "order"))
def test_no_silent_subprocess_errors(monkeypatch, bad):
    target = dict(git="3" * 40, sha256="4" * 64)
    seen = []

    def run(cmd, **kw):
        order = kw["env"]["NEXA_LP154_ORDER"]
        seen.append(order)
        raw = _transport(order if bad != "order" else "ab")
        if bad == "slots":
            raw = raw.replace(b'"i":0', b'"i":1')
        return subprocess.CompletedProcess(
            cmd,
            int(bad == "fail"),
            stdout=raw,
            stderr=b"unexpected" if bad == "stderr" else b"",
        )

    monkeypatch.setattr(wire, "layout", lambda x: PLAN)
    monkeypatch.setattr(lab, "sha", lambda x: PIN)
    monkeypatch.setattr(
        lab, "_target", lambda *args: {} if bad == "post" and seen else target
    )
    monkeypatch.setattr(subprocess, "run", run)
    with pytest.raises(Invalid, match="lp157_"):
        lab._capture(Path("/"), Path("/fake"), b"stream", target)
    assert len(seen) == (2 if bad in {"slots", "order"} else 1)


def _bin(tmp_path):
    wt = tmp_path.resolve() / "native"
    binary = (
        wt
        / "target/release/build/nexa-audiod/1234567890abcdef/out/room_pipeline-1234567890abcdef"
    )
    binary.parent.mkdir(parents=True)
    binary.write_bytes(b"simulated")
    binary.chmod(0o700)
    return wt, binary, "7" * 40, lab.sha(b"simulated")


@pytest.mark.parametrize(
    "fault",
    [
        "pin",
        "git",
        "path",
        "other",
        "alias",
        "unsafe",
        "mode",
        "archive",
        "dir",
        "not_absolute",
        "not_native",
    ],
)
def test_binary_is_one_local_release_test_in_another_checkout(
    tmp_path, monkeypatch, fault
):
    wt, b, rev, pin = _bin(tmp_path)
    monkeypatch.setattr(lab, "_checkout", lambda wt: "7" * 40)
    ok = lab._target(wt, b, rev, pin)
    assert ok == dict(
        git=rev, sha256=pin, path=b.relative_to(wt).as_posix(), test=wire.TEST
    )
    if fault == "pin":
        pin = "1" * 64
    if fault == "git":
        rev = "2" * 40
    if fault == "path":
        b = b.parent.parent / "out" / ".." / "out" / b.name
    if fault == "other":
        wt = wt.parent / "other"
    if fault == "mode":
        b.chmod(0o600)
    if fault == "unsafe":
        b.chmod(0o722)
    if fault == "archive":
        monkeypatch.setattr(lab.exp, "ROOT", wt)
    if fault == "alias":
        old = b.rename(b.with_name("other"))
        b.symlink_to(old)
    if fault == "dir":
        b.unlink()
        b.mkdir()
    if fault == "not_absolute":
        b = b.relative_to(wt)
    if fault == "not_native":
        b = b.rename(b.with_name("room_pipeline"))
    with pytest.raises(Invalid, match="lp157_"):
        lab._target(wt, b, rev, pin)


@pytest.mark.parametrize("fault", ["root", "revision", "dirty", "relative", "ok"])
def test_checkout_must_be_clean_even_with_untracked_files(tmp_path, monkeypatch, fault):
    root = tmp_path.resolve()

    def git(wt, *args):
        if args == ("rev-parse", "--show-toplevel"):
            return str(root / "other" if fault == "root" else root)
        if args == ("status", "--porcelain", "--untracked-files=all"):
            return "?? new" if fault == "dirty" else ""
        assert args == ("rev-parse", "HEAD")
        return "b" * (39 if fault == "revision" else 40)

    monkeypatch.setattr(lab, "git", git)
    if fault == "ok":
        assert lab._checkout(root) == "b" * 40
        return
    with pytest.raises(Invalid, match="lp157_checkout"):
        lab._checkout(Path(".") if fault == "relative" else root)


def test_requires_both_sources_and_hashes_driver_modules(monkeypatch, tmp_path):
    original = tmp_path.resolve()
    monkeypatch.setattr(lab.exp, "ROOT", original)
    monkeypatch.setattr(lab.exp, "LAB", original / "tests-v2/voice_lab")
    for name in lab._LIBRARIES:
        monkeypatch.setattr(
            lab.sys.modules[name], "__file__", str(lab.exp.LAB / (name + ".py"))
        )
    monkeypatch.setattr(
        lab, "_checkout", lambda wt: lab.ANCHOR if wt == original else "b" * 40
    )
    report = lab._sources()
    assert report["archive"] == lab.ANCHOR and report["driver"] == "b" * 40
    assert report["files"] == {
        p.name: lab.sha(p.read_bytes())
        for p in [
            lab.LAB / (s + ".py")
            for s in ("sealed_replay", "sealed_wire", "sealed_effects", "sealed_frames")
        ]
    }
    for name in lab._LIBRARIES:
        with monkeypatch.context() as mp:
            mp.setattr(
                lab.sys.modules[name], "__file__", str(original / (name + ".py"))
            )
            with pytest.raises(Invalid, match="lp157_source"):
                lab._sources()
    monkeypatch.setattr(lab, "_checkout", lambda wt: "b" * 40)
    with pytest.raises(Invalid, match="lp157_source"):
        lab._sources()
    monkeypatch.setattr(lab, "_checkout", lambda wt: lab.ANCHOR)
    monkeypatch.setattr(lab.wire, "__file__", str(original / "sealed_wire.py"))
    with pytest.raises(Invalid, match="lp157_source"):
        lab._sources()


def _stage(tmp_path, monkeypatch):
    root = tmp_path.resolve() / "lab"
    root.mkdir(mode=0o700)
    args = _bundle(monkeypatch)

    def native(wt, b, rev, pin):
        return dict(
            git=rev,
            sha256=pin,
            path="target/release/deps/room_pipeline-" + "a" * 16,
            test=wire.TEST,
        )

    monkeypatch.setattr(lab, "_target", native)
    monkeypatch.setattr(
        lab, "_sources", lambda: dict(driver="e" * 40, archive=lab.ANCHOR)
    )
    monkeypatch.setattr(lab.frames, "sealed_stream", lambda *a: b"fixture")
    monkeypatch.setattr(lab.frames, "verified", lambda *a: (args[1], args[2], [], {}))
    monkeypatch.setattr(lab.frames, "blocks", lambda *a: [b"fixture"])
    monkeypatch.setattr(wire, "layout", lambda _: PLAN)

    def grab(wt, b, stream, target):
        assert stream == b"fixture"
        rows = _rows()
        if target["git"] == "c" * 40:
            rows[0]["arms"][1]["clips"][0]["start"] = 0
        return encode(dict(rows=rows))

    monkeypatch.setattr(lab, "_capture", grab)
    first = lab.capture(root, "vd54", "lp157-a", None, None, "a" * 40, "b" * 64)
    second = lab.capture(root, "vd54", "lp157-b", None, None, "c" * 40, "d" * 64)
    return [root, "vd54", "lp157-vs", "lp157-a", first, "lp157-b", second]


def test_sealed_round_trip_binds_both_and_publishes_only_new_directories(
    tmp_path, monkeypatch
):
    args = _stage(tmp_path, monkeypatch)
    root, suite, name, left, first, right, second = args
    seal = lab.compare(*args)
    raw = lab.store.locked(root / name / lab.SUMMARY, seal)
    parsed = lab.store.record(raw, "fail")
    assert parsed["protocol"]["stream_sha256"] == lab.sha(b"fixture")
    assert parsed["inputs"] == [first, second]
    assert parsed["changes"]["candidate_vs_current"] == [0]
    assert parsed["groups"]["request"]["candidate_vs_current"]["earlier"] == 1
    assert parsed["groups"]["request"]["candidate"]["published"] == 1
    assert parsed["groups"]["all"]["population"]["unavailable"] == 1
    with pytest.raises(Invalid, match="lp157_same"):
        lab.compare(*args)
    with pytest.raises(Invalid, match="lp157_existing"):
        lab.capture(root, suite, left, None, None, "a" * 40, "b" * 64)
    assert lab.store.locked(root / name / lab.SUMMARY, seal) == raw
    assert {p.name for p in root.iterdir()} == {name, left, right}


@pytest.mark.parametrize(
    "fault",
    (
        "rebuild",
        "suite",
        "stream",
        "driver",
        "order",
        "extra",
        "link",
        "mode",
        "body",
        "seal",
        "same",
        "same_pin",
        "name",
        "clause",
        "wrong_target",
        "same_sha",
        "same_git",
        "inventory_changed",
        "bad_slots",
    ),
)
def test_invalid_pair_does_not_publish_a_score(monkeypatch, tmp_path, fault):
    args = _stage(tmp_path, monkeypatch)
    root, suite, name, left, first, right, second = args
    r = root / right
    receipt = r / lab.SUMMARY
    rows = r / lab.ROWS
    if fault == "rebuild":
        monkeypatch.setattr(lab.frames, "blocks", lambda *a: [b"stale"])
    if fault == "suite":
        args[1] = "vd86"
    if fault == "stream":
        monkeypatch.setattr(lab.frames, "sealed_stream", lambda *a: b"changed")
    if fault == "driver":
        monkeypatch.setattr(lab, "_sources", lambda: dict(driver="d" * 40))
    if fault == "order":
        args[4], args[6] = args[6], args[4]
    if fault == "extra":
        (r / "extra").write_bytes(b"")
    if fault == "link":
        (r.parent / "also").hardlink_to(rows)
    if fault == "mode":
        rows.chmod(0o644)
    if fault == "body":
        rows.write_bytes(b"{}")
    if fault == "seal":
        args[6] = "4" * 64
    if fault == "same":
        args[5] = left
    if fault == "same_pin":
        args[6] = first
    if fault == "name":
        args[2] = "lp157-../../etc"
    if fault == "inventory_changed":

        def change(*a):
            raw = rows.read_bytes()
            rows.write_bytes(raw + b" ")
            return [b"fixture"]

        monkeypatch.setattr(lab.frames, "blocks", change)
    if fault in ("clause", "wrong_target", "same_sha", "same_git", "bad_slots"):
        data = lab.store.record(receipt.read_bytes(), "fail")
        if fault == "clause":
            data["production_authorized_by_report"] = True
        if fault == "wrong_target":
            data["target"]["test"] = "other"
        if fault == "same_sha":
            data["target"]["sha256"] = "b" * 64
        if fault == "same_git":
            data["target"]["git"] = "a" * 40
        if fault == "bad_slots":
            wrong = encode(dict(rows=_rows()[::-1]))
            data["rows"] = lab.sha(wrong)
            rows.write_bytes(wrong)
        receipt.write_bytes(encode(data))
        args[6] = lab.sha(receipt.read_bytes())
    with pytest.raises(Invalid):
        lab.compare(*args)
    assert not (root / name).exists()


def test_overlapping_cut_time_and_reply_changes_stay_visible():
    left, right = _arm(False), _arm(True)
    assert effects._delta(left, right) == "earlier"
    right["clips"][0]["leading_speech_cut"] = True
    marks = dict(onset=1800, end=50000)
    d = effects._pair(left, right, marks)
    assert d["combined"] == d["newly_cut"] == d["moved_earlier"] == 1
    assert d["earlier"] == 0
    d = effects._pair(right, left, marks)
    assert d["combined"] == d["no_longer_cut"] == d["moved_later"] == 1
    right["clips"][0]["leading_speech_cut"] = False
    left.update(
        followups=1,
        replies=[dict(left["clips"][0], kind=3, parent=0, score=0.0, solo=False)],
    )
    d = effects._pair(left, right, marks)
    assert d["other"] == d["followup_changed"] == d["moved_earlier"] == 1
    assert d["earlier"] == 0
