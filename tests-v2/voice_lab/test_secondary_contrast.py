"""FT97-X. Fabricated waveforms and replays only. No native executable needed."""

from collections import defaultdict
from copy import deepcopy
import json

import pytest

from experiment import Invalid
from hybrid_run import encode, sha
import onset_evidence as baseline
import profile_stage as store
import secondary_contrast as lab
from test_dual_phase_events import F, cross, idle, publish
from test_onset_evidence import _ba1, _vd54, _vd86, _write
from test_prefix_geometry import _fixture

BINARY = sha(b"fake stand-alone build")


def _folder(root, suite):
    path = root / ("ft97n-" + suite)
    path.mkdir(mode=0o700)
    _write(path, "build", f"{lab.TARGET} {BINARY}\n".encode())
    return path


@pytest.mark.parametrize(
    "suite, total, readable",
    [("ba1", 1204, 1204), ("vd54", 240, 236), ("vd86", 1536, 7)],
)
def test_rebuild_all_seals_and_retain_holes(
    tmp_path, monkeypatch, suite, total, readable
):
    root = tmp_path.resolve()
    monkeypatch.setattr(lab, "HASH", BINARY)
    if suite == "vd86":
        seal, activity = _vd86(root)
        path = root / lab.fresh.FOLDER
        names = ["forward.jsonl", "forward.jsonl", "reverse.jsonl", "reverse.jsonl"]
    else:
        seal, activity = (_ba1 if suite == "ba1" else _vd54)(root, monkeypatch)
        path = root / lab.prefix.FOLDERS[suite]
        names = lab.prefix._paths(suite)
    old = baseline.evaluate(root, suite, seal, activity)
    folder = _folder(root, suite)
    pins = [
        _write(folder, name, (path / n).read_bytes())
        for name, n in zip(lab._paths(suite), names, strict=True)
    ]
    pin = lab.evaluate(root, suite, old, pins)
    slots, runs, report = lab.verified(root, suite, old, pins, verify=pin)
    assert not report["blocked"]
    assert report["slots"] == total and report["readable"] == readable
    assert list(runs) == ["af", "bf", "br", "ar"]
    assert all(
        [e is None for e in r] == [x is None for _, x, _ in slots]
        for r in runs.values()
    )
    all_rows = report["result"]["groups"]["all"]
    assert all_rows["unavailable"] == total - readable
    assert all_rows["changes"]["changed"] == 0
    assert all_rows["changes"]["unrecovered"] == int(suite == "vd54")
    assert all_rows["changes"]["recovered"] == 0
    assert sha(encode(report)) == pin
    if suite == "vd54":
        assert report["result"]["positions"][0]["position"] == 0
        assert runs["ar"][0]["id"] == baseline.adapter.label(0)
        assert runs["br"][90:92] == [None, None]


def _matrix():
    slots, _ = _fixture(
        {}, {}, dict(request=False), {}, dict(missing=True), dict(request=False)
    )
    slots[1][0]["cohort"] = "variant"
    slots[3][0]["split"] = "design"
    a, b = [], []
    for i, (_, pcm, marks) in enumerate(slots):
        if pcm is None:
            a.append(None)
            b.append(None)
            continue
        marks["profile"] = ("near", "far")[i % 2]
        e = idle(dict(marks, id=baseline.adapter.label(i)))
        cross(e, 5, tick=20)
        if i in (1, 2, 3):
            publish(e, 1, first=24, last=44, tick=39)
        alt = deepcopy(e)
        if i == 0:
            publish(alt, 5, first=12, last=43, tick=20)
        if i == 1:
            alt.update(clips=[], selected=0, detected=0)
            publish(alt, 5, first=4, last=30, tick=20)["command_tail"] = "continued"
        if i == 2:
            publish(alt, 5, first=48, last=70, tick=20)
        if i == 3:
            alt.update(clips=[], selected=0, detected=1, dropped=1)
        a.append(e)
        b.append(alt)
    runs = dict(af=a, bf=b, br=deepcopy(b), ar=deepcopy(a))
    for arm in ["br", "ar"]:
        for e in runs[arm]:
            if e:
                e["max_wake_ms"] = 3.0
                e["trace"][0] = [0.0, 0.0, 3.0]
                for c in e["clips"]:
                    if c["kind"] == 5:
                        c["shadow_ms"] += 17
    return (
        slots,
        deepcopy(a),
        runs,
        dict(groups=dict(all=dict(opportunity_positions=[0, 5]))),
    )


def test_count_positions_not_clips_or_repeats_and_keep_outside_changes():
    slots, native, runs, ref = _matrix()
    before = encode(runs)
    blocks = defaultdict(list)
    result = lab._report("vd54", slots, native, runs, ref, blocks)
    assert not blocks and before == encode(runs)
    groups = result["groups"]
    counts = groups["all"]["changes"]
    assert counts["opportunities"] == 2
    assert counts["recovered"] == counts["unrecovered"] == 1
    assert counts["changed"] == 4 and counts["changed_outside"] == 3
    assert counts["lost_published"] == counts["gained_published"] == 1
    assert counts["gained_multiple"] == counts["displaced_primary"] == 1
    assert counts["primary_lost"] == counts["primary_changed"] == 2
    assert counts["lost_first_end"] == 2
    assert groups["off_literal"]["changes"]["recovered"] == 1
    assert groups["profile/far/off_variant"]["changes"]["displaced_primary"] == 1
    assert groups["split/evaluation/control"]["changes"]["new_secondary_outside"] == 1
    assert groups["split/design/f02"]["changes"]["lost_published"] == 1
    assert groups["opportunity"]["b"]["first_lost_end_samples"] == F
    assert groups["outside"]["b"]["multiple"] == 1
    assert groups["all"]["a"]["first_complete"] == 3
    assert groups["all"]["b"]["first_complete"] == 1
    assert [p["position"] for p in result["positions"]] == [0, 1, 2, 3, 5]
    assert result["positions"][0]["first_b"]["end"] == 43 * F
    assert result["positions"][0]["f02"]
    assert not result["positions"][2]["request"]
    assert counts["gained_first_secondary"] == 2
    assert counts["lost_first_primary"] == 2
    assert result["positions"][1]["first_b"]["command_tail"] == "continued"
    assert b"synthetic-sentinel" not in encode(result)
    assert b"NEVER PRINT" not in encode(result)


@pytest.fixture
def replay(tmp_path, monkeypatch):
    root = tmp_path.resolve()
    root.chmod(0o700)
    monkeypatch.setattr(lab, "HASH", BINARY)
    slots, native, runs, reference = _matrix()
    old = root / "ft97-vd54"
    old.mkdir(mode=0o700)
    names = baseline.SUITES["vd54"][1]
    activity = {n + ".jsonl": sha(n.encode()) for n in names}
    seal = sha(b"baseline")
    pin = _write(old, lab.SUMMARY, encode(dict(seal=seal, activity=activity)))

    def verified(path, suite, prior, scores, verify):
        assert (path, suite, prior, scores, verify) == (
            root,
            "vd54",
            seal,
            list(activity.values()),
            pin,
        )
        return slots, native, [], reference

    monkeypatch.setattr(baseline, "verified", verified)
    folder = _folder(root, "vd54")
    orders = list(baseline._schedule("vd54", slots))
    pins = []
    for k, items in runs.items():
        data = b"".join(
            encode(dict(items[i], id=key)) for i, key in orders[int(k.endswith("r"))]
        )
        pins.append(_write(folder, k + ".jsonl", data))
    return root, folder, pin, pins


def _change(folder, pins, arm, edit):
    path = folder / (arm + ".jsonl")
    rows = [json.loads(line) for line in path.read_bytes().splitlines()]
    edit(rows)
    raw = b"".join(map(encode, rows))
    path.write_bytes(raw)
    pins[lab.RUNS.index(arm)] = sha(raw)


def test_replay_closed_cli_and_non_leaking_receipt(replay, capsys):
    root, _, pin, pins = replay
    argv = [str(root), "vd54", "--baseline", pin, "--streams", *pins]
    assert lab.main([*argv, "--verify", pin]) == 2
    assert capsys.readouterr() == ("", "FT97-X invalid\n")
    assert not (root / "ft97x-vd54").exists()
    assert lab.main(argv) == 0
    raw = store.locked(root / "ft97x-vd54" / lab.SUMMARY)
    output = sha(raw)
    assert capsys.readouterr() == (output + "\n", "")
    for word in (
        "fictional",
        "NEVER PRINT",
        "synthetic-sentinel",
        "blind-vd54",
        str(root),
    ):
        assert word.encode() not in raw
    assert not json.loads(raw)["blocked"]
    assert lab.main([*argv, "--verify", output]) == 0
    assert capsys.readouterr() == (output + "\n", "")
    assert lab.main([*argv, "--baseline", pin]) == 2
    assert lab.main([*argv, "--verify", output, "--verify", output]) == 2
    assert lab.main(argv) == 2
    forged = encode(dict(json.loads(raw), synthetic_only=False))
    (root / "ft97x-vd54" / lab.SUMMARY).write_bytes(forged)
    assert lab.main([*argv, "--verify", sha(forged)]) == 2
    assert capsys.readouterr() == ("", "FT97-X invalid\n" * 4)
    assert store.locked(root / "ft97x-vd54" / lab.SUMMARY) == forged


@pytest.mark.parametrize(
    "fault,reason",
    [
        ("alias", "twins_bf"),
        ("shadow", "bb"),
        ("cut", "bb"),
        ("tail", "bb"),
        ("signed_zero", "aa"),
        ("reference", "native_af"),
        ("detector", "detector"),
    ],
)
def test_valid_but_diverging_material_blocks_every_estimate(replay, fault, reason):
    root, folder, pin, pins = replay

    def edit(rows):
        for row in rows:
            if row["id"] not in (
                baseline.adapter.label(0),
                baseline.adapter.label(240),
            ):
                continue
            if fault == "alias":
                if row["id"] == baseline.adapter.label(240):
                    row["guard"] = 1
            elif fault == "reference":
                row["guard"] = 1
            elif fault == "shadow":
                row["clips"][0]["shadow"] = "do not print a changed verifier"
            elif fault == "tail":
                row["clips"][0]["command_tail"] = "unknown"
            elif fault == "cut":
                row["clips"][0]["leading_speech_cut"] = True
            elif fault == "detector":
                row["trace"][1][0] = row["peak"] = 0.125
            else:
                row["trace"][1][0] = -0.0

    arms = {
        "reference": ["af", "ar"],
        "signed_zero": ["ar"],
        "detector": ["bf", "br"],
    }.get(fault, ["bf"])
    for arm in arms:
        _change(folder, pins, arm, edit)
    seal = lab.evaluate(root, "vd54", pin, pins)
    _, _, summary = lab.verified(root, "vd54", pin, pins, seal)
    assert summary["blocked"] and summary["result"] is None
    assert summary["discrepancies"][reason] == [0]
    assert b"do not print" not in encode(summary)


@pytest.mark.parametrize(
    "fault",
    [
        "missing",
        "unknown",
        "unconfigured",
        "different_build",
        "permissions",
        "reordered",
        "reversed",
        "short",
        "extra_key",
        "alias",
        "pcm",
        "clock",
        "bounds",
        "source",
        "stream_pin",
        "baseline_pin",
        "wrong_number",
        "order_of_pins",
    ],
)
def test_unapproved_or_malformed_inputs_never_publish(replay, monkeypatch, fault):
    root, folder, pin, pins = replay
    if fault == "missing":
        (folder / "af.jsonl").unlink()
    elif fault == "unknown":
        _write(folder, "extra.jsonl", b"extra")
    elif fault == "unconfigured":
        monkeypatch.setattr(lab, "HASH", "")
    elif fault == "different_build":
        (folder / "build").write_bytes(f"{lab.TARGET} {BINARY}\n\n".encode())
    elif fault == "permissions":
        (folder / "af.jsonl").chmod(0o644)
    elif fault == "stream_pin":
        pins[0] = "a" * 64
    elif fault == "baseline_pin":
        pin = "b" * 64
    elif fault == "wrong_number":
        pins.pop()
    elif fault == "order_of_pins":
        pins.reverse()
    elif fault == "source":
        original = lab._source()
        different = dict(original, secondary_contrast="1" * 64)
        clock = iter([original, different])
        monkeypatch.setattr(lab, "_source", lambda: next(clock))
    else:

        def edit(rows):
            if fault == "reordered":
                rows[0], rows[1] = rows[1], rows[0]
            elif fault == "reversed":
                rows.reverse()
            elif fault == "short":
                rows.pop()
            elif fault == "extra_key":
                rows[0]["secret"] = True
            elif fault == "alias":
                rows[0]["id"] = rows[2]["id"]
            elif fault == "pcm":
                rows[0]["clips"][0]["rms"] = 0.03125
            elif fault == "clock":
                rows[0]["trace"][0][2] = -0.05
            elif fault == "bounds":
                rows[0]["clips"][0]["end"] = 1000 * F

        _change(folder, pins, "bf", edit)
    with pytest.raises(Invalid):
        lab.evaluate(root, "vd54", pin, pins)
    assert not (root / "ft97x-vd54").exists()
