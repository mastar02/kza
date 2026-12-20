"""FT96-X. Only fictitious marks, scores, streams and numeric arrays."""

from copy import deepcopy
import json

import numpy as np
import pytest

from experiment import Invalid
import function_journey as fj
from hybrid_run import encode, sha
from test_boundary_trace import _manifest
from test_dual_phase_events import idle, publish
from test_fresh_measure import _install
from test_voice_design_capture import _clip
from test_voice_design_outcomes import source as source
import wake_evidence as lab

MARKS = dict(
    id="synthetic-sentinel",
    sha256="f" * 64,
    samples=80 * 1280,
    onset=20 * 1280,
    end=44 * 1280,
)


def _miss(peak, secondary, **counts):
    e = idle(MARKS)
    # Each maximum occurs twice, on independent frames.
    e["trace"][22:26] = [[peak, 0.0, 1.0], [0.0, secondary, 1.0]] * 2
    e.update(peak=peak, secondary=secondary, **counts)
    return MARKS, e, None


def _check(group):
    assert group["scheduled"] == group["unavailable"] + group["readable"]
    assert group["readable"] == group["published"] + group["unpublished"]
    assert group["unpublished"] == group["no_detection"] + group["detected_no_clip"]
    assert (
        group["published"]
        == group["first"]["ineligible"] + group["first"]["primary_solo"]
    )
    assert group["published"] == sum(group["first"]["tail"].values())
    for phase in ("published", "no_detection", "detected_no_clip"):
        assert group[phase] == sum(cell[phase] for cell in group["crossings"].values())
    for name, g in group["distribution"].items():
        assert sum(g["primary"]) == sum(g["secondary"]) == g["n"] == group[name]
    c = group["ceilings"]
    assert c["unpublished"]["n"] == group["unpublished"]
    assert c["neither"]["n"] == sum(group["crossings"]["neither"].values())
    assert c["neither_undetected"]["n"] == group["crossings"]["neither"]["no_detection"]
    for counts in c.values():
        assert counts["primary"] == sorted(counts["primary"])
        assert counts["secondary"] == sorted(counts["secondary"])
        for p, line in zip(counts["primary"], counts["either"], strict=True):
            for b, n in zip(counts["secondary"], line, strict=True):
                assert max(p, b) <= n <= min(p + b, counts["n"])


def test_new_channel_is_not_necessarily_first_and_never_counts_frames_twice():
    sent = idle(MARKS)
    publish(sent, 1)
    sent["secondary"] = sent["trace"][22][1] = 0.50
    rows = [
        _miss(0.35, 0.50),
        _miss(0.35, 0.55, detected=2, no_speech=1, incomplete=1),
        _miss(0.40, 0.50, detected=1, selected=1, dropped=1),
        _miss(0.40, 0.55, guard=7),
        _miss(0.35, 0.0, detected=1, no_speech=1),
        _miss(0.0, 0.50),
        _miss(0.0, 0.0),
        (MARKS, sent, None),
        None,
    ]
    before = encode(rows)
    g = lab._cell(rows, False)
    _check(g)
    assert encode(rows) == before
    assert (
        g["scheduled"],
        g["unavailable"],
        g["published"],
        g["detected_no_clip"],
    ) == (9, 1, 1, 3)
    assert g["crossings"]["both"]["no_detection"] == 1
    assert g["crossings"]["secondary_only"]["detected_no_clip"] == 1
    assert g["crossings"]["primary_only"] == dict(
        no_detection=0, detected_no_clip=1, published=1
    )
    assert g["positions"]["guard"] == 1 and g["totals"]["guard"] == 7
    assert g["unpublished_positions"] == dict(
        detected=3, selected=1, incomplete=1, no_speech=2, dropped=1, guard=1
    )
    assert g["distribution"]["unpublished"]["primary"] == [2, 3, 0, 0, 0, 0, 0, 0, 2]
    assert g["distribution"]["unpublished"]["secondary"] == [2, 3, 0, 0, 0, 0, 0, 2]
    for name, denominator, one, two, union in (
        ("unpublished", 7, 3, 3, 5),
        ("neither", 4, 2, 2, 3),
        ("neither_undetected", 3, 1, 2, 2),
    ):
        cell = g["ceilings"][name]
        assert cell["n"] == denominator
        assert cell["primary"] == [one] * 7 and cell["secondary"] == [two] * 6
        assert cell["either"] == [[union] * 6] * 7


@pytest.mark.parametrize(
    ("axis", "grid"),
    [
        ("primary", (0.4, 0.35, 0.30, 0.25, 0.20, 0.10, 0.05, 0.01)),
        ("secondary", (0.55, 0.50, 0.40, 0.30, 0.20, 0.10, 0.05)),
    ],
)
def test_every_inclusive_float32_boundary_and_one_ulp_below(axis, grid):
    for i, bound in enumerate(grid):
        lower = float(np.nextafter(np.float32(bound), np.float32(0)))
        rows = [
            _miss(v, 0) if axis == "primary" else _miss(0, v) for v in (bound, lower)
        ]
        g = lab._cell(rows, False)
        hist = g["distribution"]["unpublished"][axis]
        assert hist[i : i + 2] == [1, 1]
        assert g["crossings"][axis + "_only"]["no_detection"] == int(i == 0)
        counts = g["ceilings"]["unpublished"][axis]
        if i:
            assert counts[i - 1] == 1
        if i < len(grid) - 1:
            assert counts[i] == (1 if i == 0 else 2)


def test_multiple_and_secondary_cannot_repair_first_or_grant_eligibility():
    a = idle(MARKS)
    publish(a, 1, first=21, last=44)["leading_speech_cut"] = True
    publish(a, 5, first=46, last=70, tick=52)
    b = deepcopy(a)
    b["clips"][0]["start"] = MARKS["onset"]
    additional = idle(MARKS)
    publish(additional, 5)["command_tail"] = "continued"
    other = idle(MARKS)
    publish(other, 1).update(solo=False, command_tail="unknown")
    g = lab._cell(
        [(MARKS, a, b), (MARKS, additional, additional), (MARKS, other, other)], True
    )
    _check(g)
    assert (g["clips"], g["multiple"], g["published"]) == (4, 1, 3)
    assert g["first"] == dict(
        primary=2,
        secondary=1,
        primary_solo=1,
        ineligible=2,
        cut=1,
        tail=dict(quiet=1, continued=1, unknown=1),
        primary_solo_quiet_uncut=0,
    )
    assert g["coverage"]["a"]["full"] == 2 and g["coverage"]["b"]["full"] == 3
    assert g["ceilings"]["unpublished"]["n"] == 0


def test_ba1_schedule_does_not_pool_other_requests_or_duplicate_literals(
    tmp_path, monkeypatch, capsys
):
    # Real BA1 partition sizes and labels, small artificial zero tracks.
    root = tmp_path.resolve()
    root.chmod(0o700)
    wave = np.zeros(32 * 1280, dtype="<f4")
    cases = {
        c["id"]: dict(
            c, **fj._annotation(c), onset=4 * 1280, end=16 * 1280, samples=wave.size
        )
        for split in fj.SPLITS
        for c in _manifest(split)
    }
    monkeypatch.setattr(lab.prefix.inputs, "bank", lambda root: cases)
    monkeypatch.setattr(
        lab.prefix.audio, "_tracks", lambda *args: {"escritorio": (wave, 0)}
    )
    folder = root / lab.prefix.FOLDERS["ba1"]
    folder.mkdir(mode=0o700)
    lab.store.publish(folder / "builds", lab.prefix.BUILDS)
    pins = []
    for path in lab.prefix._paths("ba1"):
        _, split = path.split("-", 1)
        raw = b"".join(
            encode(idle(c))
            for c in cases.values()
            if c["split"] == split.removesuffix(".jsonl")
        )
        lab.store.publish(folder / path, raw)
        pins.append(sha(raw))
    seal = lab.prefix.evaluate(root, "ba1", pins)
    groups = _exercise(root, "ba1", seal, capsys)["groups"]
    for key, size in {
        "all": 1204,
        "request": 222,
        "control": 982,
        "off_literal": 6,
        "desk_off_literal": 6,
        "cohort/reference": 80,
        "cohort/variant": 142,
    }.items():
        assert groups[key]["ceilings"]["neither"]["n"] == size
    assert groups["family/other_request"]["scheduled"] > 0
    assert groups["family/withdrawal"]["scheduled"] > 0
    assert groups["goal/f02"]["scheduled"] == 6 + groups["off_variant"]["scheduled"]
    assert groups["all"]["distribution"]["readable"]["zero_secondary"] == 1204


def _exercise(root, suite, seal, capsys):
    cli = [str(root), suite, "--seal", seal]
    folder = root / ("ft96-" + suite)
    assert lab.main(cli) == 0
    raw = lab.store.locked(folder / "summary.json")
    body = json.loads(raw)
    pin = sha(raw)
    capture = capsys.readouterr()
    assert capture.out == pin + "\n" and capture.err == ""
    assert body["seal"] == seal and body["suite"] == suite and raw == encode(body)
    assert body["synthetic_only"] and not body["threshold_changes_executed"]
    assert (
        not body["physical_actions_measured"]
        and not body["production_authorized_by_report"]
    )
    assert body["primary_threshold"] == lab.native_score(0.4)
    assert body["secondary_threshold"] == lab.native_score(0.55)
    assert all(
        k not in raw
        for k in (
            str(root).encode(),
            b"synthetic-sentinel",
            b"Nexa",
            b"blind-",
            b"instruction",
            b'shadow"',
        )
    )
    assert len(raw) < lab.store.LIMIT
    for g in body["groups"].values():
        _check(g)
    stamp = lab.bank._snapshot(folder)
    assert set(stamp[1]) == {"summary.json"}
    assert lab.main([*cli, "--verify", pin]) == 0
    assert capsys.readouterr().out == pin + "\n"
    assert lab.main(cli) == 2
    assert stamp == lab.bank._snapshot(folder)
    return body


def test_vd54_original_profiles_both_synthesis_orders_and_approved_prefix_edit(
    request, tmp_path, monkeypatch, capsys
):
    slots = request.getfixturevalue("source")[0]
    monkeypatch.setattr(lab.prefix.adapter, "load", lambda *args: slots)
    root = tmp_path.resolve()
    root.chmod(0o700)
    folder = root / lab.prefix.FOLDERS["vd54"]
    folder.mkdir(mode=0o700)
    lab.store.publish(folder / "builds", lab.prefix.BUILDS)
    events = {
        i: idle(dict(s[-1], id=lab.prefix.adapter.label(i)))
        for i, s in enumerate(slots)
        if s[3] is not None
    }
    for i in (82, 322):
        _clip(events[i], slots[i], 1, start=32, tick=42)["leading_speech_cut"] = True
        _clip(events[i + 1], slots[i + 1], 5, prefix=2)
    pins = []
    for j, name in enumerate(lab.prefix._paths("vd54")):
        local = deepcopy(events)
        for i in (82, 322):
            if j in (1, 2):
                local[i]["clips"][0]["start"] -= 3 * 1280
            local[i + 1]["clips"][0]["shadow_ms"] += j
        raw = b"".join(encode(local[i]) for i in sorted(local, reverse=j > 1))
        lab.store.publish(folder / name, raw)
        pins.append(sha(raw))
    seal = lab.prefix.evaluate(root, "vd54", pins)
    report = _exercise(root, "vd54", seal, capsys)
    assert report["repeats_match"] and set(report["orders"]) == {"a", "b"}
    assert report["orders"]["a"] != report["orders"]["b"]
    groups = report["groups"]
    assert groups["all"]["scheduled"] == 240 and groups["all"]["unavailable"] == 4
    assert (
        groups["profile/near"]["unavailable"]
        == groups["profile/far"]["unavailable"]
        == 2
    )
    g = groups["off_literal"]
    assert (g["scheduled"], g["published"], g["unpublished"]) == (4, 2, 2)
    assert g["first"]["primary"] == g["first"]["secondary"] == g["first"]["cut"] == 1
    assert g["coverage"]["b"]["full"] == g["coverage"]["a"]["full"] + 1
    assert g["first"]["primary_solo_quiet_uncut"] == 0


@pytest.mark.parametrize("empty", [False, True])
def test_vd86_canonical_orders_with_gaps_and_missing_background(
    tmp_path, capsys, empty
):
    root = tmp_path.resolve()
    pins = _install(root, empty)
    seal = lab.fresh.evaluate(root, pins)
    report = _exercise(root, "vd86", seal, capsys)
    assert report["repeats_match"] is (None if empty else True)
    assert set(report["orders"]) == {"original"}
    groups = report["groups"]
    assert groups["all"]["scheduled"] == 1536
    assert groups["request"]["scheduled"] == groups["control"]["scheduled"] == 768
    assert groups["all"]["readable"] == (0 if empty else 7)
    assert groups["all"]["ceilings"]["neither"]["n"] == groups["all"]["readable"]
    assert groups["off_literal"]["unavailable"] == 24
    assert groups["off_variant"]["scheduled"] == 96
    assert groups["family/echo"]["scheduled"] == 96
    assert groups["evaluation/overlap/control"]["scheduled"] == 128
    assert groups["all"]["published"] == 0


@pytest.fixture
def archive(tmp_path, monkeypatch):
    # Keep actual FT85 authentication and ABBA checks, using sparse synthetic
    # rows for the corruption tests. The full adapter is exercised above.
    root = tmp_path.resolve()
    root.chmod(0o700)
    streams = root / lab.prefix.FOLDERS["vd54"]
    streams.mkdir(mode=0o700)
    lab.store.publish(streams / "builds", lab.prefix.BUILDS)
    pins = []
    for k in lab.prefix._paths("vd54"):
        body = encode(dict(name=k))
        lab.store.publish(streams / k, body)
        pins.append(sha(body))

    def inputs(base, take):
        assert base == root
        for k in lab.prefix._paths("vd54"):
            assert json.loads(take(k))["name"] == k
        slots = [(case, None, None) for case in lab.matrix.cases() for _ in range(2)]
        marks = dict(MARKS, profile="near")
        slots[0] = (slots[0][0], np.zeros(marks["samples"], dtype="<f4"), marks)
        rows = {k: [idle(marks), *([None] * 239)] for k in lab.prefix.RUNS}
        return slots, rows

    monkeypatch.setattr(lab.prefix, "_vd", inputs)
    seal = lab.prefix.evaluate(root, "vd54", pins)
    return root, seal, streams, root / "ft85r-vd54" / "summary.json"


@pytest.mark.parametrize(
    "change",
    [
        "receipt",
        "gate",
        "seal",
        "stream",
        "noncanonical",
        "source",
        "extra",
        "private",
        "link",
        "removed",
        "swap",
        "late",
    ],
)
def test_reject_incomplete_changed_or_resealed_inputs(archive, monkeypatch, change):
    root, seal, streams, path = archive
    target = streams / lab.prefix._paths("vd54")[0]
    if change in ("receipt", "gate", "source", "swap"):
        doc = json.loads(path.read_bytes())
        if change == "receipt":
            doc["result"]["groups"]["all"]["readable"] += 1
        elif change == "gate":
            doc["threshold"] = 0.10
        elif change == "source":
            doc["source"]["measure"] = "0" * 64
        else:
            a, b, *_ = lab.prefix._paths("vd54")
            d = doc["streams"]
            d[a], d[b] = d[b], d[a]
        path.write_bytes(encode(doc))
        seal = sha(path.read_bytes())
    elif change == "seal":
        seal = "0" * 64
    elif change == "stream":
        target.write_bytes(b"{}")
    elif change == "noncanonical":
        path.write_bytes(path.read_bytes() + b" ")
        seal = sha(path.read_bytes())
    elif change == "extra":
        lab.store.publish(path.parent / "extra", b"1")
    elif change == "private":
        path.chmod(0o644)
    elif change in ("link", "removed"):
        path.unlink()
        if change == "link":
            path.symlink_to(target)
    else:
        score = lab._score

        def drift(*args):
            result = score(*args)
            body = target.read_bytes()
            target.unlink()
            lab.store.publish(target, body)
            return result

        monkeypatch.setattr(lab, "_score", drift)
    with pytest.raises(Invalid, match="ft96x_drift" if change == "late" else None):
        lab.evaluate(root, "vd54", seal)
    assert not (root / "ft96-vd54").exists()


@pytest.mark.parametrize("order", ["br", "ar"])
def test_divergent_order_is_a_distinct_failure(archive, monkeypatch, capsys, order):
    root, seal, _, _ = archive
    inputs = lab.prefix._vd

    def altered(*args):
        slots, rows = inputs(*args)
        rows[order][0]["guard"] = 1
        return slots, rows

    monkeypatch.setattr(lab.prefix, "_vd", altered)
    assert lab.main([str(root), "vd54", "--seal", seal]) == 2
    streams = capsys.readouterr()
    assert streams.out == "" and streams.err == "FT96-X order divergence\n"
    assert not (root / "ft96-vd54").exists()


def test_verification_never_replaces_prior_report(archive, capsys):
    root, seal, _, _ = archive
    cli = [str(root), "vd54", "--seal", seal]
    pin = lab.evaluate(root, "vd54", seal)
    path = root / "ft96-vd54" / "summary.json"
    for more in (
        ["--verify", "0" * 64],
        ["--seal", seal],
        ["--verify", pin, "--verify", pin],
    ):
        assert lab.main([*cli, *more]) == 2
        assert sha(path.read_bytes()) == pin
    path.write_bytes(b"{}")
    assert lab.main([*cli, "--verify", pin]) == 2
    assert path.read_bytes() == b"{}"
    captured = capsys.readouterr()
    assert captured.out == "" and captured.err == "FT96-X invalid\n" * 4


def test_vd86_reverse_drift_survives_new_external_pins(tmp_path, capsys):
    root = tmp_path.resolve()
    pins = _install(root)
    lab.fresh.evaluate(root, pins)
    path = root / lab.fresh.FOLDER / "reverse.jsonl"
    events = [json.loads(line) for line in path.read_bytes().splitlines()]
    events[0]["guard"] += 1
    path.write_bytes(b"".join(map(encode, events)))
    receipt = root / lab.fresh.OUT / "summary.json"
    doc = json.loads(receipt.read_bytes())
    doc["inputs"]["captures"]["reverse"] = sha(path.read_bytes())
    receipt.write_bytes(encode(doc))
    assert lab.main([str(root), "vd86", "--seal", sha(receipt.read_bytes())]) == 2
    captured = capsys.readouterr()
    assert captured.out == "" and captured.err == "FT96-X order divergence\n"
    assert not (root / "ft96-vd86").exists()
