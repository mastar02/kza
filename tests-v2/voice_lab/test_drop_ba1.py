"""Synthetic FT104-X BA1 joins, in private temporary folders only."""

import json

import pytest

import drop_ba1 as lab
from experiment import Invalid
from hybrid_run import encode, sha
from test_onset_evidence import _ba1, _write


def _build(root, patch):
    seal, activities = _ba1(root, patch)
    baseline = lab.onset.evaluate(root, "ba1", seal, activities)
    source = root / lab.comparison.prefix.FOLDERS["ba1"]
    folder = root / "ft104d-ba1"
    folder.mkdir(mode=0o700)
    _write(folder, "build", f"{lab.drop.TARGET} {lab.drop.BINARY}\n".encode())
    pins = []
    for arm in ("af", "bf", "br", "ar"):
        for split in ("tune", "holdout", "guard"):
            name = f"{arm}-{split}"
            raw = (source / (name + ".jsonl")).read_bytes()
            events = [json.loads(line) for line in raw.splitlines()]
            log = []
            for ordinal, event in enumerate(events, 1):
                causes = []
                if name == "af-holdout" and ordinal == 1:
                    causes = ["worker_timeout"]
                if name == "ar-holdout" and ordinal == 1:
                    causes = ["empty_text"]
                if name == "br-guard" and ordinal == 576:
                    causes = ["worker_timeout"]
                if name == "bf-tune" and ordinal == 348:
                    event["peak"] = event["trace"][0][0] = 0.125
                if arm == "ar":
                    event["max_wake_ms"] = event["trace"][0][-1] = 0.75
                event["dropped"] = len(causes)
                drops = [dict(stage="secondary_verification", cause=c) for c in causes]
                log.append(
                    b"FT104 "
                    + encode(dict(ordinal=ordinal, dropped=len(causes), drops=drops))
                )
            pins.append(_write(folder, name + ".jsonl", b"".join(map(encode, events))))
            pins.append(_write(folder, name + ".log", b"".join(log)))
    return baseline, pins


def test_complete_reconstruction_preserves_global_positions_and_receipt_scope(
    tmp_path, monkeypatch, capsys
):
    root = tmp_path.resolve()
    baseline, pins = _build(root, monkeypatch)
    args = [str(root), baseline, "1", *pins]
    assert lab.main(args) == 0
    pin = capsys.readouterr().out.strip()
    out = root / "ft104x-ba1"
    snapshot, data = lab.onset._sealed(out, pin)
    doc = json.loads(data)
    assert doc["baseline"] == baseline and doc["suite"] == "ba1"
    assert doc["streams"] == dict(zip(lab.NAMES, pins, strict=True))
    assert {"drop_ba1", "drop_compare", "drop_receipts"} <= doc["source"].keys()
    assert doc["diagnostic_only"] and not doc["production_authorized_by_report"]
    assert (
        not doc["native_receipts_available"] and not doc["historical_causes_attributed"]
    )
    assert b"tune-0-000-0" not in data and b"synthetic-sentinel" not in data
    result = doc["result"]
    assert result["readable"] == list(range(1204))
    assert result["pairs"] == dict(aa=1204, bb=1204, native_af=1204, native_ar=1204)
    assert result["disagreements"] == dict(aa=1, bb=2, native_af=1, native_ar=1)
    [a] = result["details"]["aa"]
    assert (a["position"], a["request"], a["split"]) == (348, True, "holdout")
    assert not a["content_changed"] and a["receipt_changed"]
    assert a["left"]["reasons"] == [["secondary_verification", "worker_timeout"]]
    assert a["right"]["reasons"] == [["secondary_verification", "empty_text"]]
    for side in ("native_af", "native_ar"):
        [old] = result["details"][side]
        assert old["position"] == 348 and old["content_changed"]
        assert old["left"]["reasons"] is old["receipt_changed"] is None
    first, last = result["details"]["bb"]
    assert first["position"] == 347 and first["detector_changed"]
    assert not first["receipt_changed"] and not last["detector_changed"]
    assert last["position"] == 1203 and last["receipt_changed"]
    assert last["right"]["dropped"] == 1 and not last["request"]
    assert result["per_arm"]["br"] == dict(
        waves=1204, with_drop=1, counts={"secondary_verification/worker_timeout": 1}
    )
    groups = result["groups"]
    for s, expected in (
        ("", (1204, 222, 982)),
        ("split/tune/", (348, 102, 246)),
        ("split/holdout/", (280, 120, 160)),
        ("split/guard/", (576, 0, 576)),
    ):
        assert (
            tuple(groups[s + k]["waves"] for k in ("all", "request", "control"))
            == expected
        )
        assert groups[s + "all"]["pairs"]["native_ar"]["receipt_changed"] is None
    assert groups["request"]["pairs"]["aa"]["receipt_changed"] == 1
    assert groups["control"]["pairs"]["bb"]["content_changed"] == 2
    assert groups["split/guard/control"]["per_arm"]["br"]["with_drop"] == 1
    assert lab.main(args + ["--verify", pin]) == 0
    assert capsys.readouterr().out.strip() == pin
    assert lab.main(args) == 2
    assert lab.main(args + ["--verify", pin] * 2) == 2
    assert lab.main(args + ["--verify", sha(b"other")]) == 2
    with pytest.raises(Invalid, match="^ac7_seal$"):
        lab.run(root, sha(b"other FT97"), 1, pins, pin)
    assert lab.onset._sealed(out, pin) == (snapshot, data)


def test_inputs_cannot_move_between_partitions_or_ordinals(tmp_path, monkeypatch):
    root = tmp_path.resolve()
    baseline, pins = _build(root, monkeypatch)
    folder = root / "ft104d-ba1"
    _, seals = lab._parts(1, pins)
    slots, native, _, _ = lab.comparison._reference(root, "ba1", baseline)
    parts = lab._partitions(slots)

    def stream():
        return lab._stream(folder, seals, "br", slots, parts)

    seen = []
    read = lab.comparison.read

    def track(path, limit):
        seen.append(path.name)
        return read(path, limit)

    monkeypatch.setattr(lab.comparison, "read", track)
    rows = stream()
    assert len(rows) == 1204
    assert seen == ["br-guard.jsonl", "br-holdout.jsonl", "br-tune.jsonl"]
    with pytest.raises(Invalid, match="^ft104_slots$"):
        lab._partitions([slots[0], *slots[:-1]])
    for change in (dict(id="different"), dict(sha256=sha(b"other wave"))):
        old = [dict(native[0], **change), *native[1:]]
        with pytest.raises(Invalid, match="^ft104_identity$"):
            lab._report(slots, old, dict.fromkeys(lab.RUNS, rows))
    for name, bad_pin, reason in (
        ("br-guard.jsonl", "ft104_stream", "ea1_order"),
        ("br-guard.log", "ac7_seal", "ft104_ordinal"),
    ):
        path = folder / name
        raw = path.read_bytes()
        path.write_bytes(b"".join(raw.splitlines(keepends=True)[::-1]))
        with pytest.raises(Invalid, match="^" + bad_pin + "$"):
            stream()
        seals[name] = sha(path.read_bytes())
        with pytest.raises(Invalid, match="^" + reason + "$"):
            stream()
        path.write_bytes(raw)
        seals[name] = sha(raw)
    for other, reason in (
        ("br-tune.log", "ft104_lines"),
        ("ar-guard.log", "ft104_counter"),
    ):
        path = folder / "br-guard.log"
        path.write_bytes((folder / other).read_bytes())
        seals[path.name] = sha(path.read_bytes())
        with pytest.raises(Invalid, match="^" + reason + "$"):
            stream()


def test_later_attempt_and_recheck_cannot_publish_after_drift(tmp_path, monkeypatch):
    root = tmp_path.resolve()
    baseline, pins = _build(root, monkeypatch)
    folder = root / "ft104d-ba1-3"
    (root / "ft104d-ba1").rename(folder)
    out = root / "ft104x-ba1-3"
    before = lab._report

    def mutate(*args):
        panel = before(*args)
        (folder / "ar-holdout.log").write_bytes(b"")
        return panel

    monkeypatch.setattr(lab, "_report", mutate)
    with pytest.raises(Invalid, match="^ft104_binding$"):
        lab.run(root, baseline, 3, pins)
    assert not out.exists()
    (folder / "build").write_bytes(b"other build\n")
    with pytest.raises(Invalid, match="^ft104_build$"):
        lab.run(root, baseline, 3, pins)
    _write(folder, "extra", b"unexpected")
    with pytest.raises(Invalid, match="^ft104_files$"):
        lab.run(root, baseline, 3, pins)


def test_attempt_and_pin_domain():
    pins = [sha(b"fixture")] * 24
    for i, suffix in enumerate(("", "-2", "-3", "-4"), 1):
        assert lab._parts(i, pins)[0] == "ba1" + suffix
    for i in (0, 5, False, True, 1.0, None):
        with pytest.raises(Invalid, match="^ft104_attempt$"):
            lab._parts(i, pins)
    for bad in (pins[:-1], pins + [pins[0]], tuple(pins)):
        with pytest.raises(Invalid, match="^ft104_seals$"):
            lab._parts(1, bad)
    with pytest.raises(Invalid, match="^vd54d_pin$"):
        lab._parts(1, [*pins[:-1], "A" * 64])


def test_multiple_receipts_count_drops_and_waves_separately():
    pair = ("secondary_verification", "worker_timeout")
    rows = [(dict(dropped=2), [pair, pair]), (dict(dropped=0), [])]
    assert lab._tally(rows, {0, 1}) == dict(
        waves=2, with_drop=1, counts={"/".join(pair): 2}
    )
    rows[0][1].pop()
    with pytest.raises(Invalid, match="^ft104_tally$"):
        lab._tally(rows, {0, 1})
    rows[1][1].append(pair)
    with pytest.raises(Invalid, match="^ft104_tally$"):
        lab._tally(rows, {0, 1})
    rows[0][0]["dropped"] = True
    with pytest.raises(Invalid, match="^ft104_tally$"):
        lab._tally(rows, {0})


@pytest.mark.parametrize("key", ["RUNS", "SPLITS", "TIMER_FIELDS"])
def test_positional_pin_contract(monkeypatch, key):
    target = lab.comparison.capture if key == "TIMER_FIELDS" else lab
    monkeypatch.setattr(target, key, tuple(reversed(getattr(target, key))))
    with pytest.raises(Invalid, match="^ft104_contract$"):
        lab._parts(1, [sha(b"fixture")] * 24)


def test_wrong_partition_and_extra_change_fields(monkeypatch):
    slots = [
        (
            dict(split=split, request=True, id=f"{split}-{i}", sha256=sha(b"example")),
            b"pcm",
            None,
        )
        for split, total in zip(lab.SPLITS, (348, 280, 576), strict=True)
        for i in range(total)
    ]
    parts = lab._partitions(slots)
    monkeypatch.setattr(lab.onset, "_schedule", lambda *args: [p for _, p in parts])
    for key, bad in (("split", "guard"), ("id", "not-bound")):
        badslot = (slots[0][0] | {key: bad}, *slots[0][1:])
        with pytest.raises(Invalid, match="^ft104_slots$"):
            lab._partitions([badslot, *slots[1:]])
    row = slots[0][0]
    monkeypatch.setattr(
        lab.drop, "_contrast", lambda *args: {"debug": "synthetic-sentinel"}
    )
    with pytest.raises(Invalid, match="^ft104_fields$"):
        lab._report(slots[:1], [row], dict.fromkeys(lab.RUNS, [(row, [])]))
