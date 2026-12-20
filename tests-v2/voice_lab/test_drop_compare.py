"""Exercise FT104 on synthetic events without the runtime or a GPU."""

import json
from copy import deepcopy

import pytest

import drop_compare as lab
from experiment import Invalid
from hybrid_run import encode, sha
from test_dual_phase_events import F, idle, publish
from test_onset_evidence import _vd54, _write

PAIR = ("secondary_verification", "worker_timeout")


def _build(root, patch):
    seal, activities = _vd54(root, patch)
    baseline = lab.onset.evaluate(root, "vd54", seal, activities)
    folder = root / "ft104d-vd54"
    folder.mkdir(mode=0o700)
    patch.setattr(lab, "BINARY", sha(b"fixture"))
    _write(folder, "build", f"{lab.TARGET} {lab.BINARY}\n".encode())
    source = root / lab.comparison.prefix.FOLDERS["vd54"]
    streams = []
    for arm, path in zip(
        lab.comparison.RUNS, lab.comparison.prefix._paths("vd54"), strict=True
    ):
        events = [json.loads(e) for e in (source / path).read_bytes().splitlines()]
        log = []
        for ordinal, e in enumerate(events, 1):
            drops = []
            if (arm, e["id"]) in (
                ("af", lab.onset.adapter.label(2)),
                ("br", lab.onset.adapter.label(242)),
            ):
                e.update(dropped=1)
                drops.append(dict(stage=PAIR[0], cause=PAIR[1]))
            if arm == "ar":
                e["trace"][0][-1] += 0.5
                e["max_wake_ms"] = max(t[-1] for t in e["trace"])
            log.append(
                b"FT104 "
                + encode(dict(ordinal=ordinal, dropped=e["dropped"], drops=drops))
            )
        streams.append(_write(folder, arm + ".jsonl", b"".join(map(encode, events))))
        streams.append(_write(folder, arm + ".log", b"".join(log)))
    return baseline, streams


def test_bound_wave_positions_both_orders_and_private_store(
    tmp_path, monkeypatch, capsys
):
    root = tmp_path.resolve()
    baseline, seals = _build(root, monkeypatch)
    args = [str(root), baseline, "1", *seals]
    assert lab.main(args) == 0
    pin = capsys.readouterr().out.strip()
    folder = root / "ft104x-vd54"
    data = lab.onset._sealed(folder, pin)[1]
    doc = json.loads(data)
    assert not doc["production_authorized_by_report"] and doc["diagnostic_only"]
    assert doc["streams"] == dict(zip(lab.NAMES, seals, strict=True))
    assert b"synthetic-sentinel" not in data
    panel = doc["result"]
    assert len(panel["pairs"]) == 12 and set(panel["pairs"].values()) == {236}
    assert len(panel["readable"]) == 236 and 90 not in panel["readable"]
    assert panel["per_arm"]["br"] == dict(
        waves=472, with_drop=1, counts={"/".join(PAIR): 1}
    )
    assert panel["disagreements"] == dict(
        twins_af=1,
        twins_bf=0,
        twins_ar=0,
        twins_br=1,
        aa_first=1,
        aa_other=0,
        bb_first=0,
        bb_other=1,
        native_af_first=1,
        native_af_other=0,
        native_ar_first=0,
        native_ar_other=0,
    )
    for arm, side in (("af", "left"), ("br", "right")):
        [row] = panel["details"]["twins_" + arm]
        assert (
            row["position"] == 2 and row["content_changed"] and row["receipt_changed"]
        )
        assert not row["detector_changed"]
        assert row[side]["reasons"] == [list(PAIR)]
    assert panel["details"]["native_af_first"][0]["receipt_changed"] is None
    assert (
        lab.main(args + ["--verify", pin]) == 0
        and capsys.readouterr().out.strip() == pin
    )
    assert lab.main(args) == 2
    assert lab.main(args + ["--verify", pin] * 2) == 2
    assert lab.main(args + ["--verify", sha(b"wrong")]) == 2
    assert lab.main(args[:-1] + [sha(b"wrong"), "--verify", pin]) == 2
    path = root / "ft104d-vd54"
    old = (path / "br.log").read_bytes()
    (path / "br.log").write_bytes((path / "af.log").read_bytes())
    moved = seals.copy()
    moved[lab.NAMES.index("br.log")] = seals[lab.NAMES.index("af.log")]
    with pytest.raises(Invalid, match="^ft104_counter$"):
        lab.run(root, baseline, 1, moved, pin)
    (path / "br.log").write_bytes(old)
    (path / "af.jsonl").chmod(0o644)
    assert lab.main(args + ["--verify", pin]) == 2
    (path / "af.jsonl").chmod(0o600)
    _write(path, "extra", b"extra")
    assert lab.main(args + ["--verify", pin]) == 2


@pytest.mark.parametrize("i", [0, 1, 2, 3, 4, 5, True, False, 0.0, -1, None])
def test_attempt(i):
    pins = [sha(b"fixture")] * 8
    if type(i) is int and 1 <= i <= 4:
        assert lab._parts(i, pins)[0] == ("vd54" if i == 1 else f"vd54-{i}")
    else:
        with pytest.raises(Invalid):
            lab._parts(i, pins)
    for bad in [pins[:7], pins + [pins[0]], [None] * 8, "a" * 8, ["A" * 64] * 8]:
        with pytest.raises(Invalid):
            lab._parts(1, bad)


def test_side_effects_are_closed_and_lost_receipts_are_not_invented():
    e = idle(dict(id="one", samples=70 * F, sha256=sha(b"pcm")))
    publish(e)
    second = deepcopy(e)
    second.update(id="two", clips=[], dropped=1)
    delta = lab._contrast((e, []), (second, [PAIR]))
    assert delta["left"]["kinds"] == [5] and delta["right"]["kinds"] == []
    assert delta["content_changed"] and delta["receipt_changed"]
    assert not delta["detector_changed"]
    assert b"synthetic-sentinel" not in encode(delta)
    assert lab._contrast((second, None), (second, [PAIR])) is None
    assert lab._contrast((second, [PAIR]), (e, None))["receipt_changed"] is None
    delta = lab._contrast((second, [("capture", "discontinuity")]), (second, [PAIR]))
    assert delta["receipt_changed"] and not delta["content_changed"]
    third = deepcopy(e)
    third["clips"][0]["shadow_ms"] += 500
    third["trace"][0][-1] = 20.0
    third["max_wake_ms"] = 20.0
    assert lab._contrast((e, []), (third, [])) is None
    third["clips"][0]["leading_speech_cut"] = True
    cut = lab._contrast((e, []), (third, []))
    assert cut["content_changed"] and not cut["detector_changed"]
    third = deepcopy(e)
    third["trace"][0][0] = 0.1
    assert lab._contrast((e, []), (third, []))["detector_changed"]
    with pytest.raises(Invalid):
        lab._contrast((e, []), (dict(e, sha256=sha(b"other")), []))


def test_mid_read_replacement_aborts_publication(tmp_path, monkeypatch):
    root = tmp_path.resolve()
    baseline, seals = _build(root, monkeypatch)
    original = lab._report

    def changed(*a):
        data = original(*a)
        path = root / "ft104d-vd54" / "br.log"
        _write(path.parent, "sibling", path.read_bytes())
        (path.parent / "sibling").replace(path)
        return data

    monkeypatch.setattr(lab, "_report", changed)
    with pytest.raises(Invalid, match="ft104_binding"):
        lab.run(root, baseline, 1, seals)
    assert not (root / "ft104x-vd54").exists()


def test_alternate_attempt_excludes_crossed_build_and_event_bytes(
    tmp_path, monkeypatch
):
    root = tmp_path.resolve()
    baseline, seals = _build(root, monkeypatch)
    folder = root / "ft104d-vd54-2"
    (root / "ft104d-vd54").rename(folder)
    build = folder / "build"
    original = build.read_bytes()
    build.write_bytes(b"other\n")
    with pytest.raises(Invalid, match="^ft104_build$"):
        lab.run(root, baseline, 2, seals)
    build.write_bytes(original)
    wrong = seals.copy()
    wrong[lab.NAMES.index("af.jsonl")] = sha(b"wrong")
    with pytest.raises(Invalid, match="^ft104_stream$"):
        lab.run(root, baseline, 2, wrong)
    assert not (root / "ft104x-vd54-2").exists()
    pin = lab.run(root, baseline, 2, seals)
    assert lab.run(root, baseline, 2, seals, pin) == pin
    data = lab.onset._sealed(root / "ft104x-vd54-2", pin)[1]
    assert json.loads(data)["attempt"] == 2
    assert "id" in json.loads(data)["ignored_for_content"]
