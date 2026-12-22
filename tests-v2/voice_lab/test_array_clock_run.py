"""AR413. Proof boundaries and retrieval of all 144 synthetic receipts."""

from copy import deepcopy

import pytest

import array_clock_run as lab
from experiment import Invalid
from hybrid_run import encode, sha
from test_array_clock_parse import receipt_data


def _doc():
    return dict(
        schema="ar413-synthetic-clock-v1",
        source=lab.ACQUISITION,
        scope=lab.SCOPE,
        binary=lab.EXECUTABLE,
        files={f"{i:02d}.jsonl": sha(bytes([i])) for i in range(24)},
    )


@pytest.mark.parametrize(
    "bad", ["schema", "source", "scope", "binary", "extra", "duplicate", "inc", "pin"]
)
def test_input_seals_cover_every_batch_and_build(bad):
    doc = _doc()
    assert lab._index(encode(doc)) == doc["files"]
    if bad == "pin":
        doc["files"]["23.jsonl"] = False
    elif bad == "inc":
        del doc["files"]["00.jsonl"]
    elif bad == "duplicate":
        with pytest.raises(Invalid, match="ar413_index"):
            lab._index(b'{"scope":1,' + encode(doc)[1:])
        return
    else:
        doc[bad] = "0" * 64
    with pytest.raises(Invalid):
        lab._index(encode(doc))


@pytest.mark.parametrize(
    "bad", ["short", "extra", "newline", "duplicate", "wrong_arm", "wrong_order"]
)
def test_six_ordered_trials_required(monkeypatch, bad):
    plan = lab.parse.calendar(23)

    def accept(row, expected, ref):
        if row != expected or row["index"] != ref:
            raise Invalid("order")
        return row, dict(frames=4)

    monkeypatch.setattr(lab.parse, "parse", accept)
    raw = b"".join(map(encode, plan))
    assert len(lab._batch(23, raw, {8: [8]})) == 6
    if bad == "short":
        raw = raw.split(b"\n", 1)[1]
    if bad == "extra":
        raw += encode(plan[0])
    if bad == "newline":
        raw = raw[:-1]
    if bad == "duplicate":
        raw = raw.replace(b'"run":2', b'"run":2,"run":2', 1)
    if bad == "wrong_arm":
        raw = raw.replace(b'"observe":false', b'"observe":true')
    if bad == "wrong_order":
        raw = b"".join(map(encode, reversed(plan)))
    with pytest.raises(Invalid):
        lab._batch(23, raw, {8: [8]})


def _private(tmp_path):
    root = tmp_path / "root"
    root.mkdir(mode=0o700)
    return root


def test_parse_real_receipt_shape_in_all_six_arms():
    data = receipt_data()
    rows = []
    for arm in lab.parse.calendar(8):
        obs = deepcopy(data.o)
        lag = arm["delay"] * 1_000_000
        obs["stall"][1] += lag
        if arm["observe"]:
            for frame in obs["frames"][47:]:
                frame[0]["observed"] += lag
        else:
            obs["frames"] = []
        rows.append(encode(dict(data.row, **arm, observed=obs)))
    proofs = {936: data.args[2:]}
    body = b"".join(rows)
    actual = lab._batch(8, body, proofs)
    assert [item["frames"] for _, item in actual] == [0] + [212] * 5
    assert all(d["publications"] == d["historical"] for d, _ in actual)
    for bad in (rows[::-1], [rows[0], rows[0], *rows[2:]], rows[:-1]):
        with pytest.raises(Invalid):
            lab._batch(8, b"".join(bad), proofs)
    with pytest.raises(Invalid, match="ar413_partial"):
        lab._batch(8, body.replace(b"\n", b"\r", 1), proofs)


def test_measure_binds_each_group_before_aggregating(tmp_path, monkeypatch):
    root = _private(tmp_path)
    old = root / "ar369-first"
    data = root / lab.CAPTURE
    for p in (data, old):
        p.mkdir(mode=0o700)
    for name in lab.OLD:
        lab.store.publish(old / name, b"past")
    doc = _doc()
    for i in range(24):
        lab.store.publish(data / f"{i:02d}.jsonl", bytes([i]))
    raw = encode(doc)
    lab.store.publish(data / "index.json", raw)
    monkeypatch.setattr(lab, "_past", lambda path: None)

    def fake(i, body, proofs):
        assert body == bytes([i]) and proofs is None
        return [(r, dict(frames=i)) for r in lab.parse.calendar(i)]

    monkeypatch.setattr(lab, "_batch", fake)
    monkeypatch.setattr(lab.score, "report", lambda rows: dict(n=len(rows)))
    result = lab.store.record(lab._measure(root, sha(raw), {}), "test")
    assert result["report"]["n"] == len(result["clocks"]) == len(result["rows"]) == 144
    assert result["input"] == sha(raw)
    assert result["synthetic_only"] and result["retrospective"]
    for key in (
        "physical_actions_measured",
        "hardware_measured",
        "production_authorized_by_report",
        "independent_validation",
    ):
        assert result[key] is False
    (data / "23.jsonl").write_bytes(b"other")
    with pytest.raises(Invalid, match="ac7_seal"):
        lab._measure(root, sha(raw), {})


@pytest.mark.parametrize("bad", ["changed", "input", "output", "files", "recomputed"])
def test_publish_once_and_recompute_without_overwrite(monkeypatch, tmp_path, bad):
    root = _private(tmp_path)
    pin = sha(b"inputs")
    raw = encode({"ok": True})
    monkeypatch.setattr(lab, "_source", lambda: dict(driver="d" * 40))
    monkeypatch.setattr(lab, "_measure", lambda *_: raw)
    result = lab.run(root, pin)
    assert result == sha(raw) == lab.run(root, pin, result)
    with pytest.raises(Invalid, match="ar413_exists"):
        lab.run(root, pin)
    folder = root / lab.REPORT
    if bad == "changed":
        (folder / lab.NAME).write_bytes(b"x")
    if bad == "input":
        pin = True
    if bad == "output":
        result = sha(b"different")
    if bad == "files":
        lab.store.publish(folder / "extra", b"x")
    if bad == "recomputed":
        monkeypatch.setattr(lab, "_measure", lambda *_: b"changed")
    saved = {p.name: p.read_bytes() for p in folder.iterdir()}
    with pytest.raises(Invalid):
        lab.run(root, pin, result)
    assert {p.name: p.read_bytes() for p in folder.iterdir()} == saved


def test_cli_never_emits_files_or_contents_when_invalid(capsys, tmp_path):
    root = _private(tmp_path)
    for argv in (
        [],
        [str(root), "private-path", "--verify", "pin"],
        [str(root), "other", "--acquire", "--acquire"],
        [str(root), "private-path", "--acquire"],
    ):
        assert lab.main(argv) == 2
        out, err = capsys.readouterr()
        assert not out and err == "AR413 experiment failed\n"
        assert not list(root.iterdir())
