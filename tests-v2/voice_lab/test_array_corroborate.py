"""AR378. Check both counterfactuals from a shared, invented house."""

import json
import os

import pytest

import array_corroborate as d
from experiment import Invalid
from hybrid_run import encode, sha
from test_array_house_audit import _answer, _Bank, _batch, _OFF
from test_array_rival_origin import flags, mark


def _ask(body):
    rows = []
    for line in body.splitlines():
        q = json.loads(line)
        r = _answer(q, sha(body))
        if q["ambiguous"]:
            assert q["room"] == "cocina" and not q["solo"]
            r.update(
                clarification=True,
                reason="ask_explicit_room",
                posts=[],
                receipts=[],
                confirmed=False,
                tail_checked=False,
                final=dict.fromkeys(r["final"], q["initial_on"]),
            )
        rows.append(encode(r))
    return b"".join(rows)


@pytest.fixture
def run(tmp_path, monkeypatch):
    root = tmp_path.resolve()
    root.chmod(0o700)
    b = _Bank()
    for p in range(3):
        b.emit(1, _OFF, profile=p, room=2)
    grid = (*b.inputs(), b.meta)
    cases, slots = grid[:2]
    masks = [dict(flags(), origin="unpublished") for _ in slots]
    for i in range(8, 14):
        masks[i] = dict(mark(), origin="clear_other")
    counts = d.origin.acoustic(cases, slots, masks)
    other = dict(
        any_run=dict(eq=dict(all=dict(clear_source_one=1, clear_source_two=0)))
    )
    replay = dict(
        flags=sha(encode(masks)), tune=sha(encode(counts)), reserve=sha(encode(other))
    )
    for m in d.MODES:
        changes = d.origin.intervene(slots, masks, m)
        replay[m] = sha(encode(d.origin.check_scripts(grid, changes, masks, m)))
    base = d.house.evaluate(*grid, _batch)[-1]
    original = d.effects.report(cases, slots, base, b.meta)
    monkeypatch.setattr(d.old, "GRID", d.house._stamp(*grid))
    monkeypatch.setattr(d, "REPLAY", replay)
    monkeypatch.setattr(d.origin, "baseline", lambda r: (grid, {}, base, original))
    monkeypatch.setattr(d.origin, "measure", lambda *a: masks)
    monkeypatch.setattr(d.reserve, "analyze", lambda *a: other)
    monkeypatch.setattr(d, "_snapshot", lambda root: 0)
    monkeypatch.setattr(d, "_source", lambda: dict(driver="a" * 40))
    target = (root / "fake", ())
    monkeypatch.setattr(d.simulator, "target", lambda: target)
    calls = []

    def execute(r, b, s, body):
        assert r == root and (b, s) == target
        calls.append(sha(body))
        return _ask(body)

    monkeypatch.setattr(d.simulator, "execute", execute)
    return root, calls, masks


def test_two_complete_crosses_and_replay_without_executable(run, monkeypatch):
    root, calls, _ = run
    seal = d.run(root)
    files = d._stored(root / d.OUT, seal)
    doc = json.loads(files[d.INDEX])
    assert doc["order"] == list(d.ORDER)
    assert calls == [doc["receipts"][k]["batch"] for k in d.ORDER]
    assert len({s["binding"] for s in doc["receipts"].values()}) == 24
    results = json.loads(files[d.REPORT])["results"]
    assert results["one"]["decision"]["discard_increment"]
    assert not results["two"]["decision"]["discard_increment"]
    assert not doc["automatic_promotion"] and not doc["physical_actions_measured"]
    for arm in results["two"]["winners"].values():
        off = arm["groups"]["off_here"]
        assert (
            off["wrong_off_before"]
            == off["wrong_off_removed"]
            == off["wrong_off_clarified"]
            == 3
        )
        assert not off["wrong_off_after"] and not arm["veto"]
    monkeypatch.setattr(d.simulator, "target", pytest.fail)
    monkeypatch.setattr(d.simulator, "execute", pytest.fail)
    with pytest.raises(Invalid, match="ar378_exists"):
        d.run(root)
    assert d.run(root, verify=seal) == seal
    with pytest.raises(Invalid):
        d.run(root, verify="0" * 64)
    monkeypatch.setattr(d, "_source", lambda: dict(driver="b" * 40))
    with pytest.raises(Invalid, match="ar378_reconstruction"):
        d.run(root, verify=seal)


@pytest.mark.parametrize("key", ["flags", "tune", "reserve", "one", "two"])
def test_no_simulator_before_complete_preflight(run, key):
    root, calls, _ = run
    d.REPLAY[key] = "a" * 64
    with pytest.raises(Invalid, match="ar378_(acoustics|batches)"):
        d.run(root)
    assert not calls and not (root / d.OUT).exists()


def test_midflight_input_change_does_not_publish(run, monkeypatch):
    root, calls, masks = run

    def tamper(*args):
        masks[8]["one"] = False
        calls.append(True)
        return _ask(args[-1])

    monkeypatch.setattr(d.simulator, "execute", tamper)
    with pytest.raises(Invalid, match="ar378_drift"):
        d.run(root)
    assert len(calls) == 24 and not (root / d.OUT).exists()


def test_unremoved_or_new_wrong_room_or_risk_block_even_improved_totals(run):
    root, _, _ = run
    grid, base, prior, masks, tune, other, _ = d._load(root)
    data = d._prepare(grid, masks, "two")[0]
    cases, slots, _, _, meta = grid
    # The double continues to turn off the wrong room even after the objection.
    after = d.house.evaluate(*data, _batch)[-1]
    current = d.effects.report(cases, data[1], after, meta)
    delta = d.paired.report(cases, slots, data[1], meta, base, after)
    summary = d._decision("two", tune, other, prior, current, delta)
    assert summary["discard_increment"] and summary["unresolved"]
    assert all(d["blockers"]["not_removed"] == 3 for d in summary["arms"].values())
    panel = delta["wla2"]
    panel["veto"].clear()
    with pytest.raises(Invalid, match="ar378_veto"):
        d._check(delta)
    panel["groups"]["other_implicit"]["n"] = True
    with pytest.raises(Invalid, match="ar378_counters"):
        d._check(delta)


@pytest.mark.parametrize("change", ["extra", "symlink", "mode", "content", "missing"])
def test_replay_rejects_modified_inventory(tmp_path, change):
    root = tmp_path.resolve()
    root.chmod(0o700)
    out = root / d.OUT
    files = {k: encode(k) for k in (*d.ORDER, d.REPORT)}
    files[d.INDEX] = encode(
        dict(
            schema="nexa-ar378-index-v1",
            order=list(d.ORDER),
            outputs={k: sha(v) for k, v in files.items()},
        )
    )
    seal = sha(files[d.INDEX])
    d.store.store_new(root, out, files)
    assert d._stored(out, seal) == files
    p = out / d.ORDER[-1]
    if change == "extra":
        (out / "extra").write_bytes(b"junk")
    if change == "mode":
        os.chmod(p, 0o644)
    if change == "content":
        p.write_bytes(files[d.ORDER[0]])
    if change in {"symlink", "missing"}:
        p.unlink()
        if change == "symlink":
            p.symlink_to(out / d.ORDER[0])
    with pytest.raises(Invalid):
        d._stored(out, seal)


@pytest.mark.parametrize("argv", [["--acquire"] * 2, ["--verify", "a"] * 2])
def test_duplicate_operation_is_rejected(argv, capsys):
    assert d.main([".", *argv]) == 2
    assert capsys.readouterr().err == "AR378 measurement failed\n"
