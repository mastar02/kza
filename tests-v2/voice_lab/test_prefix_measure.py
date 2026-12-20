"""FT85-R. Tiny numeric streams. No live models or production actions."""

from copy import deepcopy
import json

import pytest

from experiment import Invalid
from hybrid_run import encode, sha
import prefix_measure as lab
import profile_stage as store
from test_prefix_geometry import _fixture


def test_pinned_launch_order_is_explicit():
    assert lab._paths("ba1") == [
        f"{r}-{s}.jsonl"
        for r in ("af", "bf", "br", "ar")
        for s in ("tune", "holdout", "guard")
    ]
    assert lab._paths("vd54") == [
        "a-forward.jsonl",
        "b-forward.jsonl",
        "b-reverse.jsonl",
        "a-reverse.jsonl",
    ]
    assert lab.BUILDS.count(lab.BINARY.encode()) == 2
    with pytest.raises(Invalid):
        lab._schedule("home", ["0" * 64] * 4)
    with pytest.raises(Invalid):
        lab._schedule("ba1", ["0" * 64] * 4)
    with pytest.raises(Invalid):
        lab._schedule("vd54", ["0" * 64] * 3 + [None])


@pytest.mark.parametrize(
    "field",
    ["status", "score", "clock", "alias", "unavailable", "clips", "trace", "sha"],
)
def test_two_synthesis_generations_vote_once_or_fail(field):
    slots, runs = _fixture({}, dict(missing=True))
    a = runs["af"]
    b = deepcopy(runs["ar"])
    if field == "status":
        b[0]["guard"] += 1
    if field == "score":
        b[0]["clips"][0]["score"] = 0.42
    if field == "alias":
        b[0]["id"] = "blind-vd54-240"
    if field == "unavailable":
        b[1] = deepcopy(b[0])
    if field == "clips":
        b[0]["clips"].clear()
    if field == "trace":
        b[0]["trace"][0][0] = 0.867
    if field == "sha":
        b[0]["sha256"] = "6" * 64
    if field in ("alias", "clock"):
        assert lab._replicas(a + b, len(slots)) == a
    else:
        with pytest.raises(Invalid, match="ft85r_duplicate"):
            lab._replicas(a + b, len(slots))


@pytest.mark.parametrize(
    "change",
    ["valid", "rms", "shift", "missing", "extra", "duplicate", "last", "trailing"],
)
def test_events_bound_to_order_frames_and_pcm(change):
    slots, runs = _fixture({}, dict(cut=True))
    events = runs["af"]
    group = {e["id"]: t[2] for e, t in zip(events, slots, strict=True)}
    pcm = {e["id"]: t[1] for e, t in zip(events, slots, strict=True)}
    if change == "rms":
        pcm[events[0]["id"]] *= 0.25
    if change == "shift":
        events.reverse()
    if change == "missing":
        events.pop()
    if change == "extra":
        events.append(events[0])
    if change == "duplicate":
        events[0] = events[1]
    raw = b"".join(encode(r) for r in events)
    if change == "last":
        raw = raw[:-1]
    if change == "trailing":
        raw += b"\n"
    if change == "valid":
        assert lab._events(raw, group, pcm) == events
    else:
        with pytest.raises(Invalid):
            lab._events(raw, group, pcm)


@pytest.fixture
def setup(tmp_path, monkeypatch):
    root = tmp_path.resolve()
    root.chmod(0o700)
    folder = root / lab.FOLDERS["vd54"]
    folder.mkdir(mode=0o700)
    store.publish(folder / "builds", lab.BUILDS)
    pins = []
    for name in lab._paths("vd54"):
        data = encode(dict(name=name))
        store.publish(folder / name, data)
        pins.append(sha(data))

    def reader(path, take):
        assert path == root
        for k in lab._paths("vd54"):
            assert json.loads(take(k))["name"] == k
        return _fixture(dict(extra=3), dict(missing=True))

    monkeypatch.setattr(lab, "_vd", reader)
    return root, folder, pins


def test_new_then_immutable_replay_with_external_seal(setup, capsys):
    root, folder, pins = setup
    args = [str(root), "vd54", *pins]
    assert lab.main([*args, "--verify", "0" * 64]) == 2
    assert not (root / "ft85r-vd54").exists()
    assert lab.main(args) == 0
    pin = capsys.readouterr().out.strip()
    data = store.locked(root / "ft85r-vd54" / "summary.json", pin)
    assert b"NEVER PRINT THIS" not in data
    assert json.loads(data)["result"]["changed_slots"] == [0]
    assert lab.main([*args, "--verify", pin]) == 0
    assert capsys.readouterr().out.strip() == pin
    assert lab.main(args) == 2
    assert lab.main([*args, "--verify", "0" * 64]) == 2
    assert lab.main([str(root), "vd54", *pins[::-1], "--verify", pin]) == 2
    store.publish(root / "ft85r-vd54" / "other", b"other")
    assert lab.main([*args, "--verify", pin]) == 2


@pytest.mark.parametrize(
    "change", ["missing", "extra", "builds", "mode", "later", "race", "skip"]
)
def test_fail_closed_when_capture_or_build_drifts(setup, monkeypatch, change):
    root, folder, pins = setup
    target = folder / lab._paths("vd54")[0]
    if change == "missing":
        target.unlink()
    if change == "extra":
        store.publish(folder / "more.jsonl", b"x")
    if change == "builds":
        (folder / "builds").write_bytes(lab.BUILDS.replace(b"=1", b"=0"))
    if change == "mode":
        target.chmod(0o640)
    if change == "later":
        target.write_bytes(b"other")
    if change == "race":
        old = lab._vd

        def swap(root, take):
            pair = old(root, take)
            other = folder / "new"
            store.publish(other, target.read_bytes())
            other.replace(target)
            return pair

        monkeypatch.setattr(lab, "_vd", swap)
    if change == "skip":
        monkeypatch.setattr(lab, "_vd", lambda *a: _fixture({}))
    assert lab.main([str(root), "vd54", *pins]) == 2
    assert not (root / "ft85r-vd54").exists()
