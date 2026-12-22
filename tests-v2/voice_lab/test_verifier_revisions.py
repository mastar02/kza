"""Paired synthetic secondary calls using the fabricated WT453 FT63 server."""

from copy import deepcopy
import json
from pathlib import Path

import pytest

from experiment import Invalid
from hybrid_run import encode, sha
import test_verifier_wire as rig
import verifier_revisions as r

matrix = rig.matrix
campaign = rig.campaign
data = rig.data
archive = rig.archive
source = rig.source

PAIR = (Path("base"), Path("candidate"))


@pytest.fixture
def paired(tmp_path, monkeypatch, data, archive):
    root = tmp_path.resolve()
    root.chmod(0o700)
    calls = []
    stamp = [4, 3]
    monkeypatch.setattr(r.replay, "N", len(data[0]))
    monkeypatch.setattr(r, "_origin", lambda: {"kind": "double"})
    monkeypatch.setattr(r.replay, "_snapshot", lambda _: list(stamp))
    monkeypatch.setattr(
        r.replay, "_load", lambda _: (data, {"secondary": len(data[0])}, {})
    )

    def targets(paths):
        assert paths == PAIR
        return {s: (p, i) for i, (s, p) in enumerate(zip(r.SIDES, paths, strict=True))}

    monkeypatch.setattr(r, "_targets", targets)

    def fake(directory, binary, origin, body):
        assert directory == root
        name = rig.RUN[len(calls) // 2]
        expected = (len(calls) % 2) ^ int(name.startswith("reverse-"))
        assert binary == PAIR[expected] and origin == expected
        assert sha(body) == archive[1][name]
        calls.append((binary.name, name))
        return archive[0][name]

    monkeypatch.setattr(r.echo, "execute", fake)
    return root, calls, stamp


def test_both_directions_reopened_without_binaries(paired, archive, monkeypatch):
    root, calls, _ = paired
    pin = r.run(root, checkouts=PAIR)
    out = root / r.OUT
    files = r._stored(out, pin)
    assert len(calls) == 36 and set(calls) == {(s, n) for s in r.SIDES for n in rig.RUN}
    assert calls[:2] == [("base", rig.RUN[0]), ("candidate", rig.RUN[0])]
    assert calls[-2:] == [("candidate", rig.RUN[-1]), ("base", rig.RUN[-1])]
    h = json.loads(files[r.INDEX])
    summary = json.loads(files[r.REPORT])
    assert h["order"] == [f"{s}-{n}" for s, n in calls]
    for side, name in calls:
        slot = h["slots"][f"{side}-{name}"]
        assert slot["body"] == archive[1][name]
        assert slot["receipt"] == sha(archive[0][name])
        assert summary["summaries"][side] == archive[2]
    assert not h["controls_included"] and not summary["evidence_for_release"]
    cells = summary["paired"]["groups"]["all"]
    assert cells["n"] == 8
    assert all(
        a == b and (x, y) == (0, 0)
        for cell in cells["cells"].values()
        for a, b, x, y in cell.values()
    )
    with pytest.raises(Invalid, match="wt612_new"):
        r.run(root, checkouts=PAIR)
    monkeypatch.setattr(
        r, "_targets", lambda *_: pytest.fail("verification touched a binary")
    )
    assert r.run(root, verify=pin) == pin and len(calls) == 36


@pytest.mark.parametrize(
    "bad", ["order", "slots", "outputs", "identity", "report", "grid", "extra"]
)
def test_no_credit_after_a_forged_reseal(paired, bad):
    root, calls, _ = paired
    pin = r.run(root, checkouts=PAIR)
    out = root / r.OUT
    files = r._stored(out, pin)
    h = json.loads(files[r.INDEX])
    if bad == "order":
        h["order"][:2] = h["order"][1::-1]
    elif bad == "slots":
        h["slots"][h["order"][0]]["receipt"] = "0" * 64
    elif bad == "outputs":
        h["outputs"].pop(h["order"][-1])
    elif bad == "identity":
        h["targets"]["candidate"] = h["targets"]["base"]
    elif bad == "report":
        q = json.loads(files[r.REPORT])
        q["paired"]["groups"]["all"]["n"] -= 1
        (out / r.REPORT).write_bytes(encode(q))
        h["outputs"][r.REPORT] = sha(encode(q))
    elif bad == "grid":
        h["inputs"]["grid"] = "f" * 64
    else:
        (out / "other").touch(mode=0o600)
    (out / r.INDEX).write_bytes(encode(h))
    with pytest.raises(Invalid):
        r.run(root, verify=sha(encode(h)))
    assert len(calls) == 36


@pytest.mark.parametrize("mode", ["input", "target", "missing", "last"])
def test_no_partial_outputs_even_on_last_batch(paired, monkeypatch, mode):
    root, calls, stamp = paired
    worker = r.echo.execute
    targets = r._targets

    def fake(*args):
        reply = worker(*args)
        if len(calls) == 36:
            if mode == "input":
                stamp.reverse()
            if mode == "target":
                monkeypatch.setattr(
                    r, "_targets", lambda p: targets(p) | {"base": None}
                )
            if mode == "missing":
                return reply[:-1]
            if mode == "last":
                return b"{}\n"
        return reply

    monkeypatch.setattr(r.echo, "execute", fake)
    with pytest.raises(Invalid):
        r.run(root, checkouts=PAIR)
    assert len(calls) == 36 and not (root / r.OUT).exists()


def test_total_is_not_allowed_to_hide_a_lost_operation():
    cases = {
        "a": {"goal": "f02", "text": "Nexa, apagá las luces del escritorio."},
        "b": {"goal": "f02", "text": "Nexa, apagá la luz."},
        "c": {"goal": "f01", "text": "Nexa prendé la luz"},
    }
    off = dict.fromkeys(r.FIELDS, False)
    cols = {(s, n): {k: deepcopy(off) for k in cases} for s in r.SIDES for n in rig.RUN}
    for n in rig.RUN:
        cols["base", n]["a"]["success"] = True
        cols["candidate", n]["b"]["success"] = True
        cols["candidate", n]["c"]["risky"] = True
    result = r._contrast(cases, cols)["groups"]
    for n in rig.RUN:
        assert result["all"]["cells"][n]["risky"] == [0, 1, 0, 1]
        assert result["off"]["cells"][n]["risky"] == [0, 0, 0, 0]
        assert result["off"]["cells"][n]["success"] == [1, 1, 1, 1]
        assert result["plural"]["cells"][n]["success"] == [1, 0, 1, 0]


def test_no_implicit_mode_or_relative_target(tmp_path):
    for wrong in (None, (), ("path", "other"), PAIR, [tmp_path, tmp_path]):
        with pytest.raises(Invalid):
            r._targets(wrong)
    for opts in ({}, {"verify": "bad"}, {"checkouts": PAIR, "verify": "f" * 64}):
        with pytest.raises(Invalid):
            r.run(tmp_path, **opts)


@pytest.mark.parametrize(
    "change",
    [
        "none",
        "hash",
        "wrong_tree",
        "modified",
        "wrong_root",
        "swapped",
        "changed",
        "link",
    ],
)
def test_binary_and_checkout_are_paired_per_arm(monkeypatch, tmp_path, change):
    trees = tuple(tmp_path.resolve() / k for k in r.SIDES)
    binaries = [p / r.replay.ft.BINARY for p in trees]
    targets = {}
    for i, (p, b) in enumerate(zip(trees, binaries, strict=True)):
        b.parent.mkdir(parents=True)
        content = f"different-{i}".encode()
        b.write_bytes(content)
        b.chmod(0o700)
        targets[p.name] = (r.TARGETS[p.name][0], sha(content))
    monkeypatch.setattr(r, "TARGETS", targets)

    def git(wt, *args):
        if args[0] == "status":
            return " M src" if change == "modified" and wt == trees[0] else ""
        if args == ("rev-parse", "--show-toplevel"):
            return str(trees[0] if change == "wrong_root" else wt)
        assert args == ("rev-parse", "HEAD")
        return targets[trees[0].name if change == "wrong_tree" else wt.name][0]

    monkeypatch.setattr(r.echo, "git", git)
    if change == "hash":
        binaries[0].write_bytes(b"unexpected")
    if change == "swapped":
        trees = trees[::-1]
    if change == "link":
        original = binaries[0].rename(binaries[0].with_name("other"))
        binaries[0].symlink_to(original)
    if change == "changed":
        digest = r.exp.digest

        def changed(path):
            result = digest(path)
            if path == binaries[1]:
                path.write_bytes(b"truncated")
            return result

        monkeypatch.setattr(r.exp, "digest", changed)
    if change == "none":
        assert [x[0] for x in r._targets(trees).values()] == binaries
    else:
        with pytest.raises(Invalid):
            r._targets(trees)
