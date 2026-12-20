"""VD54-I. Preserve real crop positions and separate bit-identical synthetic repetitions."""

from itertools import product
from types import SimpleNamespace
import os

import numpy as np
import pytest

import voice_design_pass as p
import voice_design_matrix as matrix
from experiment import Invalid
from hybrid_run import sha, encode


def _pcm():
    x = (np.arange(49152, dtype=np.float32) - 24576) / 32768
    x.flags.writeable = False
    return x


def _inventory():
    x = _pcm()
    cut = x[6000:24000]
    slots = []
    views = dict(whole=[], a=[], b=[])
    arms = ([], [])
    orders = product(("forward", "reverse"), matrix.cases(), ("near", "far"))
    for i, (order, c, profile) in enumerate(orders):
        status = "ok" if i != 6 else "truncated"
        y = x if i != 6 else None
        slots.append(
            (
                c,
                order,
                profile,
                y,
                dict(status=status, native_status=status, profile=profile),
            )
        )
        views["whole"].append(sha(x) if y is not None else None)
        for n, k in enumerate(("a", "b")):
            clip = dict(start=6000, end=24000)
            ok = y is not None and i not in (2, 4 + n)
            views[k].append(sha(cut) if ok else None)
            arms[n].append(None if y is None else dict(clips=[clip] if ok else []))
    return SimpleNamespace(
        slots=slots,
        arms=arms,
        pcm={sha(x): x, sha(cut): cut},
        views=views,
        proof={"a": 1},
    )


def test_only_margin_differs_and_model_uses_one_pass_per_key():
    inv = _inventory()
    inputs, views = p.matrix(inv, True)
    assert len(inputs) == 6 and set(views) == set((*p.CORE, *p.EXTRA))
    for k in p.EXTRA:
        assert views[k][2] is None and views[k][6] is None
    assert views["a"][4] is None and views["b"][4] is not None
    assert all(len(x) == 480 for x in views.values())
    assert all(not x.flags.writeable for x in inputs.values())
    src = inv.slots[0][3]
    for k, v in {
        "pre": src[3440:24000],
        "pre_zero": np.pad(src[6000:24000], (2560, 0)),
        "post": src[6000:39360],
        "post_zero": np.pad(src[6000:24000], (0, 15360)),
    }.items():
        assert inputs[views[k][0]].tobytes() == v.tobytes()
    pcm, core = p.matrix(inv, False)
    assert len(pcm) == 2 and tuple(core) == p.CORE and core == inv.views


@pytest.mark.parametrize(
    "start,end,front",
    [(0, 23040, True), (1280, 49152, False), (2560, 114560, True), (0, 112000, False)],
)
def test_no_silence_substituted_for_absent_margin(start, end, front):
    x = np.zeros(49152 if end < 100000 else 160000, np.float32)
    assert p._border({}, x, dict(start=start, end=end), 1280, front) == (None, None)


@pytest.mark.parametrize(
    "field",
    (
        "pcm",
        "shape",
        "range",
        "nonfinite",
        "missing",
        "duplicate",
        "crop",
        "grid",
        "mutable",
    ),
)
def test_reject_damaged_inventory(field):
    inv = _inventory()
    key = inv.views["whole"][0]
    x = inv.pcm[key].copy()
    if field == "pcm":
        x[0] -= 0.002
    if field == "shape":
        x = x.reshape(2, -1)
    if field == "range":
        x[0] = 1.1
    if field == "nonfinite":
        x[0] = np.nan
    if field == "missing":
        inv.views["whole"][0] = "7" * 64
    if field == "duplicate":
        inv.pcm["8" * 64] = x
    if field == "crop":
        inv.arms[0][0]["clips"][0]["start"] = 9000
    if field == "grid":
        inv.views["a"].pop()
    if field != "mutable":
        x.flags.writeable = False
    inv.pcm[key] = x
    with pytest.raises(Invalid):
        p.matrix(inv, True)


def _read(x):
    assert not x.flags.writeable and x.ndim == 1 and x.flags.c_contiguous
    return dict(text="ensayo", tokens=3, status="ok")


def _trial(pcm):
    return dict(
        load_ns=4,
        rss_kib=3,
        diagnostics=None,
        passes=[p._pass("q17", _read, pcm, order) for order in (pcm, reversed(pcm))],
    )


def test_count_change_without_using_later_output():
    pcm, _ = p.matrix(_inventory(), False)
    measured = _trial(pcm)
    key = list(pcm)[-1]
    measured["passes"][1][0]["read"] = dict(status="empty", tokens=1, text="")
    readings, summary = p._check_inference("q17", measured, pcm)
    assert readings[key]["text"] == "ensayo"
    assert summary["divergent"] == 1 and all(
        x == 1 for x in summary["differences"].values()
    )
    assert (
        summary["forward"]["states"] == {"ok": 2}
        and summary["reverse"]["states"]["empty"] == 1
    )
    assert "ensayo" not in str(summary)


@pytest.mark.parametrize(
    "damage",
    (
        "order",
        "name",
        "status",
        "cpu",
        "wall",
        "input",
        "length",
        "tokens",
        "meta",
        "reversed",
        "bad_text",
        "extra",
        "non_eos",
        "oversize",
    ),
)
def test_malformed_run(damage):
    pcm, _ = p.matrix(_inventory(), False)
    run = _trial(pcm)
    row = run["passes"][1][0]
    if damage == "order":
        run["passes"][0].reverse()
    if damage == "name":
        row["read"]["name"] = "other"
    if damage == "status":
        row["read"]["status"] = "unknown"
    if damage == "cpu":
        row["cpu_ns"] = False
    if damage == "wall":
        row["wall_ns"] = 0
    if damage == "input":
        row["key"] = "0" * 64
    if damage == "length":
        row["samples"] -= 1
    if damage == "tokens":
        row["read"]["tokens"] = True
    if damage == "meta":
        run["diagnostics"] = {}
    if damage == "reversed":
        run["passes"][1].pop()
    if damage == "bad_text":
        row["read"]["text"] = ""
    if damage == "extra":
        row.update(ordinal=1)
    if damage == "non_eos":
        row["read"]["status"] = "truncated"
    if damage == "oversize":
        row["read"]["text"] = "ü" * 2500
    with pytest.raises(Invalid):
        p._check_inference("q17", run, pcm)


def test_backend_errors_are_not_scored_as_empty_or_retried():
    pcm, _ = p.matrix(_inventory(), False)
    calls = []

    def broken(x):
        calls.append(1)
        raise RuntimeError()

    with pytest.raises(RuntimeError):
        p._pass("q17", broken, pcm, pcm)
    assert calls == [1]
    with pytest.raises(Invalid):
        p._check("nano", dict(text="", status="empty", tokens=0))
    p._check("q17", dict(text="prueba", status="truncated", tokens=64))


def test_mutated_pcm_does_not_reach_following_slot():
    x = _pcm().copy()
    x.flags.writeable = False

    def mutate(x):
        x.flags.writeable = True
        x[1] += 0.01
        x.flags.writeable = False
        return _read(x)

    with pytest.raises(Invalid, match="vd54i_after"):
        p._pass("q17", mutate, {sha(x): x}, [sha(x)])


def test_backend_diagnostics():
    pcm, _ = p.matrix(_inventory(), False)
    r = _trial(pcm)
    for col in r["passes"]:
        for row in col:
            row["read"]["tokens"] = None
    for d in [
        None,
        dict(errors=1, non_eos_fallbacks=0),
        dict(errors=0, non_eos_fallbacks=-1),
    ]:
        with pytest.raises(Invalid):
            p._check_inference("nano", dict(r, diagnostics=d), pcm)
    _, summary = p._check_inference(
        "nano", dict(r, diagnostics=dict(errors=0, non_eos_fallbacks=1)), pcm
    )
    assert summary["diagnostics"]["non_eos_fallbacks"] == 1


def test_end_to_end_rebuild_no_rerun(monkeypatch, tmp_path):
    root = tmp_path.resolve()
    os.chmod(root, 0o700)
    out = root / "vd54i-dummy"
    inv = _inventory()
    pcm, views = p.matrix(inv, False)
    monkeypatch.setattr(p, "_inventory", lambda *args: (inv, pcm, views, {"count": 2}))
    monkeypatch.setattr(p, "_code", lambda: {"git": "0" * 40})
    monkeypatch.setattr(p, "_runtime", lambda *args: {"name": "q17"})
    calls = []

    def fake(root, name, pcm):
        calls.append(len(pcm))
        return _trial(pcm)

    monkeypatch.setattr(p, "_infer", fake)
    args = (root, ["a" * 64] * 5, [], "q17", False, out)
    pin = p.run(*args)
    assert p.run(*args, verify=pin) == pin and calls == [2]
    assert p.stage.locked(out / "index.json", pin)
    vs = p.stage.record(p.stage.locked(out / "a_whole.json"), "test")
    assert vs["overall"]["left"]["missing"] == 2
    assert vs["overall"]["failed"] == 1
    assert "ensayo" not in str(vs)
    with pytest.raises(Invalid):
        p.run(*args)
    with pytest.raises(Invalid):
        p.run(*args, verify="b" * 64)
    path = out / "a_whole.json"
    path.write_bytes(encode(dict(vs, wat=True)))
    with pytest.raises(Invalid):
        p.run(*args, verify=pin)
    assert calls == [2]
