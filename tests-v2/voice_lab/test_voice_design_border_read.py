"""Numeric schedules and sealed fixtures only. No access to the actual backends."""

import json
from types import SimpleNamespace

import numpy as np
import pytest

import experiment as exp
from hybrid_run import sha, encode
import test_voice_design_borders as sample
import test_voice_design_cross as earlier
import voice_design_border_read as run
import voice_design_intervals as intervals
import voice_design_pass as reader


@pytest.fixture
def lab(tmp_path, monkeypatch):
    root = tmp_path.resolve()
    root.chmod(0o700)
    inv = sample._inventory()
    inv.proof.update(variants_match=True, repeats_match=True)
    pcm, columns = reader.matrix(inv, True)
    baseline = SimpleNamespace(
        views=columns,
        meta=dict(name="rnnte", pin="a" * 64, inputs=dict(extended=True)),
        forward={k: dict(text="one", tokens=None, status="ok") for k in pcm},
        reverse={k: dict(text="two", tokens=None, status="ok") for k in pcm},
    )
    paths = tuple(root / p for p in run.capture.RUNS)
    old = root / "vd54i-lab"
    old.mkdir(mode=0o700)
    out = root / "vd54z-out"
    args = root, paths, old, "a" * 64, out

    def load(folder, *rest):
        assert folder == root and rest == (*run.PINS[:4], paths, run.PINS[-1])
        return inv

    def history(folder, pin, _, active, matrices):
        assert active is inv and folder == old and pin == baseline.meta["pin"]
        assert matrices.keys() == {False}
        return baseline

    def runtime(folder, name):
        assert folder == root and name == "rnnte"
        return earlier._context("rnnte")

    def infer(folder, name, bank):
        assert folder == root and name == "rnnte"

        def item(k, text):
            return dict(
                key=k,
                samples=bank[k].size,
                wall_ns=12,
                cpu_ns=11,
                read=dict(text=text, tokens=None, status="ok"),
            )

        return dict(
            passes=[
                [item(k, "one") for k in bank],
                [item(k, "two") for k in reversed(bank)],
            ],
            load_ns=1,
            rss_kib=1,
            diagnostics=dict(errors=0, non_eos_fallbacks=0),
        )

    def report(actual, views, first):
        assert actual is inv and tuple(views) == run.borders.VIEWS
        assert set(first) == {c[0] for c in views.values()}
        assert all(r["text"] == "one" for r in first.values())
        return dict(exact=0, unique=len(first))

    monkeypatch.setattr(exp, "source", lambda: dict(git="b" * 40))
    monkeypatch.setattr(run.capture, "_snapshot", lambda *args: ())
    monkeypatch.setattr(intervals, "inventory", load)
    monkeypatch.setattr(run.cross, "_read", history)
    monkeypatch.setattr(reader, "_infer", infer)
    monkeypatch.setattr(reader, "_runtime", runtime)
    monkeypatch.setattr(run.score, "report", report)
    return SimpleNamespace(args=args, old=old, out=out, inv=inv, baseline=baseline)


def test_recompute_from_bytes_and_compare_like_passes_only(lab, monkeypatch):
    pin = run.run(*lab.args)
    meta = json.loads(run.stage.locked(lab.out / "index.json", pin))
    assert meta["summary"]["divergent"] == meta["inputs"]["count"]
    assert meta["summary"]["divergent"] >= 6
    assert meta["inputs"]["historical"] == "a" * 64
    assert meta["inputs"]["eligible_slots"] == 1
    assert not meta["physical_actions_measured"] and not meta["independent_validation"]
    for direction in ("forward", "reverse"):
        cell = meta["historical"][direction]["shared"]
        assert cell["changed"] == 0 and cell["unique"] == 3
    monkeypatch.setattr(reader, "_infer", None)
    assert run.run(*lab.args, pin) == pin
    with pytest.raises(exp.Invalid):
        run.run(*lab.args)


@pytest.mark.parametrize(
    "bad",
    [
        "short",
        "different",
        "no_repeats",
        "missing",
        "wrong_order",
        "carry",
        "nonfinite",
        "diagnostics",
        "backend",
        "drift",
        "oversize",
        "direction",
    ],
)
def test_refuse_damaged_measurement_before_publication(lab, bad, monkeypatch):
    if bad == "short":
        lab.baseline.meta["inputs"]["extended"] = False
    if bad == "different":
        lab.inv.proof["variants_match"] = False
    if bad == "no_repeats":
        lab.inv.proof["repeats_match"] = 1
    if bad == "missing":
        lab.baseline.views["pre"][0] = None
    if bad == "backend":
        monkeypatch.setattr(reader, "_runtime", lambda *a: earlier._context("ctces"))
    if bad == "oversize":
        monkeypatch.setattr(run.stage, "LIMIT", 20)
    old = reader._infer

    def mutate(*args):
        result = old(*args)
        row = result["passes"][1][0]
        if bad == "wrong_order":
            result["passes"][0].reverse()
        if bad == "carry":
            row["read"]["tokens"] = 0
        if bad == "nonfinite":
            row["wall_ns"] = np.nan
        if bad == "direction":
            result["passes"][1] = result["passes"][0]
        if bad == "diagnostics":
            result["diagnostics"]["errors"] = 1
        if bad == "drift":
            monkeypatch.setattr(
                reader, "_runtime", lambda *a: earlier._context("ctces")
            )
        return result

    monkeypatch.setattr(reader, "_infer", mutate)
    with pytest.raises(exp.Invalid):
        run.run(*lab.args)
    assert not lab.out.exists()


@pytest.mark.parametrize(
    "bad",
    [
        "relabel",
        "rehash",
        "tamper",
        "oldpin",
        "link",
        "extra",
        "repeat",
        "scope",
        "unknown",
    ],
)
def test_do_not_trust_a_recomputed_index(lab, bad):
    pin = run.run(*lab.args)
    args = list(lab.args)
    index = lab.out / "index.json"
    meta = json.loads(index.read_bytes())
    if bad == "relabel":
        meta["historical"]["reverse"]["shared"]["changed"] = 12
    if bad in ("rehash", "tamper"):
        row = lab.out / "passes.json"
        data = json.loads(row.read_bytes())
        data["passes"][1][1]["samples"] += 17
        row.write_bytes(encode(data))
        if bad == "rehash":
            meta["files"]["passes.json"] = sha(row.read_bytes())
    if bad == "oldpin":
        args[3] = False
    if bad == "link":
        row = lab.out / "score.json"
        f = lab.old.parent / "same"
        row.rename(f)
        row.symlink_to(f)
    if bad == "extra":
        (lab.out / "odd").touch(mode=0o600)
    if bad == "repeat":
        meta["summary"]["divergent"] = 0
    if bad == "scope":
        meta["physical_actions_measured"] = 1
    if bad == "unknown":
        meta["unknown"] = True
    index.write_bytes(encode(meta))
    pin = sha(index.read_bytes())
    with pytest.raises((exp.Invalid, OSError)):
        run.run(*args, pin)


def test_main_outputs_digest_only_and_no_untrusted_paths(lab, capsys):
    root, paths, old, pin, out = lab.args
    cmd = [str(root), str(old), pin, str(out), "--paths", *map(str, paths)]
    assert run.main(cmd) == 0
    value = capsys.readouterr()
    assert value.out.strip() == sha((out / "index.json").read_bytes())
    assert not value.err
    extra = ["--verify", value.out.strip()]
    assert run.main(cmd + extra) == 0
    assert capsys.readouterr() == value
    assert run.main(cmd + extra + extra) == 2
    assert capsys.readouterr() == ("", "VD54-ZR invalid\n")
    cmd[3] = "/bad/sensitive"
    assert run.main(cmd) == 2
    assert capsys.readouterr() == ("", "VD54-ZR invalid\n")
