"""KS826. Invented BA1 manifests and sealed miniature captures only."""

from copy import deepcopy
from dataclasses import FrozenInstanceError
import math
from types import SimpleNamespace

import pytest

import experiment as exp
from experiment import Invalid
import function_journey as fj
import guard_pressure as gp
from hybrid_run import encode, sha
import ssl_guard as study
import test_guard_takeover as capture
import test_ssl_panel as panel

F = panel.F
OFF, CONTROL = panel.OFF, panel.UNNAMED
OTHER = "holdout-0-001-0"
NAMED = "guard-0-000-0"


def _seal(root, monkeypatch, data):
    (root / "rc789gp1.done").write_bytes(data)
    monkeypatch.setattr(study, "_DONE", sha(data))


def _files(root, monkeypatch, sources):
    lines = []
    for split, files in sources.items():
        for arm, count in gp.ARMS.items():
            name = root / (
                "rc32base1/" + split + ".jsonl"
                if arm == "original"
                else f"rc789gp1/{split}-g{count}.jsonl"
            )
            name.parent.mkdir(exist_ok=True)
            for path in (name, gp.sidecar(name)):
                path.write_bytes(files[arm, path != name])
                if arm != "original":
                    lines.append(f"{exp.digest(path)}  {path}\n")
    _seal(root, monkeypatch, "".join(lines).encode())


def _row(pcm, *, score=1.0, f=27):
    return dict(
        pcm=sha(pcm), p12=12, vad=f, tick=f + 13, features="c" * 64, score=score
    )


def test_small_ba14_uses_real_loader_proof_and_original_pins(tmp_path, monkeypatch):
    root, split, paths, _, _ = capture._inputs(tmp_path, monkeypatch)
    monkeypatch.setattr(gp, "ORIGINAL", {split: gp.ORIGINAL[split]})
    data = {
        (arm, side): (gp.sidecar(p) if side else p).read_bytes()
        for arm, p in paths.items()
        for side in (True, False)
    }
    _files(root, monkeypatch, {split: data})
    case = exp.read_json(root / split / "manifest.jsonl")
    pcm = (root / split / (OFF + ".wav")).read_bytes()[44:]
    monkeypatch.setattr(
        study.banks,
        "_waves",
        lambda *_: ({OFF: case | fj._annotation(case)}, {OFF: pcm}),
    )
    prepared = study.prepare(root)
    result = study.report(prepared, {OFF: _row(pcm)}, 0.0)
    assert result["by_split"] == {split: result["total"]}
    assert result["total"]["normal"]["f02"]["published"]["n"] == 1
    assert result["total"]["strict"]["f02"]["published"]["n"] == 1
    assert result["total"]["cooldown"]["f02"]["absent"]["n"] == 1
    assert result["veto"] == ["normal_no_timely_request", "strict_no_timely_request"]
    gp.sidecar(root / "rc32base1/tune.jsonl").write_bytes(b"{}")
    with pytest.raises(Invalid, match="^unregistered_original$"):
        study.prepare(root)


@pytest.fixture
def lab(tmp_path, monkeypatch):
    root = tmp_path.resolve()
    bank, waves, batches, trace, files = {}, {}, {}, {}, {}
    for split, pairs in (
        ("tune", [(OFF, OFF), (CONTROL, CONTROL)]),
        ("holdout", [(OTHER, OFF)]),
        ("guard", [(NAMED, panel.NAMED)]),
    ):
        cases, run = {}, {arm: {} for arm in gp.ARMS}
        for key, source in pairs:
            rows, streams, _ = panel._batch(source)
            c = cases[key] = rows[source] | dict(split=split, id=key)
            bank[key] = c | fj._annotation(c)
            waves[key] = bytes([len(bank)]) * (2 * c["samples"])
            trace[key] = _row(
                waves[key],
                score=0.5 if key == CONTROL else 1.0,
                f=26 if key == OTHER else 27,
            )
            for arm in gp.ARMS:
                run[arm][key] = streams[arm][source] | dict(id=key)
        batches[split] = (cases, run)
        files[split] = {
            (a, s): encode([split, a, s]) for a in gp.ARMS for s in (True, False)
        }
    _files(root, monkeypatch, files)
    parity = {k: object() for k in batches}

    def load(folder, split, captures, pins, proof):
        assert folder == root and proof is parity[split]
        assert list(captures) == list(gp.ARMS)
        assert pins == {
            q: exp.digest(q) for p in captures.values() for q in (p, gp.sidecar(p))
        }
        return batches[split]

    def inputs(folder, name, reverse):
        assert folder == root and name == "ba1" and reverse is False
        return bank, waves

    monkeypatch.setattr(study.live, "basis", lambda _: (None, parity))
    monkeypatch.setattr(study.gt, "load", load)
    monkeypatch.setattr(study.banks, "_waves", inputs)
    return SimpleNamespace(
        root=root, bank=bank, waves=waves, batches=batches, trace=trace
    )


def test_all_splits_pool_maximum_and_sums_without_doubling_or_leaking(lab):
    prepared = study.prepare(lab.root)
    saved = deepcopy(lab.trace)
    result = study.report(prepared, lab.trace, 0.5)
    assert lab.trace == saved and not result["veto"]
    assert tuple(result["by_split"]) == tuple(gp.ORIGINAL)
    for arm, groups in result["total"].items():
        assert groups["all"]["n"] == 4
        assert groups["controls"]["absent"]["any"] == 1
        assert groups["unnamed"]["absent"]["complete_no_alert"] == 1
        assert groups["f02"]["absent"]["timely"] == 2
        assert (
            groups["requests"]["absent"]["timely_window"]["missing_end_samples"]
            == 25 * F
        )
        assert (
            groups["requests"]["absent"]["timely_window"]["max_missing_end_samples"]
            == 13 * F
        )
        for split, sub in result["by_split"].items():
            assert sub[arm]["all"]["n"] == len(lab.batches[split][0])
    assert not any(
        k.encode() in encode(result) or r["pcm"].encode() in encode(result)
        for k, r in lab.trace.items()
    )
    lab.batches["tune"][1]["strict"].clear()
    lab.waves.clear()
    with pytest.raises(FrozenInstanceError):
        prepared.splits = ()
    reverse = dict(reversed(saved.items()))
    assert encode(study.report(prepared, reverse, 0.5)) == encode(result)
    loose = study.report(prepared, reverse, math.nextafter(0.5, 0.0))
    assert loose["veto"] == ["normal_unnamed_alert", "strict_unnamed_alert"]


@pytest.mark.parametrize("arm", ["normal", "strict", "cooldown"])
def test_absent_means_per_arm_and_new_unnamed_even_if_late(lab, arm):
    for key, split in ((OFF, "tune"), (OTHER, "holdout")):
        panel._publish(lab.batches[split][1][arm][key], 56 * F)
        if arm == "normal":
            panel._publish(lab.batches[split][1]["original"][key], 56 * F)
    control = lab.batches["tune"][1]
    for a in ("normal", "strict", "cooldown"):
        if a != arm:
            panel._publish(control[a][CONTROL], 56 * F)
            if a == "normal":
                panel._publish(control["original"][CONTROL], 56 * F)
    lab.trace[CONTROL] = _row(lab.waves[CONTROL], f=70, score=math.nextafter(0.5, 1.0))
    result = study.report(study.prepare(lab.root), lab.trace, 0.5)
    assert result["total"][arm]["unnamed"]["absent"]["late"] == 1
    assert result["total"][arm]["requests"]["published"]["timely"] == 2
    assert result["veto"] == (
        []
        if arm == "cooldown"
        else [f"{arm}_no_timely_request", f"{arm}_unnamed_alert"]
    )


def test_no_start_and_short_preserve_denominators(lab):
    for key, f in [(OFF, None), (OTHER, panel.N - 12)]:
        lab.trace[key].update(vad=f, tick=None, features=None, score=None)
    result = study.report(study.prepare(lab.root), lab.trace, 0.5)
    group = result["total"]["strict"]["f02"]["absent"]
    assert group["n"] == group["no_alert"] == 2
    assert group["no_vad"] == group["short"] == 1
    assert result["veto"] == ["normal_no_timely_request", "strict_no_timely_request"]


@pytest.mark.parametrize(
    "fault", ["done", "file", "sidecar", "missing", "prefix", "duplicate", "link"]
)
def test_each_capture_and_sidecar_requires_its_exact_line(lab, monkeypatch, fault):
    done = lab.root / "rc789gp1.done"
    path = lab.root / "rc789gp1/holdout-g9.jsonl"
    side = gp.sidecar(path)
    code = "ks826_receipt"
    if fault == "done":
        done.write_bytes(done.read_bytes() + b"\n")
        code = "ks826_done"
    elif fault == "file":
        path.write_bytes(b"mutated")
    elif fault == "sidecar":
        side.write_bytes(b"mutated")
    elif fault == "link":
        moved = side.rename(lab.root / "copy")
        side.symlink_to(moved)
        code = "ks826_file"
    else:
        raw = done.read_bytes()
        line = f"{exp.digest(side)}  {side}\n".encode()
        assert raw.count(line) == 1
        new = {"missing": b"", "prefix": line[:-1] + b".old\n", "duplicate": line * 2}
        _seal(lab.root, monkeypatch, raw.replace(line, new[fault]))
    with pytest.raises(Invalid, match=f"^{code}$"):
        study.prepare(lab.root)


def test_verify_first_split_again_after_loading_the_last(lab, monkeypatch):
    load = study.gt.load

    def change(*args):
        result = load(*args)
        if args[1] == "holdout":
            (lab.root / "rc789gp1/tune-g0.jsonl").write_bytes(b"changed")
        return result

    monkeypatch.setattr(study.gt, "load", change)
    with pytest.raises(Invalid, match="^invalid_pin$"):
        study.prepare(lab.root)


@pytest.mark.parametrize(
    "fault,reason",
    [
        ("drift", "history"),
        ("veto", "history"),
        ("order", "order"),
        ("mark", "case"),
        ("alias", "case"),
        ("duplicate", "population"),
        ("size", "case"),
    ],
)
def test_reject_unpaired_or_incompatible_inputs(lab, monkeypatch, fault, reason):
    if fault == "drift":
        lab.batches["tune"][1]["normal"][CONTROL]["detected"] += 1
    elif fault == "veto":
        original = study.gt.report
        monkeypatch.setattr(
            study.gt, "report", lambda *a: original(*a) | dict(veto=dict(debit=1))
        )
    elif fault == "order":
        for rows in (lab.bank, lab.waves):
            rows[OFF] = rows.pop(OFF)
    elif fault == "mark":
        lab.bank[OTHER]["end"] -= 1
    elif fault == "alias":
        lab.bank[OFF]["named"] = 1
    elif fault == "duplicate":
        lab.waves[OTHER] = lab.waves[OFF]
    else:
        lab.waves[OTHER] += bytes(2)
    with pytest.raises(Invalid, match=f"^ks826_{reason}$"):
        study.prepare(lab.root)


@pytest.mark.parametrize(
    "change,reason",
    [
        (dict(extra=True), "identity"),
        (dict(pcm="0" * 64), "identity"),
        (dict(p12=True), "clock"),
        (dict(vad=False), "clock"),
        (dict(vad=panel.N), "clock"),
        (dict(vad=panel.N - 12), "short"),
        (dict(vad=None), "short"),
        (dict(tick=41), "window"),
        (dict(tick=40.0), "window"),
        (dict(tick=None, score=None, features=None), "window"),
        (dict(score=True), "window"),
        (dict(score=math.nan), "window"),
        (dict(features=None), "window"),
    ],
)
def test_reject_bad_receipt_even_when_below_cut(lab, change, reason):
    lab.trace[NAMED].update(change)
    with pytest.raises(Invalid, match=f"^ks826_{reason}$"):
        study.report(study.prepare(lab.root), lab.trace, 10.0)


def test_threshold_and_complete_keyed_coverage(lab):
    prepared = study.prepare(lab.root)
    for cut in (0, False, -0.1, math.inf, math.nan):
        with pytest.raises(Invalid, match="^ks826_cut$"):
            study.report(prepared, lab.trace, cut)
    for bad in (
        lab.trace | dict(extra=lab.trace[NAMED]),
        {k: v for k, v in lab.trace.items() if k != NAMED},
    ):
        with pytest.raises(Invalid, match="^ks826_trace$"):
            study.report(prepared, bad, 0.0)
    lab.trace[OFF], lab.trace[OTHER] = lab.trace[OTHER], lab.trace[OFF]
    with pytest.raises(Invalid, match="^ks826_identity$"):
        study.report(prepared, lab.trace, 0.0)
