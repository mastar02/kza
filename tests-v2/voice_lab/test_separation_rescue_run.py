"""SS132-U. Exercise acquisition through the FT63 wire and sealed replay."""

import logging
from pathlib import Path

import pytest

from experiment import Invalid
from hybrid_run import encode, sha
import separation_rescue_run as runner
import test_separation_rescue_echo as outgoing
import test_separation_rescue_words as entry

matrix = outgoing.matrix
fixture, cases, book = entry.fixture, entry.cases, entry.book
setup, harness, lab = entry.setup, entry.harness, entry.lab


@pytest.fixture
def session(fixture, matrix, monkeypatch):
    h = fixture
    initial, _ = entry.run(h)
    pin, grid = entry.run(h, acquire=initial)
    h.pin, h.grid, h.calls = pin, grid, []
    h.wt = h.root / "double"
    monkeypatch.setattr(
        runner.prior,
        "_target",
        lambda wt: (wt / "binary", 1) if wt == h.wt else pytest.fail(),
    )
    double, _ = outgoing._double(*grid[:3], matrix, h.calls)

    def execute(root, binary, stamp, body):
        assert (root, binary, stamp) == (h.root, h.wt / "binary", 1)
        return double(body)

    monkeypatch.setattr(runner.echo, "execute", execute)
    h.args_cli = [str(h.root), *h.args[1:]]
    return h


def test_manifest_bindings_and_recheck_no_audio_no_binary(session, monkeypatch, capfd):
    h = session
    assert runner.main(h.args_cli + ["--verify-asr", h.pin]) == 0
    assert capfd.readouterr().out.strip() == h.pin
    assert runner.main(h.args_cli + ["--simulate", h.pin, "--wt", str(h.wt)]) == 0
    report = capfd.readouterr().out.strip()
    assert [c[0] for c in h.calls] == list(entry.words.ORDERS)
    for mod, func in (
        (runner.prior, "_target"),
        (runner.echo, "execute"),
        (runner.words.runs.probe, "_capture_jobs"),
    ):
        monkeypatch.setattr(mod, func, pytest.fail)
    assert runner.main(h.args_cli + ["--verify", h.pin, report]) == 0
    assert capfd.readouterr().out.strip() == report
    folder = h.root / "ss132-noisy-house"
    files = entry.words.runs._stored(
        folder, report, False, names=(*runner.RECEIPTS, runner.TABLE)
    )
    meta = entry.words.runs._load_pass(files["index.json"])
    assert meta["target"] == dict(runner.prior.TARGET)
    assert meta["initial_trial_eligible"] is False
    assert all(meta[k] is v for k, v in runner.prior._STATUS.items())
    slots = meta["slots"]
    assert meta["asr"] == h.pin and meta["reference"] == entry.ANCHOR
    assert meta["slot_order"] == list(runner.RECEIPTS)
    cases, clips, passes, _ = h.grid
    for (order, raw), name in zip(h.calls, runner.RECEIPTS, strict=True):
        keys = list(clips) if order == "forward" else list(clips)[::-1]
        positions = sha(
            encode([(k, cases[k], clips[k], passes[order][k]) for k in keys])
        )
        assert slots[name]["batch"] == sha(raw)
        assert slots[name]["count"] == 4 and slots[name]["positions"] == positions
        assert slots[name]["binding"] == sha(
            encode(
                [
                    entry.ARM,
                    entry.ANCHOR,
                    h.pin,
                    order,
                    positions,
                    sha(raw),
                    sha(files[name]),
                ]
            )
        )
    summary = entry.words.runs._load_pass(files[runner.TABLE])
    assert summary["groups"]["all"]["additional"] == 4
    assert summary["groups"]["all"]["conservative"]["n"] == 2
    assert runner.main(h.args_cli + ["--verify", h.pin, sha(b"bad")]) == 1
    assert capfd.readouterr().err == "ss132_failed\n"
    # Re-sign an edited tape. Files match the index yet not the actual plan.
    meta["slots"]["forward.jsonl"]["binding"] = slots["reverse.jsonl"]["binding"]
    swapped = encode(meta)
    (folder / "index.json").write_bytes(swapped)
    with pytest.raises(Invalid):
        runner.house(*h.args, h.pin, verify=sha(swapped))


@pytest.mark.parametrize(
    "fault", ["grid", "status", "flag", "counts", "double", "null", "calls", "snapshot"]
)
def test_drift_and_untrusted_report_stop_publication(session, fault, monkeypatch):
    h = session
    original = runner.score.report

    def score(*args):
        result = original(*args)
        group = result["groups"]["all"]
        if fault == "grid":
            args[0][next(iter(args[0]))]["slot"] = 4
        elif fault == "status":
            result["production_authorized_by_report"] = True
        elif fault == "flag":
            group["admit"] = False
        elif fault == "counts":
            group["conservative"]["n"] += 1
        elif fault == "null":
            group["data"] = None
        elif fault == "snapshot":
            (h.root / "ss132-noisy-asr" / "extra").touch()
        return result

    monkeypatch.setattr(runner.score, "report", score)
    if fault == "double":
        stamps = iter([1, 2])
        monkeypatch.setattr(
            runner.prior, "_target", lambda wt: (wt / "binary", next(stamps))
        )
    if fault == "calls":
        simulate = runner.simulate.evaluate

        def changed(*args):
            files, batches, scores = simulate(*args)
            return files, dict(reversed(list(batches.items()))), scores

        monkeypatch.setattr(runner.simulate, "evaluate", changed)
    with pytest.raises(Invalid):
        runner.house(*h.args, h.pin, wt=h.wt)
    assert len(h.calls) == 2 and not (h.root / "ss132-noisy-house").exists()


@pytest.mark.parametrize(
    "args",
    [
        [],
        ["--verify", "a"],
        ["--preflight", "--preflight"],
        ["--preflight", "--wt", "w"],
        ["--acquire", "p", "--acquire", "q"],
        ["--verify-asr", "q", "--preflight"],
        ["--simulate", "a"],
        ["--simulate", "a", "--wt", "w", "--wt", "w"],
        ["--verify", "a", "b", "--wt", "w"],
        ["--sim", "a", "--wt", "w"],
        ["--unknown", "private"],
    ],
)
def test_repeated_and_mixed_options_never_execute(args, capsys):
    with pytest.raises(SystemExit) as exc:
        runner.main(["private", "noisy", "bogus", *args])
    assert exc.value.code == 2 and "private" not in capsys.readouterr().err


def test_no_leaks_on_transport_exception(monkeypatch, capsys):
    def fail(*a, **kw):
        raise RuntimeError("private")

    monkeypatch.setattr(runner, "house", fail)
    old = logging.root.manager.disable
    assert runner.main([str(Path.cwd()), "clean", "bad", "--verify", "bad", "bad"]) == 1
    assert logging.root.manager.disable == old
    assert capsys.readouterr() == ("", "ss132_failed\n")


@pytest.mark.parametrize("which", ["checkout", "files"])
def test_dependency_conflicts_fail_before_opening_double(session, which, monkeypatch):
    h = session
    original = runner.words.source

    def changed(modules):
        code = original(modules)
        if runner.simulate in modules:
            code[which] = {}
        return code

    monkeypatch.setattr(runner.words, "source", changed)
    with pytest.raises(Invalid, match="ss132_dependencies"):
        runner.house(*h.args, h.pin, wt=h.wt)
    assert not h.calls
