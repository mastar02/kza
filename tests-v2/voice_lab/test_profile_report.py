"""Synthetic AC7 report contracts. Mock the runner, never the receipt validator."""

from pathlib import Path
import shutil

import pytest
import profile_execute as job
import profile_report as report
import profile_stage as stage
from experiment import Invalid
from hybrid_run import encode, sha
from phase_repeat_inputs import parse
from test_profile_stage import column, receipts as outcomes


def _staging(monkeypatch, data, source):
    monkeypatch.setattr(stage, "NAMES", dict.fromkeys(stage.NAMES, 1))
    monkeypatch.setattr(stage.tape, "source", lambda: source)
    monkeypatch.setattr(stage, "build", lambda r: data)


@pytest.fixture(scope="module")
def baseline(tmp_path_factory):
    # Exercise the real dispatch, installer and receipt checks once, then
    # give every adversarial case its own fresh copy (never hard links).
    root = tmp_path_factory.mktemp("ac7").resolve()
    root.chmod(0o700)
    source = dict(git="a" * 40)
    data = {k: column(k) for k in stage.NAMES}
    data["index.json"] = encode({"files": {k: sha(v) for k, v in data.items()}})
    pin = sha(data["index.json"])
    stage.store_new(root, root / "ac7-columns", data)

    def trial(brain, src, out, i, m):
        raw = outcomes(stage.locked(src), i, m, reverse=out.name.startswith("reverse-"))
        stage.publish(out, raw)

    with pytest.MonkeyPatch.context() as patch:
        _staging(patch, data, source)
        patch.setattr(job, "brain_ok", lambda x: None)
        patch.setattr(job, "trial", trial)
        pins = {s: job.run(root, root, s, pin) for s in stage.SUITES}
    return root, pin, pins, data, source


@pytest.fixture()
def run(tmp_path, monkeypatch, baseline):
    base, pin, pins, data, source = baseline
    root = shutil.copytree(base, tmp_path.resolve() / "house")
    _staging(monkeypatch, data, source)

    def history(r, s):
        return {}, {}, {a: data[f"{s}-neutral-{a}.jsonl"] for a in stage.ARMS}

    monkeypatch.setattr(stage.binding, "historical", history)
    order = []

    def score(s, cases, events, profiles, receipts):
        for p, items in receipts.items():
            assert set(items) == report.effects.FILES
            for k, v in items.items():
                i, a, m = Path(k).stem.split("-")
                assert v == outcomes(profiles[p][a], i, m, reverse=bool(len(order) % 2))
        order.append(s)
        return dict(suite=s, n=72)

    def repeat(a, b):
        assert order[-1] == order[-2] and a is not b
        assert all(
            parse(v)["observation_ms"] == 3 for col in a.values() for v in col.values()
        )
        assert all(
            parse(v)["observation_ms"] == 5 for col in b.values() for v in col.values()
        )
        return dict(suite=order[-1], conditions=72)

    monkeypatch.setattr(report.effects, "summarize", score)
    monkeypatch.setattr(report.repeat, "compare", repeat)
    return root, pin, pins.copy(), data, source


def test_complete_report_second_pass_is_verified(run):
    root, pin, pins, *_ = run
    seal = report.report(root, pin, pins)
    report_path = root / report.REPORT
    raw = stage.locked(report_path, seal)
    d = parse(raw)
    assert d["receipts_sha256"] == pins and set(d["banks"]) == set(stage.SUITES)
    for s in stage.SUITES:
        assert d["banks"][s]["effects"] == dict(n=72, suite=s)
        assert all(t > 0 for t in d["banks"][s]["duration_ns"].values())
    assert d["synthetic_only"] is True and d["production_authorized_by_report"] is False
    assert d["independent_validation"] is False
    assert report.report(root, pin, pins, seal) == seal
    with pytest.raises(Invalid, match="ac7_existing"):
        report.report(root, pin, pins)
    d["production_authorized_by_report"] = True
    report_path.write_bytes(encode(d))
    with pytest.raises(Invalid, match="ac7_recompute"):
        report.report(root, pin, pins, sha(encode(d)))


@pytest.mark.parametrize(
    "fault,reason",
    [
        ("order", "ac7_run"),
        ("same_pass", "ac7_run"),
        ("extra", "ac7_schedule_files"),
        ("short", "ac7_dispatch"),
        ("input", "ac7_run"),
        ("size", "ac7_publications"),
        ("long", "ac7_publications"),
        ("blank", "ac7_receipt"),
        ("copied", "ac7_receipt"),
        ("columns", "ac7_dispatch"),
        ("source", "ac7_dispatch"),
        ("not_synthetic", "ac7_dispatch"),
        ("independent", "ac7_dispatch"),
        ("zero", "ac7_run"),
        ("timeout", "ac7_run"),
        ("object", "ac7_dispatch"),
        ("list", "ac7_dispatch"),
        ("missing", "ac7_dispatch"),
        ("mode", "ac7_receipt"),
        ("private", "ac7_private"),
        ("link", "ac7_outside"),
        ("unsealed", "ac7_seal"),
        ("time", "ac7_run"),
        ("revision", "ac7_dispatch"),
        ("threads", "ac7_dispatch"),
        ("consent", "ac7_dispatch"),
        ("synthetic_only", "ac7_dispatch"),
        ("production_authorized_by_report", "ac7_dispatch"),
        ("independent_validation", "ac7_dispatch"),
        ("index", "ac7_index"),
        ("hash", "ac7_run"),
        ("suite", "ac7_dispatch"),
    ],
)
def test_resealed_schedule_rejected(run, fault, reason, capsys):
    root, pin, pins, data, source = run
    folder = root / "ac7-house-ks2"
    path = folder / "index.json"
    index = parse(stage.locked(path, pins["ks2"]))
    rows = index["schedule"]
    if fault == "order":
        rows[-2], rows[-1] = rows[-1], rows[-2]
    if fault == "same_pass":
        rows[72:] = rows[:72]
    if fault == "extra":
        (folder / "extra").touch()
    if fault == "short":
        rows.pop()
    if fault == "input":
        rows[66]["input_sha256"] = rows[67]["input_sha256"]
    if fault == "size":
        body = b"bad"
        (folder / rows[1]["output"]).write_bytes(body)
        rows[1]["output_sha256"] = sha(body)
    if fault in ("long", "blank", "copied", "mode"):
        r = rows[0]
        target = folder / r["output"]
        prev = parse(stage.locked(target))
        body = {
            "long": encode(prev) * 2,
            "blank": b"\n",
            "copied": data["ks2-neutral-cur.jsonl"],
            "mode": encode(dict(prev, suggestion="turn_off")),
        }[fault]
        target.write_bytes(body)
        r["output_sha256"] = sha(body)
    if fault == "columns":
        index["columns_sha256"] = "0" * 64
    if fault == "source":
        index["source"]["git"] = "0" * 40
    if fault == "not_synthetic":
        index["synthetic_only"] = False
    if fault == "independent":
        index["independent_validation"] = True
    if fault in ("zero", "timeout"):
        rows[0]["elapsed_ns"] = 0 if fault == "zero" else job.TIMEOUT * 10**9 + 1
    if fault == "object":
        index = {}
    if fault == "list":
        index = []
    if fault == "missing":
        del index["schedule"]
    if fault in ("private", "link"):
        target = folder / rows[3]["output"]
        if fault == "private":
            target.chmod(0o644)
        else:
            target.rename(root / "alias")
            target.symlink_to(root / "alias")
    if fault == "unsealed":
        (folder / rows[-1]["output"]).write_bytes(b"bad\n")
    if fault == "time":
        rows[22]["elapsed_ns"] = True
    if fault == "revision":
        index["brain"] = "b" * 40
    if fault == "threads":
        index["concurrency"] = 4.0
    if fault == "consent":
        index["production_authorized_by_report"] = True
    if fault in (
        "synthetic_only",
        "production_authorized_by_report",
        "independent_validation",
    ):
        index[fault] = int(index[fault])
    if fault == "index":
        (root / "ac7-columns" / "extra").touch()
    if fault == "hash":
        rows[1]["output_sha256"] = None
    if fault == "suite":
        index["suite"] = "ma1"
    path.write_bytes(encode(index))
    pins["ks2"] = sha(encode(index))
    with pytest.raises(Invalid, match=f"^{reason}$"):
        report.report(root, pin, pins)
    if fault in ("mode", "private", "link", "index"):
        args = [str(root), pin, *[pins[s] for s in stage.SUITES]]
        assert report.main(args) == 2
        assert capsys.readouterr() == ("", reason + "\n")
    assert not (root / report.REPORT).exists()


def test_no_second_best_branch_when_score_moves(run, monkeypatch):
    root, pin, pins, *_ = run
    answers = iter([{"n": 1}, {"n": True}])
    monkeypatch.setattr(report.effects, "summarize", lambda *args: next(answers))
    with pytest.raises(Invalid, match="ac7_disagreement"):
        report.report(root, pin, pins)
    assert not (root / report.REPORT).exists()


def test_real_effects_and_timing_on_ordered_synthetic_receipts(tmp_path, monkeypatch):
    from test_profile_effects import _matrix
    from test_profile_repeat import _reverse

    # The TR1 fixture has paired deliveries, missing clips, controls, and
    # posts. Preserve its original bytes, including a different reverse clock.
    suite, cases, events, profiles, forward = _matrix("ks2", monkeypatch)
    reverse = _reverse(forward)
    source = {"git": "a" * 40}
    root = tmp_path.resolve()
    root.chmod(0o700)
    data = {
        f"{suite}-{p}-{a}.jsonl": raw
        for p, arms in profiles.items()
        for a, raw in arms.items()
    }
    monkeypatch.setattr(stage, "NAMES", {k: v.count(b"\n") for k, v in data.items()})
    data["index.json"] = encode({"files": {k: sha(v) for k, v in data.items()}})
    stage.store_new(root, root / "ac7-columns", data)
    monkeypatch.setattr(stage.tape, "source", lambda: source)
    monkeypatch.setattr(stage, "build", lambda _: data)
    monkeypatch.setattr(
        stage.binding, "historical", lambda *_: (cases, events, profiles["neutral"])
    )
    monkeypatch.setattr(job, "brain_ok", lambda _: None)

    def trial(_, src, out, initial, mode):
        _, p, a = src.stem.split("-")
        flights = forward if out.name.startswith("forward-") else reverse
        stage.publish(out, flights[p][f"{initial}-{a}-{mode}.jsonl"])

    monkeypatch.setattr(job, "trial", trial)
    pin = job.run(root, root, suite, sha(data["index.json"]))
    result = report.compare(root, suite, data, source, pin)
    assert result["effects"] == report.effects.summarize(
        suite, cases, events, profiles, forward
    )
    assert result["performance"] == report.repeat.compare(forward, reverse)
    assert result["performance"]["conditions"] == 72


@pytest.mark.parametrize(
    "timing",
    [
        None,
        {},
        {"suite": "ks2", "conditions": 72.0},
        {"suite": "ma1", "conditions": 72},
    ],
)
def test_wrong_timing_contract(run, monkeypatch, timing):
    root, pin, pins, *_ = run
    monkeypatch.setattr(report.repeat, "compare", lambda *_: timing)
    with pytest.raises(Invalid, match="^ac7_repeat_suite$"):
        report.report(root, pin, pins)
    assert not (root / report.REPORT).exists()


@pytest.mark.parametrize(
    "fault, reason",
    [
        ("drift", "ac7_changed"),
        ("different_cost", "ac7_result_changed"),
        ("other_history", "ac7_neutral"),
        ("size", "ac7_too_large"),
    ],
)
def test_no_publication_on_comparison_or_recheck_failure(
    run, monkeypatch, fault, reason
):
    root, pin, pins, data, source = run
    if fault == "drift":
        count = iter([data, dict(data, extra=b"x")])
        monkeypatch.setattr(stage, "inspect", lambda *_: next(count))
    if fault == "different_cost":
        checked = report.load
        count = iter([0, 1])

        def shift(*args):
            trials, times = checked(*args)
            times["forward"] += next(count)
            return trials, times

        monkeypatch.setattr(report, "load", shift)
    if fault == "other_history":
        monkeypatch.setattr(stage.binding, "historical", lambda *_: ({}, {}, {}))
    if fault == "size":
        # All individual files still fit. Only the final comparison exceeds it.
        monkeypatch.setattr(stage, "LIMIT", 128 << 10)
        original = report.effects.summarize
        monkeypatch.setattr(
            report.effects,
            "summarize",
            lambda *args: dict(original(*args), extra="x" * stage.LIMIT),
        )
    with pytest.raises(Invalid, match=f"^{reason}$"):
        report.report(root, pin, pins)
    assert not (root / report.REPORT).exists()


def test_report_cli_creates_and_reopens_only_with_complete_seals(run, capsys):
    root, columns, pins, *_ = run
    args = [str(root), columns, *[pins[s] for s in stage.SUITES]]
    assert report.main(args) == 0
    pin = sha(stage.locked(root / report.REPORT))
    assert capsys.readouterr() == (pin + "\n", "")
    assert report.main([*args, "--verify", pin]) == 0
    assert capsys.readouterr() == (pin + "\n", "")
    assert report.main([*args, "--verify", "invalid"]) == 2
    assert capsys.readouterr() == ("", "ac7_output_pin\n")
    with pytest.raises(Invalid, match="^ac7_banks$"):
        report.report(root, columns, {})
    with pytest.raises(SystemExit):
        report.main([*args, "--ver", pin])


@pytest.mark.parametrize(
    "error,reason",
    [
        (Invalid("ac7_effects"), "ac7_effects"),
        (Invalid("ac7_repeat"), "ac7_repeat"),
        (Invalid("unexpected body"), "ac7_invalid"),
        (TypeError("unexpected body"), "ac7_invalid"),
    ],
)
def test_report_cli_rejects_untrusted_detail(run, monkeypatch, capsys, error, reason):
    root, columns, pins, *_ = run
    args = [str(root), columns, *[pins[s] for s in stage.SUITES]]
    assert report.main([*args[:-1], "invalid"]) == 2
    assert capsys.readouterr() == ("", "ac7_schedule_pin\n")

    def fail(*_):
        raise error

    monkeypatch.setattr(report.effects, "summarize", fail)
    assert report.main(args) == 2
    assert capsys.readouterr() == ("", reason + "\n")
    assert not (root / report.REPORT).exists()
