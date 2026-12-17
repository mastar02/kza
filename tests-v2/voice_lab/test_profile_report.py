"""Match sealed input, simulator schedule, receipts, scores and both orders."""

from pathlib import Path

import pytest
import profile_execute as job
import profile_report as report
import profile_stage as stage
from experiment import Invalid
from hybrid_run import encode, sha
from phase_repeat_inputs import parse


@pytest.fixture()
def run(tmp_path, monkeypatch):
    root = tmp_path.resolve()
    root.chmod(0o700)
    original = stage.NAMES.copy()
    monkeypatch.setattr(stage, "NAMES", dict.fromkeys(original, 1))
    source = dict(git="a" * 40)
    monkeypatch.setattr(stage.tape, "source", lambda: source)
    data = {k: encode({"id": k, "schema": "nexa-synthetic-v1"}) for k in original}
    data["index.json"] = encode({"files": {k: sha(v) for k, v in data.items()}})
    pin = sha(data["index.json"])
    stage.store_new(root, root / "ac7-columns", data)
    monkeypatch.setattr(stage, "build", lambda r: data)
    monkeypatch.setattr(job, "brain_ok", lambda x: None)

    def trial(brain, src, out, i, m):
        row = {"input_sha256": sha(stage.locked(src)), "initial": i, "mode": m}
        stage.publish(out, encode(row))

    monkeypatch.setattr(job, "trial", trial)
    pins = {s: job.run(root, root, s, pin) for s in stage.SUITES}

    def history(r, s):
        return {}, {}, {a: data[f"{s}-neutral-{a}.jsonl"] for a in stage.ARMS}

    monkeypatch.setattr(stage.binding, "historical", history)
    order = []

    def score(s, cases, events, profiles, receipts):
        for p, items in receipts.items():
            assert set(items) == report.effects.FILES
            for k, v in items.items():
                i, a, m = Path(k).stem.split("-")
                assert parse(v) == dict(
                    initial=i, mode=m, input_sha256=sha(profiles[p][a])
                )
        order.append(s)
        return dict(suite=s, n=72)

    def repeat(a, b):
        assert order[-1] == order[-2] and a == b and a is not b
        return dict(suite=order[-1], conditions=72)

    monkeypatch.setattr(report.effects, "summarize", score)
    monkeypatch.setattr(report.repeat, "compare", repeat)
    return root, pin, pins, data, source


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
        ("unsealed", "ac7_seal"),
        ("time", "ac7_run"),
        ("revision", "ac7_dispatch"),
        ("threads", "ac7_dispatch"),
        ("consent", "ac7_dispatch"),
        ("hash", "ac7_run"),
        ("suite", "ac7_dispatch"),
    ],
)
def test_resealed_schedule_rejected(run, fault, reason):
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
    if fault == "hash":
        rows[1]["output_sha256"] = None
    if fault == "suite":
        index["suite"] = "ma1"
    path.write_bytes(encode(index))
    with pytest.raises(Invalid, match=reason):
        report.load(root, "ks2", data, source, sha(encode(index)))
    assert not (root / report.REPORT).exists()


def test_no_second_best_branch_when_score_moves(run, monkeypatch):
    root, pin, pins, *_ = run
    answers = iter([{"n": 1}, {"n": True}])
    monkeypatch.setattr(report.effects, "summarize", lambda *args: next(answers))
    with pytest.raises(Invalid, match="ac7_disagreement"):
        report.report(root, pin, pins)
    assert not (root / report.REPORT).exists()
