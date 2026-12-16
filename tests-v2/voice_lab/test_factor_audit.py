"""Check FA1 comparisons on in-memory fakes. No models, audio, network or CUDA."""

import hashlib
import json
import os
import stat

import pytest

import factor_audit as audit
import test_factor_reads as reader
from experiment import Invalid
from test_sherpa_score import manifest

trial = reader.trial


def test_unchanged_decoder_matches_each_real_cut_not_best_text():
    values = ["Nexa, apagá la luz", "sólo un ejemplo", "dos"]
    rows = {("k", i): dict(reads=[dict(text=t)]) for i, t in enumerate(values)}
    grid = {
        "k": [
            {"000": {"text": s}}
            for s in ("Nexa apaga la luz", "dos", "sólo un ejemplo")
        ],
        "empty": [],
    }
    assert audit.parity(rows, grid) == dict(
        n=3, raw_different=3, normalized_different=2
    )
    grid["k"].pop()
    with pytest.raises(Invalid):
        audit.parity(rows, grid)


def test_costs_do_not_invent_memory_samples_or_sum_workers_across_banks():
    times = [
        {k: dict(wall_ms=t, worker_ms=t - 1, cpu_ms=t * 2) for k in audit.fr.CELLS}
        for t in (3, 9)
    ]
    c = dict(
        calls=16,
        elapsed_ms=400,
        cpu_ms=505,
        peak_rss_kib=20,
        gpu_samples=[[3349, 64, 80], [2010, 70, 40]],
        process_gpu_mib=[None, None],
    )
    result = audit.costs(dict(timings={"x": times, "y": []}, cost=c))
    assert result["cells"]["111"]["wall_ms"] == dict(n=2, p50=3, p95=9, p99=9)
    assert result["sampled_process_mib"] is None and result["memory_samples"] == 0
    assert result["min_free_mib"] == 2010 and result["max_temperature_c"] == 70
    c["process_gpu_mib"] = [None, 512]
    assert audit.costs(dict(timings={"x": times}, cost=c))["sampled_process_mib"] == 512


def test_audit_link_has_no_partial_read_or_overwrite(tmp_path, monkeypatch):
    tmp_path = tmp_path.resolve()
    target = tmp_path / "fa1-test.json"
    monkeypatch.setattr(audit, "_recheck", lambda *args: None)
    monkeypatch.setattr(audit, "evaluate", lambda *args: {"k": 2})
    args = tmp_path, None, None, None, target
    audit.run(*args, None)
    ref = target.read_bytes()
    assert json.loads(ref) == {"k": 2}
    pin = hashlib.sha256(ref).hexdigest()
    audit.run(*args, pin)
    with pytest.raises(Invalid):
        audit.run(*args, None)
    with pytest.raises(Invalid):
        audit.run(*args, "1" * 64)
    with pytest.raises(FileExistsError):
        audit.publish(target, b"bad")
    monkeypatch.setattr(audit, "evaluate", lambda *a: {"k": 3})
    with pytest.raises(Invalid):
        audit.run(*args, pin)
    assert list(tmp_path.iterdir()) == [target] and ref == target.read_bytes()


def test_cli_does_not_echo_input_failures(tmp_path, monkeypatch, capsys):
    def caught(*args):
        raise Invalid("sensitive value")

    monkeypatch.setattr(audit, "run", caught)
    original = os.umask(0o027)
    try:
        assert audit.main([str(tmp_path)] * 7) == 2
    finally:
        after = os.umask(original)
    assert after == 0o027
    assert capsys.readouterr() == ("invalid evidence\n", "")


@pytest.mark.parametrize(
    "bad,reason",
    [
        ("pin", "fa1_audit"),
        ("sources", "fa1_link"),
        ("split", "fa1_denominators"),
        ("counts", "fa1_denominators"),
        ("cases", "fa1_link"),
        ("interval", "fa1_link"),
        ("drift", "fa1_input_drift"),
        ("prelink", "fa1_input_drift"),
        ("evaluator", "fa1_evaluator_drift"),
    ],
)
def test_rejects_wrong_linkages_across_stages(tmp_path, monkeypatch, bad, reason):
    tmp_path = tmp_path.resolve()
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    folder = tmp_path / "fa1-synthetic"
    folder.mkdir()
    si = tmp_path / "si1-data"
    si.mkdir()
    prior = dict(groups={k: {"pins": {"segments.jsonl": k}} for k in audit.fr.SPLITS})
    monkeypatch.setattr(audit.si, "bound_report", lambda p: ({}, prior))
    monkeypatch.setattr(audit.si, "restore", lambda *args: ({"k": 1}, None, None, {}))

    def load(root, out, split, pin):
        if split == audit.fr.SPLITS[-1]:
            if bad == "drift":
                (folder / "tune.json").write_bytes(b"changed")
            if bad == "evaluator":
                monkeypatch.setattr(audit, "_evaluator", lambda: {})
        return (
            {"k": 2 if bad == "cases" else 1},
            {"k": []},
            dict(
                source={"git": "bad" if bad == "sources" else audit.ORIGIN},
                inputs={"segments_sha256": "no" if bad == "interval" else split},
            ),
        )

    monkeypatch.setattr(audit.fr, "load", load)
    monkeypatch.setattr(audit, "costs", lambda *a: {})
    monkeypatch.setattr(audit.fr, "COUNTS", dict.fromkeys(audit.fr.SPLITS, (1, 0)))
    sequence = iter(audit.fr.SPLITS)
    monkeypatch.setattr(
        audit.scorer,
        "summarize",
        lambda *args: dict(
            coverage={"all": {"cuts": int(bad == "counts")}},
            split="fake" if bad == "split" else next(sequence),
        ),
    )
    pins = []
    for s in audit.fr.SPLITS:
        (folder / (s + ".json")).write_bytes(s.encode())
        pins.append(hashlib.sha256(s.encode()).hexdigest())
    if bad == "pin":
        pins[-1] = pins[0]
    out = tmp_path / "fa1-audit.json"
    if bad == "prelink":
        fsync = os.fsync

        def drift(fd):
            fsync(fd)
            (folder / "tune.json").write_bytes(b"changed")

        monkeypatch.setattr(os, "fsync", drift)
        monkeypatch.setattr(os, "link", lambda *a: pytest.fail("premature publication"))
    with pytest.raises(Invalid, match=f"^{reason}$"):
        audit.run(tmp_path, folder, si, pins, out, None)
    assert not out.exists()


def test_link_three_synthetic_banks_from_earlier_producer_then_replay(
    trial, monkeypatch, capsys
):
    # Keep the FA1 producer, loader, normalization, scoring and output real.
    # The in-memory SI1 double supplies the same cuts and one changed spelling.
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    t = trial
    t.head = audit.ORIGIN
    t.model.keep_inputs = False
    sizes = {"tune": (348, 348), "guard": (576, 601), "holdout": (280, 281)}
    monkeypatch.setattr(audit.fr, "COUNTS", sizes)
    reference = t.root / "si1-control"
    reference.mkdir()
    prior = {"groups": {}}
    for split, (waves, clips) in sizes.items():
        cases = manifest(split)
        cuts = {}
        for i, key in enumerate(cases):
            count = 0 if not i else 2 if i <= clips - waves + 1 else 1
            cuts[key] = tuple(
                audit.fr.sc.Cut(j * 1280, (j + 1) * 1280, reader.frame(i))
                for j in range(count)
            )
        digest = audit.fr.sc._sequence(cuts)
        t.records[split] = (
            cases,
            cuts,
            dict(sequence_sha256=digest, segments_sha256=digest),
        )
        prior["groups"][split] = {"pins": {"segments.jsonl": digest}}
    seals = audit.fr.run(t.root, t.out)
    t.head = "b" * 40
    capsys.readouterr()

    def bound(path):
        assert path == reference / "report.json"
        return {"git": t.head}, prior

    def restore(root, folder, split, info):
        assert root == t.root and folder == reference and info == prior["groups"][split]
        cases, cuts, _ = t.records[split]
        rows = {
            (key, i): {"reads": [{"text": "uno dos"}]}
            for key, group in cuts.items()
            for i in range(len(group))
        }
        rows[next(iter(rows))]["reads"][0]["text"] = "¡Uno dos!"
        return cases.copy(), None, None, rows

    monkeypatch.setattr(audit.si, "bound_report", bound)
    monkeypatch.setattr(audit.si, "restore", restore)
    monkeypatch.setattr(audit.fr, "_worker", lambda: pytest.fail("extra transcription"))
    out = t.root / "fa1-audit.json"
    args = t.root, t.out, reference, list(seals.values()), out
    audit.run(*args, None)
    raw = out.read_bytes()
    pin = hashlib.sha256(raw).hexdigest()
    report = json.loads(raw)
    assert report["source"]["git"] == t.head != report["producer"] == audit.ORIGIN
    assert report["baseline_drift"]
    assert not report["production_authorized_by_report"] and report["synthetic_only"]
    for split, (_, clips) in sizes.items():
        item = report["groups"][split]
        assert item["input_sha256"] == seals[split]
        assert item["baseline"] == dict(
            n=clips, raw_different=1, normalized_different=0
        )
        assert item["performance"]["calls"] == 8 * clips
        assert item["scores"]["coverage"]["all"]["cuts"] == clips
    for source in (
        "factor_reads.py",
        "factor_score.py",
        "measure.py",
        "solo_literal.py",
        "solo_island.py",
        "experiment.py",
        "word_context_score.py",
    ):
        digest = hashlib.sha256((audit.exp.LAB / source).read_bytes()).hexdigest()
        assert report["evaluator"][source] == digest
    audit.run(*args, pin)
    assert out.read_bytes() == raw
    assert capsys.readouterr() == (
        ("checked tune 348\nchecked guard 601\nchecked holdout 281\n" + pin + "\n") * 2,
        "",
    )


def test_invalid_reference_rejected_before_first_read(tmp_path, monkeypatch):
    root = tmp_path.resolve()
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    bad = root / "other"
    bad.mkdir()
    monkeypatch.setattr(audit.si, "bound_report", lambda path: pytest.fail("read"))
    with pytest.raises(Invalid, match="^fa1_audit$"):
        audit.evaluate(root, root / "fa1-bank", bad, [c * 64 for c in "abc"])


@pytest.mark.parametrize("fault", ["none", "staged", "input", "directory"])
def test_staged_write_validates_before_link_and_syncs_directory(
    tmp_path, monkeypatch, fault
):
    root = tmp_path.resolve()
    out = root / "fa1-audit.json"
    events = []
    sync, link = os.fsync, os.link

    def observe_sync(fd):
        folder = stat.S_ISDIR(os.fstat(fd).st_mode)
        events.append("directory" if folder else "staged")
        if folder and fault == "directory" and out.exists():
            raise OSError("sync")
        sync(fd)

    def observe_link(*args):
        events.append("link")
        link(*args)

    def check():
        events.append("check")
        assert not out.exists()
        if fault == "input":
            raise Invalid("fa1_input_drift")
        if fault == "staged":
            (staged,) = root.iterdir()
            staged.write_bytes(b"damaged")

    monkeypatch.setattr(os, "fsync", observe_sync)
    monkeypatch.setattr(os, "link", observe_link)
    if fault == "none":
        audit.publish(out, b"synthetic", check=check)
        assert events == ["staged", "check", "link", "directory"]
        assert list(root.iterdir()) == [out] and out.read_bytes() == b"synthetic"
        assert stat.S_IMODE(out.stat().st_mode) == 0o600
    else:
        error = {
            "staged": "fa1_changed",
            "input": "fa1_input_drift",
            "directory": "sync",
        }
        with pytest.raises(
            OSError if fault == "directory" else Invalid, match=f"^{error[fault]}$"
        ):
            audit.publish(out, b"synthetic", check=check)
        if fault != "directory":
            assert events == ["staged", "check"]
        assert not list(root.iterdir())


def test_other_checkout_cannot_impersonate_local_sources(tmp_path, monkeypatch):
    monkeypatch.setattr(audit.measure, "__file__", str(tmp_path / "measure.py"))
    with pytest.raises(Invalid, match="^fa1_evaluator_path$"):
        audit._evaluator()


@pytest.mark.parametrize("replace_file", [True, False])
def test_failed_final_validation_rolls_back_only_own_output(
    tmp_path, monkeypatch, replace_file
):
    root = tmp_path.resolve()
    out = root / "fa1-audit.json"
    link = os.link

    def mutate(*args):
        link(*args)
        if replace_file:
            out.unlink()
        out.write_bytes(b"different")

    monkeypatch.setattr(os, "link", mutate)
    with pytest.raises(Invalid, match="^fa1_changed$"):
        audit.publish(out, b"original")
    if replace_file:
        assert list(root.iterdir()) == [out] and out.read_bytes() == b"different"
    else:
        assert not list(root.iterdir())
