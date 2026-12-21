"""CV163. Bind real synthetic CT2 fixtures to short causal layouts and an inert binary."""

from copy import deepcopy
import os
import runpy
import sys

import pytest

from experiment import Invalid
from hybrid_run import encode, sha
import leading_report as report
import leading_reads as run
import test_ct2_export as images
import test_leading_score as scores
import test_transfer_router as wire

trial, lab = images.trial, wire.lab


@pytest.fixture
def plan(monkeypatch, trial, lab, request):
    t = trial
    suite, slots, pcm, layout, tapes, receipts = scores._bank(
        monkeypatch, getattr(request, "param", "vd54")
    )
    t.suite = suite
    t.parts = (slots, pcm, layout)
    t.worker = lab
    t.columns = dict(
        views=list(run.inputs.VIEWS),
        slots=len(slots),
        unique=len(pcm),
        order_sha256=sha(encode(list(pcm))),
        layout_sha256=sha(encode(layout)),
        score_frames_observed=sum(
            r["clip"]["end"] // scores.F for r in layout if r["clip"]
        ),
        extra_frames_observed=0,
        groups={"all": {"scheduled": len(slots)}},
    )
    t.metadata = dict(
        suite=suite,
        ft97=sha(b"mock"),
        synthetic_only=True,
        production_authorized_by_report=False,
    )
    t.origin = (88, 4)
    run.store.store_new(t.root, t.root / ("ft97-" + suite), {run.ft97.SUMMARY: b"mock"})
    monkeypatch.setattr(run, "EXPORTED", run.read.export.run(t.root))
    monkeypatch.setitem(run.inputs.replay.PINS, suite, t.metadata["ft97"])
    monkeypatch.setattr(run.inputs.replay, "ANCHOR", lab.head)
    monkeypatch.setattr(report.comparison, "BINARY", lab.pin)
    monkeypatch.setattr(run.read, "_source", lambda: dict(checkout=lab.head))
    monkeypatch.setattr(
        run.inputs, "_scope", lambda *args: (t.origin, t.metadata.copy())
    )
    monkeypatch.setattr(
        run.inputs,
        "inventory",
        lambda *args: ((t.origin, t.metadata.copy()), t.columns, t.parts),
    )
    lab.respond = lambda rows: wire._stdout([receipts[r["key"]] for r in rows])
    t.calls = []

    def acquire(root, signals, order, arm):
        assert root == t.root and signals is pcm
        t.calls.append((order, arm))
        return deepcopy(tapes[order][arm]), dict(
            before=[6000, 50, 3],
            load_ns=60,
            samples=[[2200, 60, 40], [2118, 63, 78]],
            process_maxrss_kib=3000,
        )

    monkeypatch.setattr(run.read, "_acquire", acquire)
    t.read = (t.root, suite)
    t.compare = (t.root, lab.binary, suite)
    t.file = lambda o, a: run.destination(t.root, suite, o, a) / run.ft97.SUMMARY
    t.geometry = run._manifest(t.root, suite) / run.ft97.SUMMARY
    t.result = t.root / ("cv163-comparison-" + suite) / run.ft97.SUMMARY
    return t


@pytest.fixture
def sealed(plan, monkeypatch):
    t = plan
    t.pin = run.run(*t.read)
    t.tapes = [run.run(*t.read, t.pin, o, a) for o, a in run.SCHEDULE]
    assert t.calls == list(run.SCHEDULE)
    monkeypatch.setattr(
        run.read, "_acquire", lambda *a: pytest.fail("unexpected acquisition")
    )
    return t


def test_cli_replays_without_gpu_and_never_publishes_a_house_result(sealed, capsys):
    t = sealed
    args = [str(t.root), t.suite]
    assert run.main([*args, "--verify", t.pin]) == 0
    assert capsys.readouterr().out == t.pin + "\n"
    for (order, arm), stamp in zip(run.SCHEDULE, t.tapes, strict=True):
        assert run.main([*args, t.pin, order, arm, "--verify", stamp]) == 0
        assert capsys.readouterr().out == stamp + "\n"
    cli = [str(t.root), str(t.worker.binary), t.suite, t.pin, *t.tapes]
    assert report.main(cli) == 0
    raw = t.result.read_bytes()
    assert capsys.readouterr().out == sha(raw) + "\n"
    assert report.main([*cli, "--verify", sha(raw)]) == 0
    assert capsys.readouterr().out == sha(raw) + "\n"
    doc = run.store.record(raw, "test")
    assert all(doc[k] is v for k, v in run.FLAGS.items())
    assert doc["results_are_proposals"] and not doc["functional_success_measured"]
    assert not doc["room_scored"] and doc["geometry"] == t.pin
    assert doc["costs"]["n"] == 2 and doc["paired"]["slots"] == 5
    assert [r["tape"] for r in doc["inputs"]] == t.tapes
    # The inert router itself runs in both orders, once per CLI call.
    assert len(t.worker.calls) == 4
    assert t.worker.calls[0] == t.worker.calls[1][::-1]
    assert t.worker.calls[:2] == t.worker.calls[2:]
    assert all(
        x not in raw
        for x in (
            b"CANARY",
            b"apag",
            b"Nexia",
            b"escritorio",
            sha(scores.WAVE).encode(),
        )
    )
    with pytest.raises(Invalid, match="cv163r_exists"):
        report.run(*t.compare, t.pin, t.tapes)


@pytest.mark.parametrize(
    "fault",
    ["view", "timing", "extra", "order", "wave", "role", "scope", "stored", "position"],
)
def test_foreign_preflight_cannot_load_a_model(plan, fault):
    t = plan
    pin = run.run(*t.read)
    slots, pcm, layout = t.parts
    if fault == "view":
        t.columns["views"] = ["early", "native", "bounded"]
    if fault == "timing":
        t.columns["score_frames_observed"] += 1
    if fault == "extra":
        t.columns["extra_frames_observed"] = False
    if fault == "order":
        t.columns["order_sha256"] = "f" * 64
    if fault == "wave":
        layout[0]["key"] = "f" * 64
    if fault == "role":
        t.metadata["production_authorized_by_report"] = True
    if fault == "scope":
        t.metadata["experiment"] = "other"
    if fault == "position":
        slots[0][0]["text"] += " X"
    if fault == "stored":
        t.geometry.write_bytes(b"{}")
        pin = sha(b"{}")
    why = {
        "wave": "cv163s_wave",
        "role": "cv163r_identity",
        "scope": "cv163r_manifest",
        "stored": "cv163r_manifest",
        "position": "cv163r_manifest",
    }.get(fault, "cv163r_index")
    with pytest.raises(Invalid, match=f"^{why}$"):
        run.run(*t.read, pin, "forward", "base")
    assert not t.calls and not t.file("forward", "base").exists()


@pytest.mark.parametrize(
    "fault",
    [
        "empty",
        "old",
        "misordered",
        "partial",
        "arm",
        "model",
        "rows",
        "telemetry",
        "grant",
        "extension",
    ],
)
def test_six_exact_authentic_readings_required_before_router(sealed, fault):
    t = sealed
    path = t.file(*run.SCHEDULE[-1])
    if fault == "empty":
        t.tapes.clear()
    elif fault == "old":
        t.tapes[-1] = t.tapes[0]
    elif fault == "misordered":
        t.tapes.reverse()
    elif fault == "partial":
        t.tapes.pop()
    else:
        doc = run.store.record(path.read_bytes(), "test")
        if fault == "model":
            doc["model"] = "e" * 64
        if fault == "arm":
            doc["arm"] = "wla2"
        if fault == "extension":
            doc["geometry"] = "a" * 64
        if fault == "rows":
            doc["rows"].reverse()
        if fault == "telemetry":
            doc["telemetry"]["load_ns"] = True
        if fault == "grant":
            doc["production_authorized_by_report"] = True
        raw = encode(doc)
        path.write_bytes(raw)
        t.tapes[-1] = sha(raw)
    why = {
        "empty": "wt102u_count",
        "partial": "wt102u_count",
        "old": "wt102u_duplicate",
        "misordered": "ac7_seal",
        "rows": "wt102_row",
        "telemetry": "wt102r_telemetry",
    }.get(fault, "cv163r_binding")
    with pytest.raises(Invalid, match=f"^{why}$"):
        report.run(*t.compare, t.pin, t.tapes)
    assert not t.worker.calls and not t.result.exists()


@pytest.mark.parametrize(
    "fault",
    [
        "root",
        "wave",
        "label",
        "layout",
        "counts",
        "tape",
        "binary",
        "receipts",
        "telemetry",
        "geometry",
        "replaced",
    ],
)
def test_drift_during_evaluation_leaves_no_report(sealed, fault, monkeypatch):
    t = sealed
    original = run.observer.report

    def altered(suite, slots, pcm, layout, tapes, receipts):
        doc = original(suite, slots, pcm, layout, tapes, receipts)
        if fault == "wave":
            layout[1]["key"] = "0" * 64
        if fault == "label":
            slots[1][0]["text"] = "changed"
        if fault == "layout":
            layout[0]["early"]["end"] -= 1
        if fault == "counts":
            doc["slots"] += 1
        if fault == "tape":
            tapes["forward"]["base"].clear()
        if fault == "binary":
            t.worker.binary.touch()
        if fault == "receipts":
            receipts.clear()
        if fault == "root":
            t.origin = (88, 5)
        if fault == "telemetry":
            t.file("reverse", "base").write_bytes(b"{}")
        if fault == "geometry":
            t.geometry.write_bytes(b"{}")
        if fault == "replaced":
            path = t.file("reverse", "wla2")
            path.rename(path.with_name("before"))
            path.write_bytes(path.with_name("before").read_bytes())
            path.chmod(0o600)
            path.with_name("before").unlink()
        return doc

    monkeypatch.setattr(run.observer, "report", altered)
    why = {
        "wave": "cv163s_wave",
        "label": "cv163r_drift",
        "layout": "cv163s_crop",
        "counts": "cv163u_totals",
        "tape": "wt102_count",
        "root": "cv163r_drift",
        "geometry": "ac7_seal",
        "telemetry": "ac7_seal",
    }.get(fault, "cv163u_drift")
    with pytest.raises(Invalid, match=f"^{why}$"):
        report.run(*t.compare, t.pin, t.tapes)
    assert t.worker.calls and not t.result.exists()


@pytest.mark.parametrize(
    "fault", ["pre", "post", "bad_source", "bad_frames", "bad_inputs", "stage"]
)
def test_drift_or_invalid_policy_never_publishes_a_tape(plan, monkeypatch, fault):
    t = plan
    pin = run.run(*t.read)
    acquire = run.read._acquire

    def alter(*args):
        rows, gpu = acquire(*args)
        if fault == "post":
            t.origin = (0, 6)
        if fault == "bad_frames":
            t.columns["score_frames_observed"] -= 1
        if fault == "bad_inputs":
            t.parts[0][0][0]["text"] += "!"
        if fault == "stage":
            t.geometry.write_bytes(b"{}")
        return rows, gpu

    monkeypatch.setattr(run.read, "_acquire", alter)
    if fault == "pre":
        t.metadata["ft97"] = "0" * 64
    if fault == "bad_source":
        monkeypatch.setitem(run.read.FLAGS, "independent_validation", True)
    why = {
        "pre": "cv163r_identity",
        "stage": "ac7_seal",
        "bad_frames": "cv163r_index",
        "bad_source": "cv163r_source",
    }.get(fault, "cv163r_drift")
    with pytest.raises(Invalid, match=f"^{why}$"):
        run.run(*t.read, pin, "forward", "wla1")
    assert not t.file("forward", "wla1").exists()
    assert bool(t.calls) == (fault not in ("pre", "bad_source"))


def test_options_do_not_echo_arguments_and_restore_mask(plan, capsys):
    t = plan
    mask = os.umask(0o027)
    try:
        for tail in (
            ["CANARY"],
            ["a" * 64, "forward", "CANARY"],
            ["--verify", "f" * 64, "--verify", "a" * 64],
        ):
            assert run.main([str(t.root), t.suite, *tail]) == 1
            captured = capsys.readouterr()
            assert not captured.out and captured.err == "cv163r_invalid\n"
            assert os.umask(0o027) == 0o027
        assert (
            report.main(
                [
                    str(t.root),
                    str(t.worker.binary),
                    t.suite,
                    "CANARY",
                    *(["a" * 64] * 6),
                ]
            )
            == 1
        )
        captured = capsys.readouterr()
        assert not captured.out and captured.err == "cv163u_invalid\n"
        assert os.umask(0o027) == 0o027
        assert not t.calls
    finally:
        os.umask(mask)


@pytest.mark.parametrize("target", ["manifest", "recording", "comparison"])
@pytest.mark.parametrize("fault", ["pin", "missing", "write"])
def test_verification_requires_the_same_artifact(sealed, target, fault):
    t = sealed
    if target == "comparison":
        pin = report.run(*t.compare, t.pin, t.tapes)
        path = t.result
        fn = report.run
        args = (*t.compare, t.pin, t.tapes)
    elif target == "recording":
        pin = t.tapes[0]
        path = t.file(*run.SCHEDULE[0])
        fn = run.run
        args = (*t.read, t.pin, *run.SCHEDULE[0])
    else:
        pin = t.pin
        path = t.geometry
        fn = run.run
        args = t.read
    if fault == "pin":
        pin = "9" * 64
    if fault == "missing":
        path.unlink()
    if fault == "write":
        path.write_bytes(b"{}")
    before = list(t.worker.calls)
    with pytest.raises(
        Invalid, match="^ft97_files$" if fault == "missing" else "^ac7_seal$"
    ):
        fn(*args, verify=pin)
    assert t.worker.calls == before and len(t.calls) == 6


@pytest.mark.parametrize("plan", ["ba1", "vd86"], indirect=True)
def test_room_requires_the_original_room_reference(sealed, plan):
    t = sealed
    assert t is plan
    report.run(*t.compare, t.pin, t.tapes)
    doc = run.store.record(t.result.read_bytes(), "study")
    expected = t.suite == "ba1"
    assert doc["room_scored"] is doc["paired"]["room_scored"] is expected
    assert doc["paired"]["reverse"]["by_view"]["bounded"]["base"]["all"][
        "target_eligible"
    ] == (2 if expected else 0)
    for body in (t.result.read_bytes(), t.geometry.read_bytes()):
        for token in (
            b"Nexia",
            b"CANARY",
            b"escritorio",
            b"apag",
            sha(scores.WAVE).encode(),
        ):
            assert token not in body
    # Tapes contain synthetic ASR outputs by design. They may never include
    # source labels, room metadata, whole-input digests or untouched controls.
    for o, a in run.SCHEDULE:
        raw = t.file(o, a).read_bytes()
        assert not any(
            k in raw
            for k in (b"CANARY", b"Nexia", b"escritorio", sha(scores.WAVE).encode())
        )


def test_replaced_but_identical_tape_cannot_verify(sealed, monkeypatch):
    t = sealed
    original = run.readback

    def replaced(*args):
        stamp, rows, telemetry = original(*args)
        return (stamp[0], {}), rows, telemetry

    monkeypatch.setattr(run, "readback", replaced)
    with pytest.raises(Invalid, match="^cv163r_replaced$"):
        run.run(*t.read, t.pin, *run.SCHEDULE[0], verify=t.tapes[0])


def test_real_entrypoint_uses_the_file_even_as_main(plan, monkeypatch, capsys):
    t = plan
    # Re-enter the actual CLI under __main__ with the small export fixture.
    # Keep the normal module identity and executable path checks intact.
    saved = run.read._scope

    def fake_weights(root, suite, baseline, exported):
        stamp, meta = saved(root, suite, baseline, run.EXPORTED)
        return stamp, dict(meta, exported=exported)

    monkeypatch.setattr(run.read, "_scope", fake_weights)
    monkeypatch.setattr(sys, "argv", [run.__file__, str(t.root), t.suite])
    with pytest.raises(SystemExit) as stopped:
        runpy.run_path(run.__file__, run_name="__main__")
    assert stopped.value.code == 0
    assert capsys.readouterr().out == sha(t.geometry.read_bytes()) + "\n"
    assert not t.calls
