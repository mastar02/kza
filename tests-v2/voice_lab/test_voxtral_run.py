"""VX52. Real paired tape and score, with symbolic model and decoder only."""

import sys
from types import SimpleNamespace
from unittest.mock import Mock, call

import pytest

import granite_cli as cli
import granite_inputs as inputs
import granite_run as run
from experiment import Invalid
from hybrid_run import encode, sha
from test_granite_seq_run import _elapsed, _publications

LABEL = "vx52-synthetic"
PLAN = "6859a30b3d431d8661f28cbdb5b03d6db81c943f638adeb20169171a95e40311"
# Token 4 deliberately decodes just like 1. A summary cannot detect this drift.
WORDS = (
    "",
    "Nexa, apagá la luz",
    "Nexa, apagá el escritorio",
    "Nexa, apagues la luz",
    "Nexa, apagá la luz",
)


@pytest.fixture(scope="module")
def bank():
    return _publications()


def _fixture(path, patch, bank):
    root = path.resolve()
    root.chmod(0o700)
    reader = Mock(processor=object())

    def decode(proc, ids, samples):
        assert proc in (reader.processor, vx.processor.return_value)
        assert samples == len(bank.pcm[0])
        (symbol,) = ids
        return WORDS[symbol]

    vx = SimpleNamespace(
        PLAN=PLAN,
        Reader=Mock(return_value=reader),
        processor=Mock(return_value=object()),
        decode=Mock(side_effect=decode),
        contract=Mock(return_value={"fixture": "vx52"}),
    )

    def source(*, seq=None, vx=None):
        assert seq is None and vx is sys.modules["voxtral_realtime"]
        return {"synthetic": vx.PLAN}

    patch.setitem(sys.modules, "voxtral_realtime", vx)
    patch.setattr(inputs, "inventory", lambda _: bank)
    patch.setattr(inputs, "source", source)
    _elapsed(patch)
    return SimpleNamespace(root=root, folder=root / LABEL, vx=vx, reader=reader)


def _acquire(lab, outputs):
    lab.reader.side_effect = [
        RuntimeError("synthetic-canary") if i is None else ([i], WORDS[i])
        for i in outputs
    ]
    pin = run.execute(lab.root, LABEL, vx=True)
    body, raw = run.read(lab.root, lab.folder, pin)
    report = run.stage.record(body, "fixture")
    assert sha(body) == pin and report["readings_sha256"] == sha(raw)
    assert b"synthetic-canary" not in body + raw
    return pin, report, raw


def test_vx_keeps_forward_even_when_reverse_recovers_the_lost_read(
    tmp_path, monkeypatch, bank
):
    lab = _fixture(tmp_path, monkeypatch, bank)
    pin, report, raw = _acquire(lab, (None, 2, 0, 3, 2, 1))
    assets = lab.root / "assets" / "vx52"
    assert report["schema"] == "nexa-voxtral-paired-readings-v1"
    assert report["source"] == {"synthetic": PLAN}
    assert report["config"] == lab.vx.contract.return_value
    assert report["inputs"] == bank.identity()
    assert report["synthetic_only"] is True
    assert report["production_authorized_by_report"] is False
    assert (
        report["physical_actions_measured"] is report["independent_validation"] is False
    )
    first = report["primary"]
    assert first["schema"] == "nexa-synthetic-voxtral-score-v1"
    assert (
        sha(encode(first))
        == report["comparisons"]["forward"]
        != report["comparisons"]["reverse"]
    )
    assert first["distinct_intervals"] == 3
    for arm in ("current", "observe"):
        cell = first["arms"][arm]["off_literal"]
        assert cell["vx"]["empty"] == cell["published"] == 1
        assert cell["vx"]["delivered"]["exact"] == 0
    assert report["divergent"] == dict(status=1, tokens=2, text=2)
    assert {
        "inference_error",
        "different_passes",
        "prior",
        "no_gain_off_literal",
    } <= set(report["blockers"])
    assert report["costs"]["forward"]["errors"] == 1
    assert report["costs"]["forward"]["empty"] == 2
    assert report["costs"]["reverse"]["errors"] == 0
    rows = run.stage.record(raw, "fixture")["records"]
    assert [row["index"] for row in rows] == [0, 1, 2, 2, 1, 0]
    assert [(r["tokens"], r["status"]) for r in rows[:3]] == [
        ([], "error"),
        ([2], "ok"),
        ([0], "ok"),
    ]
    seen = [sha(c.args[0]) for c in lab.reader.call_args_list]
    assert seen == bank.keys + bank.keys[::-1]
    lab.vx.processor.assert_not_called()
    lab.vx.decode.reset_mock()

    # A fresh decoder rechecks every success (including the valid empty
    # read), never repeats inference and releases only the verified pin.
    io = SimpleNamespace(umask=Mock(), write=Mock(return_value=65), close=Mock())
    monkeypatch.setattr(cli, "os", io)
    monkeypatch.setattr(
        cli, "resource", SimpleNamespace(RLIMIT_CORE=0, setrlimit=Mock())
    )
    monkeypatch.setattr(
        sys, "argv", ["run", str(lab.root), LABEL, "--vx", "--verify", pin]
    )
    assert cli.main(19) == 0
    io.write.assert_called_once_with(19, (pin + "\n").encode())
    io.close.assert_called_once_with(19)
    lab.vx.Reader.assert_called_once_with(assets)
    lab.vx.processor.assert_called_once_with(assets)
    assert lab.vx.decode.call_args_list == [
        call(lab.vx.processor.return_value, [token], len(bank.pcm[0]))
        for token in (2, 0, 3, 2, 1)
    ]
    assert lab.reader.call_count == 6


@pytest.fixture(scope="module")
def sealed(tmp_path_factory, bank):
    with pytest.MonkeyPatch.context() as patch:
        lab = _fixture(tmp_path_factory.mktemp("vx52"), patch, bank)
        _, report, raw = _acquire(lab, (1, 2, 3, 3, 2, 4))
        return encode(report), raw


def test_equal_scores_do_not_mask_token_drift(sealed):
    report = run.stage.record(sealed[0], "fixture")
    forward = sha(encode(report["primary"]))
    assert report["comparisons"] == {"forward": forward, "reverse": forward}
    assert report["divergent"] == dict(status=0, tokens=1, text=0)
    assert "different_passes" in report["blockers"]
    assert "inference_error" not in report["blockers"]


@pytest.mark.parametrize(
    "change,reason",
    [
        ("signal", "gr5_schedule"),
        ("duration", "gr5_schedule"),
        ("order", "gr5_schedule"),
        ("missing", "gr5_records"),
        ("tokens", "gr5_replay"),
        ("text", "gr5_replay"),
        ("memory", "q17_timing"),
        ("cpu", "q17_timing"),
        ("wall", "q17_timing"),
        ("token_drift", "gr5_pin"),
        ("reverse_score", "gr5_pin"),
        ("family", "gr5_pin"),
        ("missing_output", "gr5_files"),
    ],
)
def test_resealed_reverse_or_report_cannot_change_the_evidence(
    tmp_path, monkeypatch, bank, sealed, change, reason
):
    lab = _fixture(tmp_path, monkeypatch, bank)
    report, data = (run.stage.record(b, "fixture") for b in sealed)
    rows = data["records"]
    last = rows[-1]
    if change == "order":
        # Identical tokens and text but opposite pass.
        rows[1], rows[4] = rows[4], rows[1]
    elif change == "missing":
        rows.pop()
    elif change == "token_drift":
        # Text and aggregate scores still match. The old divergent count does not.
        last["tokens"] = [1]
    elif change == "reverse_score":
        report["comparisons"]["reverse"] = "a" * 64
    elif change == "family":
        report["schema"] = "nexa-seq-paired-readings-v1"
    elif change != "missing_output":
        last.update(
            {
                "signal": dict(signal=bank.keys[1]),
                "duration": dict(samples=last["samples"] - 1280),
                "tokens": dict(tokens=[2]),
                "text": dict(text=WORDS[2]),
                "memory": dict(peak_rss_kib=rows[-2]["peak_rss_kib"] - 1),
                "cpu": dict(cpu_ns=True),
                "wall": dict(wall_ns=0),
            }[change]
        )
    raw = encode(data)
    body = encode(report | dict(readings_sha256=sha(raw)))
    files = {run.REPORT: body, run.ROWS: raw}
    if change == "missing_output":
        del files[run.ROWS]
    run.stage.store_new(lab.root, lab.folder, files)
    pin = sha(body)
    if change != "missing_output":
        assert run.read(lab.root, lab.folder, pin) == (body, raw)
    # A stale summary alone must not mask a broken schedule, timer or decoder.
    with pytest.raises(Invalid, match=f"^{reason}$"):
        run.execute(lab.root, LABEL, pin, vx=True)
    lab.vx.Reader.assert_not_called()
    lab.reader.assert_not_called()
