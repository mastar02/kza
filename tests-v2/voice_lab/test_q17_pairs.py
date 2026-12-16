"""Q17-P. Exercise the sealed wrapper with synthetic rows and a tiny decoder."""

from dataclasses import replace
import json
from struct import pack
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

import q17_pairs as pairs
from experiment import Invalid
from fresh_bank import publish
from hybrid_run import encode, sha
from test_q17_pairs_score import OFF, batch

CANARY = "synthetic-private-canary"
ORIGIN = {"git": "acquisition"}
CONFIG = {"device": "cpu"}


def decode(ids, *, skip_special_tokens):
    assert skip_special_tokens is True
    # Two different tokenizations of the same text, and a silent token.
    pieces = {0: "", 1: CANARY, 2: OFF, 3: OFF, 151643: "", 151645: ""}
    return "".join(pieces[i] for i in ids)


@pytest.fixture(scope="module")
def example():
    rows, texts = batch(
        {
            0: [(OFF, CANARY, OFF, True, "cur")],
            36: [(CANARY, "", "", False, "h90")],
        },
        whole=CANARY,
    )
    # Distinct, immutable float buffers stay in memory. No waveform files.
    pcm = tuple(
        memoryview(pack("<f", (i + 1) / 1024) * (320 + i)).cast("f")
        for i in range(len(texts))
    )
    keys = tuple(map(sha, pcm))
    data = pairs.tape.bank.Inputs(pcm, keys, rows, {"rows": 504, "signals": len(texts)})
    tokens = {CANARY: [1, 151643], OFF: [2, 151643], "": [151645]}
    timing = dict(cpu_ns=42, wall_ns=17, peak_rss_kib=100)
    records = []
    indices = range(len(texts))
    for order, sequence in (("forward", indices), ("reverse", reversed(indices))):
        for position, i in enumerate(sequence):
            records.append(
                dict(
                    order=order,
                    position=position,
                    index=i,
                    signal=keys[i],
                    samples=len(pcm[i]),
                    status="ok",
                    tokens=tokens[texts[i]],
                    text=texts[i],
                    **timing,
                )
            )
    report = dict(
        schema=pairs.tape.SCHEMA,
        synthetic_only=True,
        production_authorized_by_report=False,
        source=ORIGIN,
        config=CONFIG,
        inputs=data.meta,
        load=timing,
        records=records,
    )
    raw = encode(report)
    return data, raw, pairs.q17.payload(report, data, sha(raw))


@pytest.fixture
def lab(tmp_path, monkeypatch, example):
    root = tmp_path.resolve()
    data, raw, reference = example
    publish(root / pairs.READINGS, raw)
    publish(root / pairs.REFERENCE, reference)
    monkeypatch.setattr(pairs, "TAPE", sha(raw))
    monkeypatch.setattr(pairs, "REPORT", sha(reference))
    monkeypatch.setattr(pairs, "ORIGIN", sha(encode(ORIGIN)))
    monkeypatch.setattr(pairs.tape, "source", Mock(return_value={"git": "analysis"}))
    monkeypatch.setattr(pairs.tape, "inventory", Mock(return_value=data))
    monkeypatch.setattr(pairs.cpu, "contract", Mock(return_value=CONFIG))
    decoder = SimpleNamespace(tokenizer=range(151646), decode=decode)
    monkeypatch.setattr(pairs.cpu, "processor", Mock(return_value=decoder))
    monkeypatch.setattr(
        pairs.cpu, "Reader", Mock(side_effect=AssertionError("inference"))
    )
    return root, root / CANARY, root / "q17-pairs-test.json"


def reseal(root, monkeypatch, report, reference):
    raw = encode(report)
    (root / pairs.READINGS).write_bytes(raw)
    (root / pairs.REFERENCE).write_bytes(reference)
    monkeypatch.setattr(pairs, "TAPE", sha(raw))
    monkeypatch.setattr(pairs, "REPORT", sha(reference))


def test_real_validation_reference_and_pairing_preserve_empty_control(lab, capsys):
    root, _, out = lab
    args = list(map(str, lab))
    # A blocked direct replacement is still eligible for aggregate analysis.
    reference = json.loads((root / pairs.REFERENCE).read_bytes())
    assert "new_empty" in reference["blocked_by"]
    assert pairs.main(args) == 0
    raw = out.read_bytes()
    pin = sha(raw)
    assert capsys.readouterr() == (pin + "\n", "")
    assert pairs.main([*args, "--verify", pin]) == 0
    assert capsys.readouterr() == (pin + "\n", "")
    assert out.read_bytes() == raw and out.stat().st_mode & 0o777 == 0o600
    assert all(t not in raw for t in (b"Nexa", CANARY.encode(), str(root).encode()))
    report = json.loads(raw)
    assert report["schema"] == "nexa-q17-pairs-v1"
    assert report["synthetic_only"] is True
    assert report["independent_validation"] is False
    assert report["production_authorized_by_report"] is False
    assert report["inference_executed_by_report"] is False
    assert report["source"] == dict(
        git="analysis", pairs_plan_sha256=pairs.PLAN, acquisition_sha256=pairs.ORIGIN
    )
    assert report["readings_sha256"] == pairs.TAPE
    assert report["reference_sha256"] == pairs.REPORT
    assert report["waves"] == 504 and report["signals"] == 506
    ks = report["comparison"]["banks"]["ks2"]
    assert ks["off_literal"]["cur"]["words"]["first"]["patterns"]["101"] == 1
    control = ks["controls"]["h90"]["conservative"]["first"]
    assert control["patterns"]["000"] == control["publications"] == 1
    assert control["missing"] == 107
    pairs.cpu.Reader.assert_not_called()
    with pytest.raises(Invalid, match="q17_existing"):
        pairs.run(*lab)
    out.write_bytes(encode(report | {"production_authorized_by_report": True}))
    with pytest.raises(Invalid, match="q17p_recompute"):
        pairs.run(*lab, verify=sha(out.read_bytes()))


@pytest.mark.parametrize("fault", ["tokens", "text", "status", "both_failed", "no_eos"])
def test_tape_and_reference_can_be_valid_but_unfit_for_agreement(
    lab, example, monkeypatch, fault
):
    data, raw, _ = example
    report = json.loads(raw)
    first, second = report["records"][1], report["records"][-2]
    assert first["index"] == second["index"] == 1
    if fault == "tokens":
        second["tokens"] = [3, 151643]  # Same decoded text.
    elif fault == "text":
        first.update(tokens=[1, 151643], text=CANARY)
    elif fault in ("status", "both_failed"):
        second.update(status="error", tokens=[], text="")
        if fault == "both_failed":
            first.update(status="error", tokens=[], text="")
    else:
        # Both identical capped reads are legal Q17 observations, without EOS.
        for row in (first, second):
            row["tokens"] = [2] + [0] * 63
    reference = pairs.q17.payload(report, data, sha(encode(report)))
    reseal(lab[0], monkeypatch, report, reference)
    with pytest.raises(Invalid, match=r"\Aq17p_unstable\Z"):
        pairs.run(*lab)
    assert not lab[-1].exists()


def test_alignment_requires_both_complete_passes_and_equal_strings(example):
    data, raw, _ = example
    records = json.loads(raw)["records"]
    n = len(data.pcm)
    assert pairs.stable(records, n)[1] == OFF
    for missing in (records[:n], records[1:], records[:-1]):
        with pytest.raises(Invalid, match="q17p_count"):
            pairs.stable(missing, n)
    # Isolate the local text guard. An actual token/text mismatch is caught
    # earlier by tape.validation when going through the full wrapper.
    records[-2]["text"] = CANARY
    with pytest.raises(Invalid, match="q17p_unstable"):
        pairs.stable(records, n)


@pytest.mark.parametrize(
    "position,patch,reason",
    [
        (1, {"signal": "a" * 64}, "q17_schedule"),
        (-2, {"signal": "b" * 64}, "q17_schedule"),
        (-2, {"order": "forward"}, "q17_schedule"),
        (-2, {"position": 1}, "q17_schedule"),
        (1, {"index": 0}, "q17_schedule"),
        (-2, {"tokens": [2]}, "q17_tokens"),
        (1, {"text": CANARY}, "q17_tokens"),
    ],
)
def test_real_tape_checks_precede_reference(
    lab, example, monkeypatch, position, patch, reason
):
    _, raw, reference = example
    report = json.loads(raw)
    report["records"][position].update(patch)
    reseal(lab[0], monkeypatch, report, reference)
    with pytest.raises(Invalid, match=rf"\A{reason}\Z"):
        pairs.run(*lab)
    assert not lab[-1].exists()


@pytest.mark.parametrize(
    "fault", ["origin", "reference", "tape_pin", "report_pin", "unset"]
)
def test_each_frozen_artifact_is_mandatory(lab, example, monkeypatch, fault):
    _, raw, reference = example
    root = lab[0]
    report = json.loads(raw)
    if fault == "origin":
        report["source"] = {"git": "analysis"}
        reseal(root, monkeypatch, report, reference)
        reason = "q17p_origin"
    elif fault == "reference":
        changed = encode(
            json.loads(reference) | {"production_authorized_by_report": True}
        )
        reseal(root, monkeypatch, report, changed)
        reason = "q17p_reference"
    elif fault == "unset":
        monkeypatch.setattr(pairs, "REPORT", "")
        reason = "q17p_pins"
    else:
        monkeypatch.setattr(
            pairs, "TAPE" if fault == "tape_pin" else "REPORT", "a" * 64
        )
        reason = "q17_pin"
    with pytest.raises(Invalid, match=rf"\A{reason}\Z"):
        pairs.run(*lab)
    assert not lab[-1].exists()


@pytest.mark.parametrize(
    "name",
    [
        "Q17_PAIRS.md",
        "q17.py",
        "q17_cpu.py",
        "q17_inputs.py",
        "q17_tape.py",
        "q17_score.py",
    ],
)
def test_plan_and_frozen_adapters_are_checked_before_loading(lab, monkeypatch, name):
    digest = pairs.exp.digest
    monkeypatch.setattr(
        pairs.exp,
        "digest",
        lambda path: "f" * 64 if path.name == name else digest(path),
    )
    with pytest.raises(Invalid, match="q17p_code"):
        pairs.run(*lab)
    pairs.cpu.processor.assert_not_called()
    assert not lab[-1].exists()


@pytest.mark.parametrize("fault", ["source", "config", "bank", "readings", "report"])
def test_late_drift_prevents_publication(lab, example, fault):
    data = example[0]
    reason = "q17p_drift"
    if fault == "source":
        pairs.tape.source.side_effect = [{"git": "analysis"}, {"git": "changed"}]
    elif fault == "config":
        pairs.cpu.contract.side_effect = [CONFIG, {}]
    elif fault == "bank":
        pairs.tape.inventory.side_effect = [data, replace(data, meta={})]
    else:

        def changed(_):
            path = lab[0] / (pairs.READINGS if fault == "readings" else pairs.REFERENCE)
            path.write_bytes(b"changed after loading")
            return pairs.cpu.processor.return_value

        pairs.cpu.processor.side_effect = changed
        reason = "q17_pin"
    with pytest.raises(Invalid, match=rf"\A{reason}\Z"):
        pairs.run(*lab)
    assert not lab[-1].exists()


def test_output_is_recomputed_before_exclusive_publication(lab, monkeypatch):
    payload = pairs.payload
    changes = iter([b"", b" "])
    with monkeypatch.context() as patch:
        patch.setattr(pairs, "payload", lambda *args: payload(*args) + next(changes))
        with pytest.raises(Invalid, match=r"\Aq17p_drift\Z"):
            pairs.run(*lab)
    assert not lab[-1].exists()

    def collision(path, raw):
        publish(path, b"prior writer")
        publish(path, raw)

    monkeypatch.setattr(pairs, "publish", collision)
    with pytest.raises(FileExistsError):
        pairs.run(*lab)
    assert lab[-1].read_bytes() == b"prior writer"


def test_cli_never_echoes_private_error_or_arguments(lab, capsys):
    pairs.cpu.processor.side_effect = Invalid("q17p_origin: " + CANARY)
    args = list(map(str, lab))
    assert pairs.main(args) == 1
    assert capsys.readouterr() == ("", "q17_pairs_failed\n")
    with pytest.raises(SystemExit) as exc:
        pairs.main([*args, "--" + CANARY])
    out, err = capsys.readouterr()
    assert exc.value.code == 2 and not out and CANARY not in err
    assert not lab[-1].exists()
