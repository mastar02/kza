"""GB52. Exercise the real reader, two-pass tape and scoring with symbolic inputs."""

from contextlib import nullcontext
import sys
from types import SimpleNamespace
from unittest.mock import Mock, call

import numpy as np
import pytest

import addressed_bank as ba15
import granite_cli as cli
import granite_inputs as inputs
import granite_run as run
import granite_seq as seq
from experiment import Invalid
from hybrid_run import encode, sha
from test_addressed_words import _case, _stream
from test_granite_seq import EOS, TORCH, _generation

LABEL = "gb52-synthetic"
GOOD = (1, 1, EOS)
TRUNCATED = (1,) * 96
WORDS = {
    (): "",
    (1, 1): "Nexa, apagá la luz",
    (2,): "Nexa, apagá el escritorio",
    (3,): "Nexa, apagues la luz",
    (4,): "bad\ud800encoding",
    (5,): "replaced\ufffd",
}


class Tensor(np.ndarray):
    def clone(self):
        return self.copy()

    def unsqueeze(self, dim):
        return np.expand_dims(self, dim)


class Features(dict):
    def to(self, device):
        assert device == "cpu"
        return self


def _processor(change=None):
    def prepare(prompt, wav, *, device, return_tensors):
        assert (prompt, device, return_tensors) == ("synthetic-template", "cpu", "pt")
        assert wav.ndim == 2 and wav.shape[0] == 1
        # Expose a missing copy of the caller's sealed signal.
        wav[0, 0] = -0.75
        marker = 3 if change == "missing_audio" else 100352
        return Features(input_ids=np.array([[8, marker, 2]]).view(Tensor))

    def batch(rows, *, skip_special_tokens):
        assert skip_special_tokens is True
        (ids,) = rows
        assert ids[-1] == EOS
        return [WORDS[tuple(ids[:-1])]]

    def plain(ids, *, skip_special_tokens):
        assert skip_special_tokens is False
        return WORDS[tuple(ids)]

    proc = Mock(side_effect=prepare)
    proc.tokenizer.batch_decode.side_effect = batch
    proc.tokenizer.decode.side_effect = plain
    return proc


def _reader(outputs, change=None):
    choices = iter(outputs)

    def generate(*, input_ids, **options):
        assert options == dict(
            max_new_tokens=96,
            do_sample=False,
            num_beams=1,
            output_logits=True,
            return_dict_in_generate=True,
        )
        if change == "prefix":
            # If Reader did not clone the prefix, this would forge both sides.
            input_ids[0, 0] += 1
        result, _ = _generation(next(choices), tuple(input_ids[0]))
        if change == "score":
            result.logits[-1][0, 99] = np.nan
        if change == "winner":
            result.logits[-1][0, 99] = 1
        return result

    reader = seq.Reader.__new__(seq.Reader)
    reader.processor = _processor(change)
    reader.torch = SimpleNamespace(
        **vars(TORCH), inference_mode=nullcontext, from_numpy=lambda x: x.view(Tensor)
    )
    reader.prompt = "synthetic-template"
    reader.model = SimpleNamespace(device="cpu", generate=Mock(side_effect=generate))
    return reader


def _bank(n=1, size=1280):
    pcm = [np.full(size, (i + 1) / 8, dtype="<f4") for i in range(n)]
    return inputs.Bank((), pcm, list(map(sha, pcm)), {}, ["prior"])


def _elapsed(monkeypatch):
    ticks = iter(range(100, 120))
    monkeypatch.setattr(
        run.tape,
        "elapsed",
        lambda _: dict(wall_ns=10**6, cpu_ns=2 * 10**6, peak_rss_kib=next(ticks)),
    )


@pytest.mark.parametrize(
    "bad",
    [
        TRUNCATED,
        (EOS, 1, EOS),
        (1, EOS, EOS),
        (100256, EOS),
        (100352, EOS),
        (4, EOS),
        (5, EOS),
    ],
    ids=[
        "truncated",
        "early_eos",
        "double_eos",
        "pad",
        "audio",
        "encoding",
        "replacement",
    ],
)
def test_bad_completion_is_a_counted_empty_read_followed_by_a_real_reverse_pass(
    bad, monkeypatch
):
    _elapsed(monkeypatch)
    bank = _bank()
    reader = _reader([bad, GOOD])
    data = dict(load=run.tape.elapsed(None), records=run.tape.collect(bank, reader))
    assert [
        (r["order"], r["index"], r["status"], r["tokens"], r["text"])
        for r in data["records"]
    ] == [
        ("forward", 0, "error", [], ""),
        ("reverse", 0, "ok", list(GOOD), WORDS[GOOD[:-1]]),
    ]
    assert reader.model.generate.call_count == 2
    assert bank.keys == list(map(sha, bank.pcm))
    decoder = _processor()
    replay = run.validate(bank, data, decoder, seq)
    decoder.tokenizer.batch_decode.assert_called_once_with(
        [list(GOOD)], skip_special_tokens=True
    )
    costs = run.costs(replay["forward"])
    assert costs["empty"] == costs["errors"] == costs["latency_ms"]["n"] == 1
    assert run.costs(replay["reverse"])["errors"] == 0
    # Error rows cannot carry a rescued reading. Relabelling the same
    # invalid path as successful must also fail during offline verification.
    data["records"][0]["tokens"] = list(bad)
    with pytest.raises(Invalid):
        run.validate(bank, data, _processor(), seq)
    data["records"][0]["status"] = "ok"
    # When the tokenizer produced malformed Unicode, replay the same string.
    # Rejection cannot rely on a disagreement with the stored text alone.
    data["records"][0]["text"] = WORDS.get(bad[:-1], "")
    with pytest.raises(Invalid):
        run.validate(bank, data, _processor(), seq)


@pytest.mark.parametrize("change", ["missing_audio", "prefix", "score", "winner"])
def test_invalid_structure_aborts_instead_of_recording_an_empty_hypothesis(change):
    reader = _reader([GOOD, GOOD], change)
    with pytest.raises(Invalid):
        run.tape.collect(_bank(), reader)
    assert reader.model.generate.call_count == int(change != "missing_audio")
    reader.processor.tokenizer.batch_decode.assert_not_called()


def _publications():
    cases = {c["id"]: _case(c) for c in ba15.grid()}
    off, room, negated = ("blind-40-000-0", "blind-40-006-0", "blind-40-012-0")
    slots = dict(current={off: 0, room: 1, negated: 2}, observe={off: 0}, veto={})
    runs, tables = {}, {}
    for arm, selected in slots.items():
        runs[arm], tables[arm] = _stream(
            cases, {k: ("" if k == off else None, None) for k in selected}
        )
    sizes = {row["samples"] for col in tables.values() for row in col}
    (size,) = sizes
    bank = _bank(3, size)
    bank.batch = (cases, runs, tables)
    bank.slots = slots
    return bank


def test_seq_run_verifies_by_redecoding_and_preserves_the_forward_result(
    tmp_path, monkeypatch
):
    root = tmp_path.resolve()
    root.chmod(0o700)
    assets = root / "assets" / "gb52"
    bank = _publications()
    reader = _reader([GOOD, TRUNCATED, (EOS,), (3, EOS), (2, EOS), GOOD])
    _elapsed(monkeypatch)
    monkeypatch.setattr(inputs, "inventory", Mock(return_value=bank))
    monkeypatch.setattr(inputs, "source", Mock(return_value=dict(synthetic=seq.PLAN)))
    monkeypatch.setattr(seq.cpu, "check_environment", Mock())
    monkeypatch.setattr(seq.cpu, "files", Mock(return_value="fixture"))
    monkeypatch.setattr(seq, "Reader", Mock(return_value=reader))
    monkeypatch.setattr(seq, "processor", Mock(return_value=_processor()))
    folder = root / LABEL
    pin = run.execute(root, LABEL, seq=True)
    body, raw = run.read(root, folder, pin)
    report = run.stage.record(body, "report")
    data = run.stage.record(raw, "rows")
    assert report["schema"] == "nexa-seq-paired-readings-v1"
    assert report["config"]["model"] == "ibm-granite/granite-speech-5.0-2b"
    assert report["source"] == dict(synthetic=seq.PLAN)
    assert report["synthetic_only"] is True
    assert report["independent_validation"] is False
    assert report["physical_actions_measured"] is False
    assert report["production_authorized_by_report"] is False
    assert report["divergent"] == dict(status=1, tokens=2, text=2)
    assert report["costs"]["forward"]["errors"] == 1
    assert report["costs"]["forward"]["empty"] == 2
    assert report["costs"]["reverse"]["errors"] == 0
    assert report["blockers"] == sorted(
        [
            "different_passes",
            "inference_error",
            "lost_request",
            "new_control_exposure",
            "no_gain_requests",
            "prior",
        ]
    )
    first = report["primary"]
    assert first["schema"] == "nexa-synthetic-granite-seq-score-v1"
    assert (
        sha(encode(first))
        == report["comparisons"]["forward"]
        != report["comparisons"]["reverse"]
    )
    assert first["distinct_intervals"] == 3
    current = first["arms"]["current"]
    assert "ctc" not in current["requests"]
    assert current["off_literal"]["seq"]["delivered"]["exact"] == 1
    assert current["room_off"]["seq"]["delivered"]["exact"] == 0
    assert current["room_off"]["paired"]["delivered"]["exact"]["lost"] == 1
    assert first["arms"]["observe"]["off_literal"]["seq"]["delivered"]["exact"] == 1
    assert [(r["index"], r["status"]) for r in data["records"]] == [
        (0, "ok"),
        (1, "error"),
        (2, "ok"),
        (2, "ok"),
        (1, "ok"),
        (0, "ok"),
    ]
    assert data["records"][2]["tokens"] == [EOS]
    assert data["records"][1]["tokens"] == []
    seq.processor.assert_not_called()

    io = SimpleNamespace(umask=Mock(), write=Mock(return_value=65), close=Mock())
    monkeypatch.setattr(cli, "os", io)
    monkeypatch.setattr(
        cli, "resource", SimpleNamespace(RLIMIT_CORE=0, setrlimit=Mock())
    )
    monkeypatch.setattr(
        sys, "argv", ["granite", str(root), LABEL, "--seq", "--verify", pin]
    )
    assert cli.main(42) == 0
    io.write.assert_called_once_with(42, (pin + "\n").encode())
    io.close.assert_called_once_with(42)
    assert run.read(root, folder, pin) == (body, raw)
    assert inputs.source.call_args_list == [call(seq=seq)] * 4
    assert seq.cpu.files.call_args_list == [call(assets, seq.WEIGHTS)] * 4
    seq.Reader.assert_called_once_with(assets)
    seq.processor.assert_called_once_with(assets)
    assert seq.processor.return_value.tokenizer.batch_decode.call_count == 5
    assert reader.model.generate.call_count == 6

    # A valid file seal cannot move the result into the CTC schema.
    forged = encode(report | dict(schema="nexa-ctc-paired-readings-v1"))
    (folder / run.REPORT).write_bytes(forged)
    assert run.read(root, folder, sha(forged)) == (forged, raw)
    with pytest.raises(Invalid):
        run.execute(root, LABEL, sha(forged), seq=True)
    assert reader.model.generate.call_count == 6


@pytest.mark.parametrize(
    "seq_mode,label",
    [
        (False, LABEL),
        (True, "gr5-synthetic"),
        (True, "gb52-run.1"),
        (True, "gb52-"),
        (True, "gb52-" + "x" * 25),
    ],
)
@pytest.mark.parametrize("verify", [None, "a" * 64])
def test_cross_namespace_labels_fail_before_any_inputs(
    tmp_path, monkeypatch, seq_mode, label, verify
):
    source = Mock(side_effect=AssertionError("unexpected source access"))
    monkeypatch.setattr(inputs, "source", source)
    with pytest.raises(Invalid):
        run.execute(tmp_path.resolve(), label, verify, seq=seq_mode)
    source.assert_not_called()
