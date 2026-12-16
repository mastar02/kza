"""Synthetic EA2-R2 inputs only, no model or GPU required."""

from copy import deepcopy

import numpy as np
import pytest

import boundary_reads as br
from experiment import Invalid
from fresh_bank import to_wave
from hybrid_run import sha


def synth():
    pcm = np.tile(np.array([-32768, 16384, 0, 1], dtype="<i2"), 17920)
    data = to_wave(pcm.tobytes())
    case = dict(id="tune-ea2-0000", samples=len(pcm), sha256=sha(data))
    dig = sha((pcm[28160:].astype("<f4") / 32768).tobytes())
    row = dict(
        **case,
        pulse_end=48640,
        clip=dict(start=28160, end=71680, cut=False, tail="quiet", pcm=dig),
    )
    return case, data, row


@pytest.fixture
def calls(monkeypatch):
    calls = []

    def invoke(model, slot, pcm, cell):
        assert cell == "000"
        calls.append(pcm.copy())
        return dict(
            text="señal", no_speech_prob=0.15, compression_ratio=1.2, avg_logprob=-0.4
        ), dict(cpu_ms=3.0, worker_ms=4, wall_ms=5.0)

    monkeypatch.setattr(br.fa, "_invoke", invoke)
    return calls


def infer(x):
    return br.decode(None, None, x)


def test_distinct_tail_shares_exact_audio_not_decision(calls):
    case, data, a = synth()
    b = deepcopy(a)
    b["clip"]["tail"] = "continued"
    rows = br.matrix(case, data, dict(a=a, b=b), infer)
    assert len(calls) == 2
    assert rows["a"]["rms"] == float(np.float32(((1 + 0.25 + 1 / 32768**2) / 4) ** 0.5))
    assert rows["a"]["score"] == float(np.float32(0.95))
    assert rows["a"]["solo"] is True
    assert rows["a"]["samples"] == 43520
    assert rows["a"]["command_tail"] == "quiet"
    assert rows["b"] == dict(rows["a"], command_tail="continued")
    assert (calls[1][:5120] == 0).all() and np.array_equal(calls[1][5120:], calls[0])
    assert sha(calls[0]) == a["clip"]["pcm"]


def test_changed_audio_not_shared(calls):
    case, data, a = synth()
    c = deepcopy(a)
    c["clip"]["end"] -= 1280
    pcm = np.frombuffer(data, dtype="<i2", offset=44)[28160:-1280].astype("<f4") / 32768
    c["clip"]["pcm"] = sha(pcm)
    rows = br.matrix(case, data, dict(a=a, c=c), infer)
    assert len(calls) == 4 and rows["a"]["samples"] == rows["c"]["samples"] + 1280


def test_no_inference_for_missing_deliveries_and_no_shared_mutable_results(calls):
    case, data, a = synth()
    missing = dict(a, clip=None)
    assert br.matrix(case, data, {"c": missing}, infer) == {} and not calls
    rows = br.matrix(case, data, dict(a=a, b=a, c=missing), infer)
    assert rows.keys() == {"a", "b"} and len(calls) == 2
    rows["a"]["reads"][0]["text"] = "cambio"
    assert rows["b"]["reads"][0]["text"] == "señal"


@pytest.mark.parametrize("key", ["id", "sha256", "pulse_end", "prefix", "pcm"])
def test_invalid_delivery_rejected_before_asr(key, calls):
    case, data, row = synth()
    if key == "prefix":
        row["clip"]["start"] -= 1280
    elif key == "pcm":
        row["clip"]["pcm"] = "1" * 64
    else:
        row[key] = None
    with pytest.raises(Invalid):
        br.matrix(case, data, {"a": synth()[2], "b": row}, infer)
    assert not calls


def test_inference_may_not_change_samples(calls):
    def mutate(x):
        x[0] = 0.0
        return infer(x)

    case, data, row = synth()
    with pytest.raises(Invalid, match="ea2_mutation"):
        br.matrix(case, data, {"a": row}, mutate)


def test_error_does_not_dump_reads(monkeypatch, capsys):
    def fail(*args):
        raise Invalid("sensitive words")

    monkeypatch.setattr(br, "run", fail)
    assert br.main(["x", "y", "--arm", "a", "b", "c", "d"]) == 2
    assert capsys.readouterr().out == "invalid\n"
