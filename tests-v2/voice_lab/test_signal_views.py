"""Pruebas con PCM sintético y dobles del worker, sin modelos ni dispositivos."""

import hashlib
import json
import math
import os

import experiment as exp
import measure
import nbest
import pytest
import recognize
import signal_views as sv
import test_nbest
import test_rate_views as fixtures

np = pytest.importorskip("numpy")
cli = fixtures.cli
native_source = fixtures.native_source
control_bank = fixtures.control_bank
h90 = fixtures.h90
plain_controls = fixtures.plain_controls


def pcm(values):
    return np.asarray(values, dtype="f4") / 32768.0


@pytest.mark.parametrize("profile", sv.PROFILES)
@pytest.mark.parametrize("length", [1, 2, 79, 1280, 79999])
def test_both_endpoints_survive_and_every_sample_matches_a_scalar_reference(
    profile, length
):
    x = np.random.default_rng(880).integers(-32768, 32768, size=length)
    x[0], x[-1] = -32768, 32767
    original = pcm(x)
    original.flags.writeable = False
    changed, gain = sv.transform(original, profile)
    # Equivalent form from the bilinear transform, independent of runner constants.
    k = math.tan(math.pi / 160)
    expected = []
    previous = state = 0
    for sample in x.tolist():
        state = ((sample - previous) + (1 - k) * state) / (1 + k)
        previous = sample
        expected.append(state if profile == "hp100" else sample)
    g = min(4, 24576 / max(map(abs, expected)))
    assert gain == pytest.approx(g)
    assert changed.shape == (length,) and changed.dtype == np.float32
    assert np.array_equal(changed, pcm([round(g * v) for v in expected]))
    assert np.array_equal(original, pcm(x))
    assert not np.shares_memory(original, changed)
    levels = sv.levels(changed, gain)
    assert levels["peak_pcm16"] == 24576 and not levels["rail_samples"]
    assert levels["samples"] == length


def test_true_rails_nonclipping_rounding_and_silent_gain():
    original = pcm([-32768, -32767, 32766, 32767])
    stats = sv.levels(original, 1)
    assert stats["rail_samples"] == 2 and stats["peak_pcm16"] == 32768
    assert (
        stats["pcm16le_sha256"]
        == hashlib.sha256(bytes.fromhex("00800180fe7fff7f")).hexdigest()
    )
    changed, gain = sv.transform(pcm([16384, 1, 3, -1, -3]), "peak")
    assert gain == 1.5
    assert np.array_equal(changed, pcm([24576, 2, 4, -2, -4]))
    for profile in sv.PROFILES:
        changed, gain = sv.transform(pcm([0, 0, 0]), profile)
        assert gain == 1 and changed.tobytes() == bytes(12)
        near_silent, gain = sv.transform(pcm([1, 0, 0]), profile)
        assert gain == 4 and near_silent[0] == 4 / 32768
        for index in (0, -1):
            impulse = np.zeros(513, dtype="f4")
            impulse[index] = 0.125
            output, _ = sv.transform(impulse, profile)
            assert np.flatnonzero(output)[0] == index % len(output)


@pytest.mark.parametrize("hz", [10, 100, 2000])
def test_causal_response_at_low_cutoff_and_speech_band(hz):
    x = pcm(np.rint(1000 * np.sin(2 * np.pi * hz * np.arange(32000) / 16000)))
    z, gain = sv.transform(x, "hp100")
    assert gain == 4
    measured = np.sqrt(np.mean(z[16000:] ** 2) / np.mean(x[16000:] ** 2)) / gain
    expected = 1 / math.sqrt(
        1 + (math.tan(math.pi / 160) / math.tan(math.pi * hz / 16000)) ** 2
    )
    assert measured == pytest.approx(expected, abs=0.0001)


def test_pressure_does_not_leak_state_or_insert_delayed_samples():
    x = pcm(np.random.default_rng(66).integers(-32768, 32768, size=30 * 16000))
    first = {}
    for _ in range(3):
        for k in reversed(sv.PROFILES):
            y, gain = sv.transform(x, k)
            stats = sv.levels(y, gain)
            assert stats == first.setdefault(k, stats)
            assert stats["samples"] == len(x) and not stats["rail_samples"]
            zero, reset_gain = sv.transform(pcm([0]), k)
            assert reset_gain == 1 and zero.tolist() == [0]
    assert first["peak"]["pcm16le_sha256"] != first["hp100"]["pcm16le_sha256"]


@pytest.mark.parametrize(
    "bad",
    [
        None,
        np.zeros(1, dtype="f8"),
        np.ones(1, dtype="i2"),
        pcm([]),
        pcm([[1]]),
        pcm([1.5]),
        pcm([32768]),
        pcm([-32769]),
        pcm([math.nan]),
        pcm([math.inf]),
    ],
)
def test_never_rescales_invalid_or_unregistered_input(bad):
    for k in sv.PROFILES:
        with pytest.raises(exp.Invalid):
            sv.infer(bad, k, lambda _: pytest.fail("invalid PCM reached ASR"))
    with pytest.raises(exp.Invalid, match="unknown_profile"):
        sv.transform(pcm([1]), "slow")


def invoke(s, status=0, pin=None):
    mode, path = (
        ("--native", s.native) if hasattr(s, "native") else ("--plain", s.archive)
    )
    args = [s.bank, s.assets, s.out, mode, path, pin or exp.digest(path)]
    before = os.environ.copy()
    code = sv.main(list(map(str, args)))
    assert before == os.environ
    report = exp.read_json(s.out / "run.json")
    assert code == status, report
    return report


def test_h90_neutral_is_verbatim_and_only_two_full_length_new_decodes(h90):
    s = h90
    run = invoke(s)
    original = exp.read_json(s.native.with_name("reads.jsonl"))
    path = s.out / "views.jsonl"
    row = exp.read_json(path)
    assert run["state"] == "complete" and run["stage"] == "done"
    assert run["scope"] == "synthetic_recognition_only"
    assert not run["production_authorized_by_report"]
    assert run["rows"] == 1 and s.decodes == [12800, 12800]
    assert row["input"]["original_row_sha256"] == nbest.fingerprint(original)
    assert row["input"]["end"] - row["input"]["start"] == 12800
    assert row["views"]["neutral"] == {
        "read": original["reads"][0],
        "latency_ms": original["latency_ms"],
        "cpu_ms": original["cpu_ms"],
    }
    assert (
        row["input"]["pcm_f32le_sha256"]
        == row["signals"]["neutral"]["pcm_f32le_sha256"]
    )
    assert row["protocol_sha256"] == nbest.fingerprint(run["protocol"])
    assert row.pop("row_sha256") == nbest.fingerprint(row)
    assert run["views_sha256"] == exp.digest(path)
    assert set(row["views"]) == set(run["result"]["asr"]) == set(sv.VIEWS)
    assert row["ballot"]["name_votes"] == 3
    for k in sv.VIEWS:
        assert run["signals"][k]["samples"] == 12800
        assert run["signals"][k]["rail_samples"] == 0
        assert run["timing"][k]["latency_ms"]["n"] == 1
        assert run["result"]["asr"][k]["wer_pct"] == 0
    assert run["timing"]["neutral"]["latency_ms"]["p50"] == original["latency_ms"]
    assert run["timing"]["additional_serial_ms"]["n"] == 1
    assert run["result"]["paired"]["requests"]["hp100_vs_peak"]["equal_errors"] == 1
    assert run["result"]["paired"]["unnamed"]["wer_pct"]["peak"] is None
    assert s.out.stat().st_mode & 0o777 == 0o700
    assert {f.name for f in s.out.iterdir()} == {"run.json", "views.jsonl"}
    assert all(f.stat().st_mode & 0o777 == 0o600 for f in s.out.iterdir())
    invoke(s, 2)
    assert s.decodes == [12800, 12800]


def test_plain_alternates_profiles_and_keeps_missing_prefixes_out_of_intact_rates(
    plain_controls,
):
    s = plain_controls
    run = invoke(s)
    rows = list(map(json.loads, (s.out / "views.jsonl").read_text().splitlines()))
    original = list(map(json.loads, s.reads.read_text().splitlines()))
    assert run["rows"] == 44 and len(s.calls) == 88
    for i, (r, prior) in enumerate(zip(rows, original, strict=True)):
        assert r["input"]["original_row_sha256"] == nbest.fingerprint(prior)
        assert r["views"]["neutral"]["read"] == prior["read"]
        assert r["signals"]["neutral"]["pcm16le_sha256"] == prior["pcm16_sha256"]
        assert r["order"] == (["hp100", "peak"] if i % 2 else ["peak", "hp100"])
        assert s.calls[2 * i : 2 * i + 2] == [prior["samples"]] * 2
        assert not r["input"]["reference"]["request"]
    result = run["result"]
    assert result["groups"]["negation_removed"]["cases"] == 3
    assert "exact_text" not in result["groups"]["quote_partial"]
    assert result["groups"]["rival_whole"]["cases"] == 9
    assert result["paired"]["intact"]["cases"] == 22
    assert result["paired"]["intact_noninitial"]["cases"] == 21
    assert result["names"]["neutral"]["intact_false_initial_name"] == measure.rate(
        21, 21
    )
    for k in sv.PROFILES:
        assert result["names"][k]["intact_false_initial_name"] == measure.rate(0, 21)
        assert (
            result["paired"]["intact_noninitial"][k + "_vs_neutral"]["name"]["lost"]
            == 21
        )
        assert (
            result["paired"]["intact"][k + "_vs_neutral"]["lost_all_negatives"]["lost"]
            == 6
        )


@pytest.mark.parametrize(
    "fault",
    ["pin", "capture", "wave", "reads", "model", "gpu", "runner", "config", "detector"],
)
def test_native_rejects_unpaired_evidence_before_decode(h90, monkeypatch, fault):
    s = h90
    prior = exp.read_json(s.native)
    if fault in ("reads", "capture"):
        s.native.with_name(fault + ".jsonl").write_bytes(b"changed")
    elif fault == "wave":
        next(s.bank.glob("*.wav")).write_bytes(b"changed")
    elif fault == "model":
        (s.assets / "models" / nbest.MODEL / "model.bin").write_bytes(b"changed")
    elif fault == "gpu":
        monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "1")
    elif fault == "runner":
        prior["source"]["runners"][nbest.WORKER] = "f" * 64
    elif fault == "config":
        prior["decoder"]["beam"] = 1
    elif fault == "detector":
        prior["models"]["probe"]["sha256"] = "f" * 64
    s.native.write_text(json.dumps(prior))
    run = invoke(s, 2, "0" * 64 if fault == "pin" else None)
    assert run["state"] == "error" and "result" not in run and not s.decodes


@pytest.mark.parametrize(
    "fault", ["wrong_profile", "options", "reordered", "repeated", "pcm", "wave"]
)
def test_controls_reject_mixed_or_corrupted_reference(plain_controls, fault):
    s = plain_controls
    prior = exp.read_json(s.archive)
    records = list(map(json.loads, s.reads.read_text().splitlines()))
    if fault == "wrong_profile":
        prior["profile"] = "hints"
    elif fault == "options":
        prior["options"]["vad"] = True
    elif fault == "reordered":
        records.reverse()
    elif fault == "repeated":
        records[1] = records[0]
    elif fault == "pcm":
        records[0]["pcm16_sha256"] = "0" * 64
    elif fault == "wave":
        next(s.bank.glob("*.wav")).write_bytes(b"changed")
    s.reads.write_text("".join(json.dumps(r) + "\n" for r in records))
    prior["reads_sha256"] = exp.digest(s.reads)
    s.archive.write_text(json.dumps(prior))
    run = invoke(s, 2)
    assert run["state"] == "error" and "result" not in run and not s.calls


def test_changed_weights_while_running_invalidate_results(h90):
    def mutate():
        (h90.assets / "models" / nbest.MODEL / "model.bin").write_bytes(b"changed")

    h90.mutation = mutate
    run = invoke(h90, 2)
    assert run["error"] == "changed_during_run"
    assert "result" not in run and len(h90.decodes) == 2


@pytest.mark.parametrize("fault", ["changed", "omitted", "repeated"])
def test_unpaired_output_can_never_complete(h90, monkeypatch, fault):
    digest = exp.digest

    def alter(path):
        if path.name == "views.jsonl":
            if fault == "changed":
                row = exp.read_json(path)
                row.pop("row_sha256")
                row["views"]["neutral"]["latency_ms"] += 1
                row["row_sha256"] = nbest.fingerprint(row)
                path.write_text(json.dumps(row) + "\n")
            else:
                path.write_text(path.read_text() * (2 if fault == "repeated" else 0))
        return digest(path)

    monkeypatch.setattr(exp, "digest", alter)
    run = invoke(h90, 2)
    assert run["stage"] == "verify" and "result" not in run
    if fault == "changed":
        assert run["error"] == "unpaired_output"


def test_no_decoder_mutation_or_invalid_read_can_be_reported():
    def change(samples):
        samples[0] = 0.0
        return test_nbest.transcript()

    with pytest.raises(exp.Invalid, match="decoder_changed_pcm"):
        sv.infer(pcm([2, 1, -9]), "peak", change)
    with pytest.raises(exp.Invalid, match="invalid_read"):
        sv.infer(
            pcm([2, 1, -9]),
            "hp100",
            lambda _: test_nbest.transcript() | {"avg_logprob": math.nan},
        )


def test_signed_deltas_opposite_switch_and_new_false_name_do_not_cancel():
    def example(key, clip, ref, first, peak, hp100):
        x = pcm([1, 2, 3])
        data = {
            "id": key,
            "clip": clip,
            "sha256": "fixture",
            "samples": len(x),
            "pcm_f32le_sha256": recognize.pcm_digest(x),
            "reference": ref,
            "neutral": {
                "read": test_nbest.transcript(first),
                "latency_ms": 120,
                "cpu_ms": 10,
            },
        }
        pending = iter((peak, hp100))
        return sv.evaluate(
            data, x, lambda _: test_nbest.transcript(next(pending)), "fixture", 0
        )

    off, on = "Nexa apagá", "Nexa prendé"
    request = {"text": off, "request": True, "named": True, "leading_speech_cut": False}
    negative = request | {"text": "No Nexa apagá", "request": False, "named": False}
    rows = [
        example("a", 0, request, off, on, off),
        example("b", 0, request, on, off, on),
        example("b", 1, request, off, off, off),
        example("c", 0, negative, negative["text"], on, negative["text"]),
    ]
    cases = dict.fromkeys(("a", "b", "missing"), request | {"sha256": "fixture"})
    result = sv.score(rows, cases | {"c": negative | {"sha256": "fixture"}})
    assert result["requests"]["cases"] == 2
    assert result["requests_not_delivered"] == result["extra_clips"]["cases"] == 1
    assert result["asr"]["peak"]["wer_pct"] == 25
    assert result["asr"]["peak"]["wer_including_misses_pct"] == 50
    pair = result["paired"]["requests"]["hp100_vs_peak"]
    assert pair["fewer_errors"] == pair["more_errors"] == 1
    assert pair["equal_errors"] == pair["delta_errors"] == 0
    assert pair["exact_text"]["lost"] == pair["exact_text"]["gained"] == 1
    assert pair["opposite_polarity"]["lost"] == pair["opposite_polarity"]["gained"] == 1
    false = result["paired"]["unnamed"]["peak_vs_neutral"]
    assert false["name"]["gained"] == false["lost_all_negatives"]["gained"] == 1
    assert false["opposite_polarity"]["gained"] == 1
    rows[0]["views"]["peak"]["latency_ms"] = 95
    assert (
        sv.diagnostics(rows[:1])["timing"]["peak_vs_neutral"]["latency_ms"]["p50"]
        == -25
    )
