"""Synthetic marker audio and archived fixtures. No GPU, services or new WAVs."""

import copy
import hashlib
import json
import math
import os

import experiment as exp
import nbest
import pytest
import rate_views as rate
import test_nbest
import test_rate_views as fixtures
import time_origin as origin
import time_origin_compare as audit
import time_origin_score as score

np = pytest.importorskip("numpy")
cli = fixtures.cli
native_source = fixtures.native_source
control_bank = fixtures.control_bank
h90 = fixtures.h90
plain_controls = fixtures.plain_controls


def pcm(values):
    return np.asarray(values, dtype="<f4") / 32768


@pytest.mark.parametrize("key,n", [("pad5", 80), ("pad250", 4000)])
@pytest.mark.parametrize("length", [1, 2, 79, 80, 1279, 1280, 476000])
def test_no_change_in_content_or_endpoints(key, n, length):
    units = np.random.default_rng(772).integers(-32768, 32768, size=length)
    units[0], units[-1] = -32768, 32767
    samples = pcm(units)
    samples.flags.writeable = False
    expected = samples.tobytes()
    seen = []

    def decoder(audio):
        assert audio.dtype == np.float32 and not np.shares_memory(audio, samples)
        seen.append(audio.tobytes())
        return test_nbest.transcript()

    reading = origin.infer(samples, key, decoder)
    assert seen == [bytes(n * 4) + expected]
    assert samples.tobytes() == expected and len(samples) == length
    assert reading["pcm_f32le_sha256"] == hashlib.sha256(seen[0]).hexdigest()
    assert reading["suffix_f32le_sha256"] == hashlib.sha256(expected).hexdigest()
    assert reading["samples"] == n + length and reading["prefix_samples"] == n


@pytest.mark.parametrize(
    "bad",
    [
        None,
        pcm([]),
        pcm([[0]]),
        pcm([0.75]),
        np.zeros(2, dtype="f8"),
        np.zeros(476001, dtype="f4"),
        pcm([math.nan]),
        pcm([math.inf]),
        pcm([32768]),
        pcm([-32769]),
    ],
)
def test_no_downmix_sanitizing_or_truncation(bad):
    for key in score.PADS:
        with pytest.raises(exp.Invalid):
            origin.infer(bad, key, lambda _: pytest.fail("invalid PCM reached decoder"))


def test_unknown_prefix_or_mutating_runner_fails():
    x = pcm([-32768, 0, 32767])
    with pytest.raises(exp.Invalid, match="unknown_prefix"):
        origin.transform(x, "pad320")
    altered = origin.transform(x, "pad5")
    altered[0] = -0.0
    with pytest.raises(exp.Invalid, match="changed_content"):
        origin.evidence(x, altered, "pad5")

    def mutate(samples):
        samples[-1] = 0.0
        return test_nbest.transcript()

    with pytest.raises(exp.Invalid, match="decoder_changed_pcm"):
        origin.infer(x, "pad250", mutate)
    with pytest.raises(exp.Invalid, match="invalid_read"):
        origin.infer(
            x, "pad5", lambda _: test_nbest.transcript() | dict(avg_logprob=math.nan)
        )


def row(expected, neutral, short, long, *, request=True, ref=None, clip=0, id_="one"):
    if ref is None:
        ref = dict(
            text=expected,
            request=request,
            named=expected.startswith("Nexa,"),
            leading_speech_cut=False,
        )
    views = {
        k: dict(read=test_nbest.transcript(text), cpu_ms=1, latency_ms=10)
        for k, text in zip(score.VIEWS, (neutral, short, long), strict=True)
    }
    return dict(
        input=dict(id=id_, sha256="a" * 64, clip=clip, reference=ref),
        views=views,
        ballot=score.ballot(ref, views),
    )


def test_no_splicing_or_aliases_even_with_agreement_on_separate_properties():
    expected = "Nexa, apagá la luz"
    r = row(expected, expected, "Nexa, la luz", "Nexo, apagá la luz")
    vote = r["ballot"]["flags"][score.VOTE]
    assert vote["name"] and vote["exact_verb"]
    assert not vote["name_and_exact_verb"] and not vote["exact_text"]
    assert not score.agreement(r["views"])
    assert "lost_name_and_exact_verb" in score.vetoes(r, score.VOTE)
    p = row(expected, "apagá la luz", "¡NEXA! APAGA LA LUZ", expected)
    assert p["ballot"]["flags"]["neutral"]["missing_only_first"]
    assert p["ballot"]["flags"][score.VOTE]["exact_text"]
    assert p["ballot"]["flags"]["neutral"]["first_body"]
    assert not p["ballot"]["flags"]["neutral"]["first_token"]
    assert not score.agreement(row(expected, "", "", "")["views"])


def test_switch_identity_polarity_and_repetitions_are_different():
    phrase = "Nexa, apagá el escritorio"
    r = row(
        phrase, phrase, "Nexa, apagame el escritorio", "Nexa, apagá apagá el escritorio"
    )
    assert r["ballot"]["flags"][score.VOTE]["same_polarity"]
    assert not r["ballot"]["flags"][score.VOTE]["exact_verb"]
    assert "lost_exact_verb" in score.vetoes(r, score.VOTE)
    r = row(phrase, phrase, "Nexa, encendé el escritorio", "Nexa prendé y apagá")
    assert {"new_opposite_polarity", "new_opposite_neutral"} <= set(
        score.vetoes(r, "pad5")
    )
    assert "new_both_directions" in score.vetoes(r, "pad250")
    r = row(
        "Nexa, prendé o apagá",
        "Nexa, prendé o apagá",
        "Nexa, apagá",
        "Nexa prendé",
        request=False,
    )
    assert "new_collapsed_switch_choice" in score.vetoes(r, score.VOTE)


def test_negation_position_and_repetition_and_verbal_correction():
    expected = "No, no dije Nexa, apaga"
    r = row(expected, expected, "Nexa, apaga", "Nexa no, no apaga", request=False)
    assert {
        "new_false_name",
        "new_lost_all_negatives",
        "new_unnegated_switch_control",
        "lost_negative_sequence",
        "lost_negative_before_name",
    } <= set(score.vetoes(r, "pad5"))
    assert {"new_false_name", "lost_negative_before_name"} == set(
        score.vetoes(r, "pad250")
    )
    assert not r["ballot"]["flags"][score.VOTE]["negative_before_name"]
    assert r["ballot"]["flags"][score.VOTE]["negative_sequence"]
    words = "Nexa, apagá el escritorio, perdón, cancelá"
    r = row(words, words, "Nexa, apagá el escritorio", words, request=False)
    assert score.vetoes(r, "pad5") == ["lost_correction_sequence"]


def test_removed_context_can_only_show_an_exposure():
    ref = rate.control_labels(
        dict(
            id="controls-0-0-lead-1-partial", view="partial", group="negation", ending=0
        )
    )
    r = row(None, "prendé la luz", "Nexa, prendé la luz", "Nexa prendé la luz", ref=ref)
    risks = score.vetoes(r, score.VOTE)
    assert "new_name_damaged" in risks and "new_false_name" not in risks
    assert "exact_text" not in r["ballot"]["flags"][score.VOTE]
    assert r["ballot"]["flags"][score.VOTE]["exact_verb"]


def test_total_and_received_wer_consensus_and_per_case_regressions():
    expected = "Nexa, apagá la luz"
    a = row(expected, "Nexo, apagá la luz", expected, expected)
    b = row(expected, expected, "Nexa apaga", "Nexa luz", id_="two")
    extra = row(expected, expected, "Nexa prendé", "Nexa prendé", clip=1)
    cases = dict.fromkeys(
        ("one", "two", "missed"), a["input"]["reference"] | {"sha256": "a" * 64}
    )
    result = score.score([a, b, extra], cases)
    assert result["requests"]["cases"] == 2 and result["requests_not_delivered"] == 1
    assert result["request_direction"]["off"]["exact_text"]["pad5"] == dict(
        hits=1, gained=1, lost=1
    )
    assert result["extra_clips"]["cases"] == 1
    assert result["criterion"]["two_of_three"]["blocked_rows"] == 2
    assert result["criterion"]["pad5"]["gained_exact"] == 1
    assert result["consensus_wer"]["abstained"] == 1
    assert result["consensus_wer"]["wer_pct"] == 50
    assert result["consensus_wer"]["wer_including_misses_pct"] == 66.67
    assert result["asr"]["pad250"]["exact_request_all"]["n"] == 3
    assert "slow" not in json.dumps(result) and "fast" not in json.dumps(result)


def invoke(s, status=0, pin=None):
    mode, path = (
        ("--native", s.native) if hasattr(s, "native") else ("--plain", s.archive)
    )
    args = [s.bank, s.assets, s.out, mode, path, pin or exp.digest(path)]
    before = os.environ.copy()
    returned = origin.main(list(map(str, args)))
    assert before == os.environ
    report = exp.read_json(s.out / "run.json")
    assert returned == status, report
    return report


def test_h90_same_neutral_read_two_new_transcripts_and_private_files(h90):
    s = h90
    run = invoke(s)
    assert s.decodes == [12880, 16800]
    assert run["state"] == "complete" and not run["production_authorized_by_report"]
    assert run["protocol"]["recipe"]["prefix_samples"] == {"pad5": 80, "pad250": 4000}
    original = exp.read_json(s.native.with_name("reads.jsonl"))
    path = s.out / "views.jsonl"
    item = exp.read_json(path)
    assert item.pop("row_sha256") == nbest.fingerprint(item)
    assert item["input"]["original_row_sha256"] == nbest.fingerprint(original)
    assert item["views"]["neutral"] == dict(
        read=original["reads"][0],
        cpu_ms=original["cpu_ms"],
        latency_ms=original["latency_ms"],
    )
    assert item["order"] == ["pad5", "pad250"]
    assert run["views_sha256"] == exp.digest(path)
    assert run["timing"]["additional_serial_ms"]["n"] == 1
    assert (
        run["timing"]["archived_neutral"]["latency_ms"]["p50"] == original["latency_ms"]
    )
    assert run["result"]["asr"]["pad250"]["wer_pct"] == 0
    assert s.out.stat().st_mode & 0o777 == 0o700
    assert {p.name for p in s.out.iterdir()} == {"run.json", "views.jsonl"}
    assert all(p.stat().st_mode & 0o777 == 0o600 for p in s.out.iterdir())
    assert test_nbest.PHRASE not in json.dumps(run, ensure_ascii=False)
    invoke(s, 2)
    assert len(s.decodes) == 2


def test_plain_controls_are_paired_in_order_and_separate_partial_denominators(
    plain_controls,
):
    s = plain_controls
    run = invoke(s)
    assert run["rows"] == 44 and len(s.calls) == 88
    before = [json.loads(item) for item in s.reads.read_text().splitlines()]
    after = [
        json.loads(item) for item in (s.out / "views.jsonl").read_text().splitlines()
    ]
    for i, (original, current) in enumerate(zip(before, after, strict=True)):
        assert current["input"]["original_row_sha256"] == nbest.fingerprint(original)
        assert current["views"]["neutral"]["read"] == original["read"]
        assert current["order"] == (["pad250", "pad5"] if i % 2 else ["pad5", "pad250"])
        assert s.calls[2 * i : 2 * i + 2] == [
            original["samples"] + score.PADS[k] for k in current["order"]
        ]
    result = run["result"]
    assert result["intact_noninitial"]["cases"] == 21
    assert result["damaged"]["cases"] == 22 and "exact_text" not in result["damaged"]
    assert result["intact_positive"]["cases"] == 1
    assert result["groups"]["negation_partial"]["cases"] == 3
    assert result["names"]["two_of_three"]["intact_false_initial_name"]["hits"] == 0
    assert result["criterion"]["pad5"]["reasons"]["lost_positive_name"] == 1


@pytest.mark.parametrize(
    "fault",
    [
        "pin",
        "capture",
        "reads",
        "source",
        "assets",
        "weights_during",
        "leading_context",
        "prior_detector",
        "gpu",
        "blind",
    ],
)
def test_no_replay_of_unbound_h90(h90, monkeypatch, fault):
    s = h90
    run = exp.read_json(s.native)
    if fault in ("capture", "reads"):
        s.native.with_name(fault + ".jsonl").write_bytes(b"changed")
    if fault == "source":
        run["source"]["runners"][nbest.WORKER] = "0" * 64
    if fault == "leading_context":
        run["decoder"]["hints"] = True
    if fault == "prior_detector":
        run["capture"]["probe_min"] = 0.89
    if fault in ("assets", "weights_during"):

        def change():
            (s.assets / "models" / nbest.MODEL / "model.bin").write_bytes(b"changed")

        if fault == "assets":
            change()
        else:
            s.mutation = change
    if fault == "gpu":
        monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "1")
    if fault == "blind":
        new = s.bank.with_name("blind")
        s.bank.rename(new)
        s.bank = new
    s.native.write_text(json.dumps(run))
    report = invoke(s, 2, "0" * 64 if fault == "pin" else None)
    assert report["state"] == "error" and "result" not in report
    assert len(s.decodes) == (2 if fault == "weights_during" else 0)


@pytest.mark.parametrize(
    "fault", ["unregistered", "non_neutral", "reordered", "wave", "partial"]
)
def test_no_rival_or_context_can_be_silently_replaced(plain_controls, fault):
    s = plain_controls
    run = exp.read_json(s.archive)
    records = [json.loads(line) for line in s.reads.read_text().splitlines()]
    if fault == "unregistered":
        run["manifest_sha256"] = "0" * 64
    elif fault == "non_neutral":
        run["options"]["vocabulary"] = "Nexa"
    elif fault == "reordered":
        records.reverse()
    elif fault == "wave":
        next(s.bank.glob("*.wav")).write_bytes(b"changed")
    else:
        records.pop()
    s.reads.write_text("".join(json.dumps(r) + "\n" for r in records))
    run["reads_sha256"] = exp.digest(s.reads)
    s.archive.write_text(json.dumps(run))
    report = invoke(s, 2)
    assert report["state"] == "error" and "result" not in report and not s.calls


@pytest.mark.parametrize(
    "fault", ["shift", "neutral", "suffix", "original", "order", "ballot", "length"]
)
def test_rewritten_row_with_new_hash_cannot_establish_identity(h90, fault):
    run = invoke(h90)
    path = h90.out / "views.jsonl"
    item = exp.read_json(path)
    item.pop("row_sha256")
    if fault == "shift":
        item["views"]["pad5"]["prefix_samples"] = 81
    elif fault == "neutral":
        item["views"]["neutral"]["cpu_ms"] += 1
    elif fault == "suffix":
        item["views"]["pad250"]["suffix_f32le_sha256"] = "f" * 64
    elif fault == "original":
        item["input"]["original_row_sha256"] = "1" * 64
    elif fault == "order":
        item["order"].reverse()
    elif fault == "ballot":
        item["ballot"]["name_votes"] = 0
    else:
        item["views"]["pad250"]["samples"] -= 1
    item["row_sha256"] = nbest.fingerprint(item)
    path.write_text(json.dumps(item) + "\n")
    run["views_sha256"] = exp.digest(path)
    with pytest.raises(exp.Invalid):
        origin.load_rows(path, run)


def test_external_pin_and_result_recalculation(h90, monkeypatch):
    report = invoke(h90)
    path = h90.out / "run.json"
    monkeypatch.setitem(audit.COUNTS, "tune", 1)
    monkeypatch.setitem(
        audit.REFERENCES, "tune", nbest.fingerprint(report["protocol"]["reference"])
    )
    shared, stats = audit.check_report("tune", path, exp.digest(path))
    assert len(shared) == 64 and stats == report["result"]["criterion"]
    with pytest.raises(exp.Invalid):
        audit.check_report("tune", path, "1" * 64)
    old = copy.deepcopy(report)
    report["result"]["criterion"]["pad250"]["gained_exact"] += 1
    path.write_text(json.dumps(report))
    with pytest.raises(exp.Invalid, match="changed_criterion"):
        audit.check_report("tune", path, exp.digest(path))
    old["protocol"]["recipe"]["prefix_samples"]["pad250"] = 3999
    old["protocol_sha256"] = nbest.fingerprint(old["protocol"])
    path.write_text(json.dumps(old))
    with pytest.raises(exp.Invalid, match="wrong_protocol"):
        audit.check_report("tune", path, exp.digest(path))


def test_controls_report_identity_and_split(plain_controls, monkeypatch):
    report = invoke(plain_controls)
    path = plain_controls.out / "run.json"
    monkeypatch.setitem(audit.COUNTS, "controls", 44)
    monkeypatch.setitem(audit.COUNTS, "guard", 44)
    monkeypatch.setitem(
        audit.REFERENCES, "controls", nbest.fingerprint(report["protocol"]["reference"])
    )
    _, stats = audit.check_report("controls", path, exp.digest(path))
    assert stats == report["result"]["criterion"]
    with pytest.raises(exp.Invalid, match="wrong_split"):
        audit.check_report("guard", path, exp.digest(path))
    for field in ("manifest_sha256", "run_sha256", "reads_sha256", "git"):
        swapped = copy.deepcopy(report)
        ref = swapped["protocol"]["reference"]
        ref[field] = (
            "a" * len(ref[field]) if ref[field][0] != "a" else "b" * len(ref[field])
        )
        swapped["protocol_sha256"] = nbest.fingerprint(swapped["protocol"])
        path.write_text(json.dumps(swapped))
        with pytest.raises(exp.Invalid, match="different_baseline"):
            audit.check_report("controls", path, exp.digest(path))


def test_no_net_gain_can_cancel_a_regression_or_change_method_between_splits(
    monkeypatch, capsys
):
    right = "Nexa, apagá la luz"
    recovered = row(right, "Nexa, la luz", right, right)
    exposure = row(
        "No dije Nexa apagá",
        "no dije Nexa apagá",
        right,
        "no dije Nexa apagá",
        request=False,
    )
    split = {
        "tune": score.criterion([recovered]),
        "holdout": score.criterion([recovered]),
        "guard": score.criterion([exposure]),
        "controls": score.criterion([]),
    }
    assert not audit.compare(split)["pad5"]["merits_further_testing"]
    assert audit.compare(split)["pad250"]["merits_further_testing"]
    assert audit.compare(split)["two_of_three"]["merits_further_testing"]
    loss = row(right, right, "Nexa, luz", "Nexa, la luz")
    split["tune"] = score.criterion([recovered, recovered, loss])
    assert audit.compare(split)["pad250"]["net_exact_gain"]["tune"] == 1
    assert not any(d["merits_further_testing"] for d in audit.compare(split).values())
    split["tune"] = score.criterion([row(right, "Nexa, luz", right, "Nexa, luz")])
    split["holdout"] = score.criterion([row(right, "Nexa, luz", "Nexa, luz", right)])
    split["guard"] = score.criterion([])
    assert not any(d["merits_further_testing"] for d in audit.compare(split).values())
    calls = [arg for key in audit.COUNTS for arg in ("--" + key, "run.json", "3" * 64)]
    monkeypatch.setattr(audit, "check_report", lambda key, *_: ("k", split[key]))
    assert audit.main(calls) == 0
    aggregate = json.loads(capsys.readouterr().out)
    assert not aggregate["production_authorized_by_report"]
    assert aggregate["candidates"] == audit.compare(split)
    monkeypatch.setattr(audit, "check_report", lambda key, *_: (key, split[key]))
    assert audit.main(calls) == 2
    assert "different_conditions" in capsys.readouterr().err
