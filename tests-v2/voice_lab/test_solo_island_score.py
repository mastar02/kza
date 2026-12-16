"""SI1. Synthetic frame decisions, textual doubles and no external artifacts."""

import hashlib
import json
import struct
from copy import deepcopy
from dataclasses import replace
from types import SimpleNamespace

import corpus
import measure
import pytest
import solo_island_score as si
import speech_islands
import speech_islands_stream as stream
from test_sherpa_score import manifest

F = corpus.FRAME
BODY = ((30, 43),)
EARLY = ((12, 15), *BODY)
VOICE = stream.Acoustic(0.9, 0.1)
QUIET = stream.Acoustic(0.01, 0.001)


def segment(spans=BODY, hits=(30,), frames=100):
    signal = [QUIET] * frames
    for lo, hi in spans:
        signal[lo:hi] = [VOICE] * (hi - lo)
    peak = struct.unpack("<I", struct.pack("<f", 0.95))[0]
    scores = [
        dict(primary=peak if i in hits else 0, bank=0, probe=0) for i in range(frames)
    ]
    return speech_islands.segment(signal, scores)[0]


def reading(text):
    return dict(
        model_id="whisper-v3-turbo",
        text=text,
        latency_ms=12,
        compression_ratio=1,
        avg_logprob=-0.1,
        no_speech_prob=0.01,
    )


def row(case, i, start, end, text):
    return dict(
        schema=case["schema"],
        id=case["id"],
        clip=i,
        sha256=case["sha256"],
        samples=end - start,
        latency_ms=12.5,
        cpu_ms=7,
        reads=[reading(text)],
    )


def native(case, run, text, lo=24, hi=47, kind=1):
    key = case["id"]
    clips = run.events[key]["clips"]
    i = len(clips)
    meta = dict(
        kind=kind,
        rms=0.05,
        score=0.85,
        solo=True,
        leading_speech_cut=False,
        shadow="hidden native metadata",
        shadow_ms=9,
        command_tail="quiet",
    )
    clips.append(dict(start=lo * F, end=hi * F, **meta))
    data = row(case, i, lo * F, hi * F, text)
    data.update(meta, reread_ms=11, reread_padding_ms=320)
    data["reads"].append(reading(case["text"]))
    run.reads[key, i] = data


def candidate(data, key, cuts, texts):
    cases, _, decisions, reads = data
    decisions[key] = cuts
    for i, (decision, text) in enumerate(zip(cuts, texts, strict=True)):
        start, end = decision.cut.start * F, decision.cut.end * F
        checksum = hashlib.sha256(f"{key}.{i}".encode()).hexdigest()
        reads[key, i] = dict(
            row(cases[key], i, start, end, text),
            start=start,
            end=end,
            pcm_f32le_sha256=checksum,
        )


def empty(bank="tune"):
    cases = manifest(bank)
    events = {
        k: dict(id=k, sha256=c["sha256"], frames=c["samples"] // F, clips=[])
        for k, c in cases.items()
    }
    runs = {
        m: SimpleNamespace(events=deepcopy(events), reads={}) for m in ("cur", "h90")
    }
    return cases, runs, {k: [] for k in cases}, {}


def target(cases, label="off"):
    return next(k for k, c in cases.items() if c["expected"] == label)


def single():
    data = empty()
    cases, runs, _, _ = data
    key = target(cases)
    native(cases[key], runs["cur"], cases[key]["text"])
    candidate(data, key, segment(), [cases[key]["text"]])
    return data, key


def test_full_grid_retains_swapped_successes_and_known_missing_denominator():
    data = empty()
    cases, runs, _, _ = data
    lamp, room = target(cases), target(cases, "room_off")
    native(cases[room], runs["cur"], cases[room]["text"])
    native(cases[lamp], runs["h90"], "Nexa, prendé la luz", kind=5)
    native(cases[room], runs["h90"], cases[room]["text"])
    candidate(data, lamp, segment(), [cases[lamp]["text"]])
    report = si.summarize(*data)
    assert report["bank"] == "tune" and report["cases"] == 348
    cur, h90, speech, named = (
        report["methods"][k] for k in ("cur", "h90", "speech", "named")
    )
    assert speech == named
    for view in (cur, h90, speech):
        assert view["asr"]["exact_request_all"]["hits"] == 1
        assert view["asr"]["exact_request_all"]["n"] == 102
    assert speech["asr"]["no_read"] == 101
    assert speech["asr"]["wer_pct"] == 0 < speech["asr"]["wer_including_misses_pct"]
    assert speech["asr"]["word_errors_all"] == sum(
        len(measure.words(c["text"]))
        for k, c in cases.items()
        if c["request"] and k != lamp
    )
    assert speech["by_intent"]["off"]["first"]["named_verb"] == 1
    assert cur["by_intent"]["room_off"]["first"]["named_verb"] == 1
    assert h90["by_intent"]["off"]["first"]["opposite"] == 1
    assert cur["decisions"] is None and h90["decisions"] is None
    assert speech["decisions"]["after_end_ms"] == dict(
        n=1, p50=1000, p95=1000, p99=1000
    )
    assert speech["decisions"]["whole_after_end_ms"]["p50"] == 1000
    assert speech["first_clip_end_after_request_ms"]["p50"] == 360
    comparisons = report["comparisons"]
    assert len(comparisons) == 5
    for mode in ("speech", "named"):
        result = comparisons[mode + "_vs_cur"]
        assert result["requests"]["exact_request"] == dict(gained=[lamp], lost=[room])
        assert result["by_intent"]["off"]["named_verb"]["gained"] == [lamp]
        assert result["by_intent"]["room_off"]["first_whole"]["lost"] == [room]
        assert comparisons[mode + "_vs_h90"]["request_risks"]["any_opposite"][
            "removed"
        ] == [lamp]


def test_named_retains_the_original_second_index_without_selecting_a_favorable_text():
    data = empty()
    cases, _, _, reads = data
    key = target(cases)
    candidate(data, key, segment(EARLY), ["", cases[key]["text"]])
    report = si.summarize(*data)
    assert report["reasons"] == dict(
        initial=1, absent=1, late=0, prefix_short=0, prefix_collision=0
    )
    speech = report["methods"]["speech"]
    named = report["methods"]["named"]
    assert speech["first_indices"] == {key: 0} and named["first_indices"] == {key: 1}
    assert speech["asr"]["exact_request"]["hits"] == 0
    assert speech["requests"]["later_exact_only"] == 1
    assert speech["requests"]["first_outside"] == speech["requests"]["any_whole"] == 1
    assert speech["requests"]["multiple_contacts"] == 0
    assert speech["decisions"]["after_end_ms"]["p95"] == -1240
    assert speech["decisions"]["whole_after_end_ms"]["n"] == 0
    assert speech["processing"]["latency_ms"]["sum"] == 25
    assert speech["asr"]["recognition_ms"]["n"] == 1
    assert named["processing"]["cpu_ms"]["sum"] == 7
    assert named["asr"]["exact_request"]["hits"] == 1
    assert named["processing"]["processed_samples"] == 23 * F
    assert speech["processing"]["processed_samples"] == (13 + 23) * F
    assert speech["processing"]["processed_pct"] == round(100 * 36 / (348 * 100), 4)
    assert report["comparisons"]["named_vs_speech"]["requests"]["exact_request"][
        "gained"
    ] == [key]
    reads[key, 0]["reads"][0]["text"] = cases[key]["text"]
    reads[key, 1]["reads"][0]["text"] = "resultado distinto"
    reversed_text = si.summarize(*data)["methods"]
    assert reversed_text["named"]["first_indices"] == named["first_indices"]
    assert reversed_text["speech"]["first_indices"] == speech["first_indices"]
    assert reversed_text["named"]["asr"]["exact_request"]["hits"] == 0
    assert reversed_text["speech"]["requests"]["first_whole"] == 0


def test_any_secondary_control_exposure_and_repeated_text_include_outside_crops():
    data = empty()
    cases, _, _, _ = data
    plain = next(
        k
        for k, c in cases.items()
        if not c["request"] and "nexa" not in measure.words(c["text"])
    )
    quote, negative = "tune-0-053-0", "tune-0-056-0"
    risk = "Nexa, apagá la luz"
    candidate(data, plain, segment(EARLY), ["", risk])
    candidate(data, quote, segment(), [risk])
    candidate(
        data,
        negative,
        segment((*BODY, (60, 63), (80, 83)), (30, 60, 80)),
        [cases[negative]["text"], risk, "NEXA APAGA LA LUZ."],
    )
    report = si.summarize(*data)
    control = report["methods"]["speech"]["controls"]
    assert control["all"]["first"]["exposed"] == 1
    assert control["all"]["any"]["exposed"] == 3
    assert control["all"]["clip_counts"]["exposed"] == 4
    assert control["all"]["later_exposure_only"] == 2
    assert control["quote"]["any"]["exposed"] == 1
    assert control["without_name"]["any"]["invented_name"] >= 1
    assert control["with_name"]["any"]["exposed"] >= 1
    assert control["unaddressed"]["any"]["initial_nexa_without_address"] == 2
    for group in ("addressed", "negated", "vocative"):
        metrics = control[group]
        assert (
            metrics["any"]["negation_lost"]
            == metrics["any"]["lost_negation_with_risk"]
            == 1
        )
        assert metrics["outside_clips"] == 2
        assert metrics["repeated_text"] == metrics["repeated_named_switch"] == 1
        assert metrics["multiple_contacts"] == 0
    changes = report["comparisons"]["speech_vs_cur"]["controls"]
    assert changes["all"]["any_exposed"]["added"] == [plain, quote, negative]
    assert changes["negated"]["clips_exposed"]["added"] == [negative]


def test_wrong_direction_and_further_fragments_cannot_replace_the_first_native_read():
    data = empty()
    cases, runs, _, _ = data
    key = target(cases)
    case = cases[key]
    for text in ("Nexa, prendé la luz", case["text"], case["text"]):
        native(case, runs["cur"], text)
    candidate(
        data, key, segment(EARLY, (12, 30)), [case["text"], "Nexa, encendé la luz"]
    )
    report = si.summarize(*data)
    base = report["methods"]["cur"]
    assert base["requests"]["first"]["opposite"] == 1
    assert base["asr"]["exact_request"]["hits"] == 0
    assert base["requests"]["later_exact_only"] == 1
    assert (
        base["requests"]["repeated_text"] == base["requests"]["multiple_contacts"] == 1
    )
    assert base["requests"]["repeated_name"] == 1
    assert base["processing"]["processed_samples"] == 3 * 23 * F
    speech = report["methods"]["speech"]["requests"]
    assert speech["first"]["opposite"] == 0 and speech["any"]["opposite"] == 1
    assert speech["extra_clips"] == 1


@pytest.mark.parametrize(
    "text,verb,direction",
    [
        ("Nexa, no apagá la luz", 0, 0),
        ("apagá la luz", 0, 0),
        ("Nexa, apagá y prendé la luz", 0, 0),
        ("Nexa, apagar la luz", 0, 1),
        ("Nexa, apagá el velador", 1, 1),
    ],
)
def test_verb_name_and_direction_do_not_certify_an_object(text, verb, direction):
    data = empty()
    cases, _, _, _ = data
    key = next(
        k
        for k, c in cases.items()
        if c["expected"] == "off" and "apaga" in measure.words(c["text"])
    )
    candidate(data, key, segment(), [text])
    flags = si.summarize(*data)["methods"]["speech"]["by_intent"]["off"]["first"]
    assert flags["named_verb"] == verb and flags["named_direction"] == direction
    assert flags["exact_request"] == 0


def test_prefix_and_late_reasons_have_no_named_reading_without_a_valid_initial_crossing():
    data = empty()
    cases, _, _, _ = data
    keys = list(cases)[:4]
    for key, cuts in zip(
        keys,
        [
            segment(((8, 13),), (8,)),
            segment(BODY, (29,)),
            segment(BODY, (45,)),
            segment(BODY, ()),
        ],
        strict=True,
    ):
        candidate(data, key, cuts, [cases[key]["text"]])
    report = si.summarize(*data)
    assert report["reasons"] == dict(
        initial=0, prefix_short=1, prefix_collision=1, late=1, absent=1
    )
    named = report["methods"]["named"]
    assert named["asr"]["no_read"] == named["requests"]["waves"]
    assert named["asr"]["wer_including_misses_pct"] == 100
    assert named["processing"]["latency_ms"]["n"] == 0
    assert named["decisions"]["after_end_ms"]["p50"] is None


def test_report_is_repeatable_finite_and_keeps_only_synthetic_identities(monkeypatch):
    data, key = single()
    data[-1][key, 0]["reads"][0]["text"] = "sensitive test phrase"
    before = deepcopy(data)

    def fail(*_args, **_kwargs):
        raise AssertionError("unexpected file operation")

    monkeypatch.setattr("builtins.open", fail)
    monkeypatch.setattr("pathlib.Path.open", fail)
    result = si.summarize(*data)
    assert result == si.summarize(*data) and data == before
    raw = json.dumps(result, allow_nan=False)
    for forbidden in (
        "sensitive test phrase",
        "hidden native metadata",
        "Nexa,",
        "sha256",
        data[0][key]["sha256"],
        data[-1][key, 0]["pcm_f32le_sha256"],
        data[0][key]["voice"],
    ):
        assert forbidden not in raw


@pytest.mark.parametrize(
    "change",
    [
        {"start": 23},
        {"start": 24.0},
        {"onset": False},
        {"onset": 31},
        {"quiet_before": 11},
        {"quiet_before": 13},
        {"end": 48},
        {"decided": 54},
        {"decided": 56},
        {"decided": 55.0},
        {"end": 36, "decided": 44},
        {"end": 95, "decided": 103},
    ],
)
def test_rejects_wrong_decision_geometry_even_if_first_reading_would_be_exact(change):
    data, key = single()
    d = data[2][key][0]
    data[2][key][0] = replace(d, cut=replace(d.cut, **change))
    with pytest.raises(ValueError, match="invalid_cut"):
        si.summarize(*data)


@pytest.mark.parametrize(
    "change",
    [
        {"frame": 29},
        {"frame": 45},
        {"frame": 30.0},
        {"detector": "other"},
        {"score": True},
        {"score": 0.39},
        {"score": float("inf")},
        {"score": float("nan")},
    ],
)
def test_initial_requires_a_finite_crossing_at_the_declared_start(change):
    data, key = single()
    d = data[2][key][0]
    data[2][key][0] = replace(d, evidence=replace(d.evidence, **change))
    with pytest.raises(ValueError, match="invalid_initial_crossing"):
        si.summarize(*data)


def test_rejects_unknown_reasons_overlapping_or_unsorted_cuts_and_impossible_late_claims():
    data, key = single()
    d = data[2][key][0]
    for invalid in [
        replace(d, evidence=None),
        replace(d, reason="other"),
        replace(d, reason="absent"),
        replace(d, reason="prefix_short", evidence=None),
        replace(
            d, reason="late", evidence=None, cut=replace(d.cut, end=45, decided=53)
        ),
        replace(d, cut=stream.Cut(6, 94, 12, 102, 12)),
    ]:
        data[2][key][0] = invalid
        with pytest.raises(ValueError):
            si.summarize(*data)
    first, second = segment(EARLY)
    for invalid in ((first, first), (second, first)):
        candidate(data, key, list(invalid), ["one", "two"])
        with pytest.raises(ValueError, match="invalid_cut"):
            si.summarize(*data)


@pytest.mark.parametrize(
    "field,value",
    [
        ("id", "tune-2-000-1"),
        ("clip", False),
        ("clip", 1),
        ("samples", 23 * F + 1),
        ("samples", float(23 * F)),
        ("schema", "foreign"),
        ("sha256", "a" * 64),
        ("latency_ms", True),
        ("cpu_ms", -1),
        ("cpu_ms", float("inf")),
        ("reads", []),
        ("reads", [reading("first"), reading("second")]),
        ("reads", [reading(False)]),
        ("reads", [dict(reading(""), model_id="new")]),
        ("start", 24 * F + 1),
        ("end", 47 * F - 1),
        ("start", float(24 * F)),
        ("pcm_f32le_sha256", "XX" * 32),
        ("pcm_f32le_sha256", None),
        ("new_metadata", "unlisted"),
    ],
)
def test_frozen_reads_fail_closed_on_mismatch(field, value):
    data, key = single()
    data[3][key, 0][field] = value
    with pytest.raises(ValueError):
        si.summarize(*data)


@pytest.mark.parametrize(
    "field,value",
    [
        ("id", "tune-1-001-1"),
        ("clip", False),
        ("clip", 1),
        ("samples", 0),
        ("kind", 5),
        ("sha256", "a" * 64),
        ("cpu_ms", None),
        ("latency_ms", float("nan")),
        ("reads", []),
        ("reread_padding_ms", 0),
    ],
)
def test_rejects_crossed_native_rows(field, value):
    data, key = single()
    data[1]["cur"].reads[key, 0][field] = value
    with pytest.raises(ValueError):
        si.summarize(*data)


def test_slot_identity_and_completeness_before_selecting_named():
    data, key = single()
    _, runs, decisions, reads = data
    candidate(data, key, segment(EARLY), ["first", "second"])
    native(data[0][key], runs["cur"], "later", 50, 60)
    for table in [reads, runs["cur"].reads]:
        original = table.copy()
        (slot, value), tail = list(original.items())
        for invalid in [
            [tail],
            [(slot, value)],
            [tail, (slot, value)],
            [((key, False), value), tail],
            [((key, 0.0), value), tail],
            [(slot, value), ((key, 2), tail[1])],
            [(slot, value), tail, ((key, 2), value)],
        ]:
            table.clear()
            table.update(invalid)
            with pytest.raises(ValueError, match="invalid_reading_order"):
                si.summarize(*data)
        table.clear()
        table.update(original)
    assert si.summarize(*data)["methods"]["named"]["first_indices"][key] == 1
    empty_key = next(k for k in decisions if not decisions[k])
    del decisions[empty_key]
    with pytest.raises(ValueError, match="wrong_island_grid"):
        si.summarize(*data)


def test_native_timeline_and_bank_integrity_include_unpublished_waves():
    data, key = single()
    cases, runs, _, _ = data
    event = runs["cur"].events[key]
    native(cases[key], runs["cur"], "later", 12, 20)
    with pytest.raises(ValueError, match="invalid_native_order"):
        si.summarize(*data)
    event["clips"].pop()
    del runs["cur"].reads[key, 1]
    for field, bad in [
        ("frames", True),
        ("frames", 99),
        ("id", key),
        ("sha256", "0" * 64),
    ]:
        other = runs["h90"].events[list(cases)[-1]]
        prior = other[field]
        other[field] = bad
        with pytest.raises(ValueError, match="wrong_native_wave"):
            si.summarize(*data)
        other[field] = prior
    for pos in (0, 2):
        invalid = list(data)
        invalid[pos] = dict(reversed(invalid[pos].items()))
        with pytest.raises(ValueError):
            si.summarize(*invalid)
    with pytest.raises(ValueError, match="wrong_native_methods"):
        si.summarize(cases, {"cur": runs["cur"]}, data[2], data[3])
    cases[list(cases)[-1]]["sha256"] = cases[key]["sha256"]
    with pytest.raises(ValueError, match="wrong_wave"):
        si.summarize(*data)


@pytest.mark.parametrize("bank,voices,phrases", [("guard", 3, 48), ("holdout", 2, 35)])
def test_empty_non_tune_grid_uses_only_invented_references(
    monkeypatch, bank, voices, phrases
):
    names = [f"speaker{i}" for i in range(voices)]
    monkeypatch.setattr(corpus, "VOICES", {bank: [(n, 0, 1) for n in names]})
    monkeypatch.setattr(corpus, "VOICE_HASHES", {n: "1" * 64 for n in names})
    monkeypatch.setattr(
        corpus, "phrases", lambda _: [("prueba sintética", "none")] * phrases
    )
    result = si.summarize(*empty(bank))
    for method in result["methods"].values():
        assert method["coverage"]["no_read"] == voices * phrases * 4
        assert method["asr"]["wer_including_misses_pct"] is None
        assert method["processing"]["audio_s_per_hour"] == 0
        assert method["controls"]["without_name"]["waves"] == voices * phrases * 4
        assert method["by_intent"]["off"]["waves"] == 0


def test_all_real_stream_boundaries_and_supported_heads_can_be_replayed():
    count = 0
    reasons = set()
    for onset in (0, 1, 5, 6, 11, 12, 13, 24):
        for length in (2, 3, 11, 12, 15, 16, 77, 78, 83, 84):
            for head, threshold in stream.HEADS:
                values = [threshold if k == head else 0 for k, _ in stream.HEADS]
                state = stream.Stream()
                previous = 0
                for i, sound in enumerate(
                    [QUIET] * onset + [VOICE] * length + [QUIET] * 12
                ):
                    decision = state.step(sound, *(values if i == onset else (0, 0, 0)))
                    if decision is not None:
                        assert si._cut(decision, previous, i + 1) == decision.cut
                        previous = decision.cut.decided
                        reasons.add(decision.reason)
                        count += 1
    assert count > 100 and reasons == {"prefix_short", "initial"}
