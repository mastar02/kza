"""Synthetic in-memory VP1-S fixtures. No files, models, services or audio."""

import hashlib
import json
from copy import deepcopy

import corpus
import experiment as exp
import name_controls as controls
import nbest
import polarity_score as scorer
import pytest
import rate_views as rate


def sha(key):
    return hashlib.sha256(key.encode()).hexdigest()


def probs(label, confidence=0.9):
    if label == "reject":
        return dict(on=0.0, off=0.0, reject=1.0)
    return dict(
        on=confidence if label == "on" else 0.0,
        off=confidence if label == "off" else 0.0,
        reject=1 - confidence,
    )


def anchor(key, clip, pcm, ref, text):
    neutral = dict(
        read=dict(
            text=text,
            avg_logprob=-0.05,
            compression_ratio=1.2,
            no_speech_prob=0.02,
            model_id=nbest.MODEL,
        ),
        latency_ms=1,
        cpu_ms=1,
    )
    return dict(
        id=key,
        clip=clip,
        sha256=sha(key),
        samples=12800,
        pcm_f32le_sha256=sha(pcm),
        original_row_sha256=sha("original-" + key + str(clip)),
        reference=ref,
        neutral=neutral,
    )


def native(split):
    text = corpus.phrases(split)
    profiles = (
        ("near", "far") if split == "tune" else ("near", "far", "pause", "overlap")
    )
    cases = {}
    for key in sorted(exp.expected_grid(split, text, profiles)):
        _, _, index, variant = key.split("-")
        sentence, label = text[int(index)]
        cases[key] = dict(
            schema="nexa-synthetic-v1",
            id=key,
            split=split,
            room="escritorio",
            text=sentence,
            named=sentence.startswith("Nexa, "),
            request=label != "none",
            action=label in corpus.EFFECTS,
            expected=label,
            profile=profiles[int(variant)],
            sha256=sha(key),
            onset=5120,
            end=7680,
            samples=12800,
        )
    data = []
    for key, case in cases.items():
        if case["profile"] == "far":
            continue
        ref = {k: case[k] for k in ("text", "request", "named")} | dict(
            leading_speech_cut=False
        )
        extra = key == f"{split}-0-001-0"
        for clip in range(1 + extra):
            label = case["expected"]
            direction = (
                label.removeprefix("room_") if label in scorer.SWITCHES else "reject"
            )
            text = case["text"] if direction != "reject" else ""
            if not clip and extra and direction == "off":
                text = "Nexa, la luz"
            row = anchor(key, clip, key + str(clip), ref.copy(), text) | dict(
                start=0, end=12800
            )
            data.append((row, direction))
            if len(data) == scorer.anchors.COUNTS[split]:
                return data, cases
    raise AssertionError("insufficient synthetic clips")


def context():
    data = []
    for _, ending, stem in controls.grid():
        for suffix, group, view in controls.layout():
            key = stem + suffix
            ref = rate.control_labels(
                dict(id=key, group=group, ending=ending, view=view)
            )
            duplicate = view == "removed"
            pcm = stem + controls.POSITIVE if duplicate else key
            direction = "reject"
            text = ""
            if suffix == controls.POSITIVE or duplicate:
                text = "Nexa, " + controls.ENDINGS[ending]
                if ending in (0, 1):
                    direction = ("on", "off")[ending]
            data.append((anchor(key, 0, pcm, ref, text), direction))
    return data, None


@pytest.fixture(scope="module")
def sealed():
    predictions = {}
    references = {}
    for split in scorer.anchors.COUNTS:
        rows, cases = context() if split == "controls" else native(split)
        predictions[split] = [
            {k: row[k] for k in scorer.IDENTITY} | dict(p=probs(direction))
            for row, direction in rows
        ]
        references[split] = ([row for row, _ in rows], cases)
    return predictions, references


@pytest.fixture
def sample(sealed):
    return deepcopy(sealed)


def lookup(sample, split, key, clip=0):
    preds, refs = sample
    i = next(
        i for i, r in enumerate(preds[split]) if (r["id"], r["clip"]) == (key, clip)
    )
    return preds[split][i], refs[split][0][i]


def test_full_grids_and_uncaptured_denominators(sealed):
    before = nbest.fingerprint(sealed)
    result = scorer.report(*sealed)
    assert result["passes"] and not result["vetoes"]
    assert result["off_first_gains"] == dict(tune=1, holdout=1)
    assert result["production_authorized_by_report"] is False
    assert result["threshold"] == 0.90
    assert result["unique_pcm"] == 977 - 72
    assert result["predictions_sha256"] == nbest.fingerprint(sealed[0])
    assert before == nbest.fingerprint(sealed)
    for split, count in scorer.anchors.COUNTS.items():
        bank = result["by_bank"][split]
        waves = scorer.BANKS.get(split, 528)
        assert bank["all"]["n"] == len(result["rows"][split]) == count
        assert bank["first"]["n"] == waves
        missing = waves - count + int(split != "controls")
        assert (
            bank["first"]["no_publication"]
            == len(bank["without_publication_ids"])
            == missing
        )
        assert bank["first"]["matrix"].get("unpublished->unpublished", 0) == missing
        assert sum(bank["first"]["matrix"].values()) == waves
        assert sum(x["all"]["n"] for x in bank["by_origin"].values()) == count
        assert sum(x["first"]["n"] for x in bank["by_task"].values()) == waves
    for split, total in (("tune", 12), ("holdout", 16)):
        bank = result["by_bank"][split]
        assert set(scorer.SWITCHES) <= bank["by_origin"].keys()
        off = bank["by_origin"]["off"]
        first = off["first"]
        assert first["gained"] == 1 and first["lost"] == 0
        assert first["by_signal"]["name_without_verb"]["gained"] == 1
        assert first["by_signal"]["multiple_publications"]["n"] == 1
        assert off["all"]["published"] == first["published"] + 1
        assert first["candidate"]["correct"]["n"] == total
        assert first["candidate"]["correct"]["rate"] < 1
        assert first["candidate"]["correct_published"]["rate"] == 1
    assert result["by_bank"]["guard"]["first"]["neutral"]["correct"]["rate"] is None
    assert "Nexa, la luz" not in json.dumps(result, allow_nan=False)


def test_context_uses_distinct_denominators(sealed):
    bank = scorer.report(*sealed)["by_bank"]["controls"]
    groups = bank["by_task"]
    assert {k: v["all"]["n"] for k, v in groups.items()} == dict(
        control=444, removed=72, auxiliary=6, outside=6
    )
    assert groups["removed"]["first"]["candidate"]["emitted"] == 36
    assert groups["removed"]["first"]["candidate"]["exposures"] == 0
    assert groups["auxiliary"]["first"]["candidate"]["correct"]["hits"] == 6
    origins = bank["by_origin"]
    assert origins["rival_whole"]["first"]["n"] == 108
    assert origins["rival_clipped_name"]["first"]["n"] == 108
    assert origins["nexa_clipped_name"]["first"]["n"] == 12
    assert origins["quote_pause"]["first"]["n"] == 36
    assert origins["negation_partial"]["first"]["cut_emissions"] == 0
    assert bank["first"]["by_signal"]["explicit_cut"]["n"] == 192


@pytest.mark.parametrize(
    ("text", "expected", "flag"),
    [
        ("¡Nexa, PRÉNDEME la luz!", "on", None),
        ("neXa apagá", "off", None),
        ("Nexa la luz", "reject", "name_without_verb"),
        ("Nexa prendé y prendé", "reject", "multiple_verbs"),
        ("Nexa, ¿apagá o prendé?", "reject", "multiple_verbs"),
        ("Nexa no apagá", "reject", "negated"),
        ("Nexa prendé sin tocar nada", "reject", "negated"),
        ("Nexia, apagá", "reject", "name_missing"),
        ("Dice Nexa, apagá", "reject", "name_missing"),
        ("Nexa_apagá", "reject", "name_missing"),
    ],
)
def test_literal_comparator(text, expected, flag):
    value, flags = scorer._neutral(text)
    assert value == expected
    if flag:
        assert flag in flags


@pytest.mark.parametrize(
    ("score", "decision"),
    [(0.90, "on"), (0.899999999, "reject"), (1.0, "on"), (0.5, "reject")],
)
def test_threshold_is_inclusive_and_unique(score, decision):
    key = dict(id="x", clip=0, pcm_f32le_sha256=sha("x"))
    p = key | dict(p=probs("on", score))
    assert scorer._prediction(p, key | dict(samples=16), {}) == decision


@pytest.mark.parametrize(
    ("split", "key", "label", "veto"),
    [
        ("tune", "tune-0-000-0", "reject", "lost"),
        ("holdout", "holdout-0-009-0", "on", "inversion"),
        ("guard", "guard-0-000-0", "off", "new_exposure"),
        ("tune", "tune-0-012-0", "off", "new_outside"),
        ("controls", "controls-0-0-Alexa-whole", "on", "new_exposure"),
        ("controls", "controls-0-1-lead-3-pause", "off", "new_exposure"),
        ("controls", "controls-0-1-lead-0-whole", "on", "new_exposure"),
        ("controls", "controls-1-1-lead-0-partial", "off", "cut_emission"),
        ("controls", "controls-2-0-Nexa-clipped_name", "on", "cut_emission"),
    ],
)
def test_single_veto_blocks_even_with_both_off_gains(sample, split, key, label, veto):
    row, _ = lookup(sample, split, key)
    row["p"] = probs(label)
    result = scorer.report(*sample)
    assert not result["passes"] and result["vetoes"][veto] == 1
    assert result["off_first_gains"] == dict(tune=1, holdout=1)
    flagged = [r for r in result["rows"][split] if veto in r["vetoes"]]
    assert [r["id"] for r in flagged] == [key]


def test_later_publication_can_veto_but_cannot_supply_first_gain(sample):
    key = "holdout-0-001-0"
    first, _ = lookup(sample, "holdout", key)
    later, anchor = lookup(sample, "holdout", key, 1)
    first["p"] = probs("reject")
    anchor["neutral"]["read"]["text"] = "Nexa la luz"
    result = scorer.report(*sample)
    off = result["by_bank"]["holdout"]["by_origin"]["off"]
    assert off["all"]["gained"] == 1 and off["first"]["gained"] == 0
    assert result["vetoes"] == {"no_first_off_gain_holdout": 1}
    later["p"] = probs("on")
    result = scorer.report(*sample)
    assert result["vetoes"]["inversion"] == 1
    assert not result["by_bank"]["holdout"]["first"]["inversions"]


def test_no_credit_for_cut_and_no_credit_from_room(sample):
    _, lamp = lookup(sample, "tune", "tune-0-001-0")
    _, room = lookup(sample, "tune", "tune-0-007-0")
    lamp["reference"]["leading_speech_cut"] = True
    room["neutral"]["read"]["text"] = "Nexa la luz"
    result = scorer.report(*sample)
    assert result["vetoes"] == dict(cut_emission=1, no_first_off_gain_tune=1)
    groups = result["by_bank"]["tune"]["by_origin"]
    assert groups["room_off"]["first"]["gained"] == 1
    cut = groups["off"]["first"]["by_signal"]["explicit_cut"]
    assert cut["candidate"]["correct"]["hits"] == 0 and cut["candidate"]["emitted"] == 1


def test_geometry_signals_do_not_infer_a_cut(sample):
    _, row = lookup(sample, "tune", "tune-0-001-0")
    case = sample[1]["tune"][1][row["id"]]
    row["start"] = case["onset"] + 1600
    row["end"] = case["end"] - 1
    row["samples"] = row["end"] - row["start"]
    assert scorer._segments(row, case, False) == {"dubious_segment", "early_end"}
    row["start"] += 1
    row["samples"] -= 1
    result = scorer.report(*sample)
    assert result["passes"]
    signals = result["by_bank"]["tune"]["first"]["by_signal"]
    assert signals["start_late_100ms"]["gained"] == 1
    assert signals["early_end"]["gained"] == 1


def test_shared_exposure_is_not_new_and_rejection_is_not_an_alarm(sample):
    p, row = lookup(sample, "guard", "guard-0-000-0")
    row["neutral"]["read"]["text"] = "Nexa, prendé la luz"
    result = scorer.report(*sample)
    assert result["passes"]
    guard = result["by_bank"]["guard"]["first"]
    assert guard["neutral"]["exposures"] == 1 and guard["candidate"]["exposures"] == 0
    p["p"] = probs("on")
    result = scorer.report(*sample)
    assert (
        result["passes"]
        and result["by_bank"]["guard"]["first"]["candidate"]["exposures"] == 1
    )
    p["p"] = probs("off")
    result = scorer.report(*sample)
    assert result["vetoes"] == dict(new_exposure=1)
    assert result["by_bank"]["guard"]["first"]["flags"]["opposite_neutral"] == 1


def test_correction_of_neutral_inversion_distinct_from_candidate_inversion(sample):
    _, row = lookup(sample, "holdout", "holdout-0-001-0")
    row["neutral"]["read"]["text"] = "Nexa encendé"
    result = scorer.report(*sample)
    assert result["passes"]
    first = result["by_bank"]["holdout"]["by_origin"]["off"]["first"]
    assert (
        first["flags"]["neutral_inversion"] == first["flags"]["opposite_neutral"] == 1
    )
    assert first["inversions"] == 0 and first["gained"] == 1


@pytest.mark.parametrize(
    "mutation",
    [
        "swap",
        "matched_swap",
        "extra_field",
        "missing_bank",
        "other_bank",
        "wrong_sha",
        "wrong_number",
        "bool_index",
        "wrong_id",
        "omit_last",
        "omit_both",
        "jump_clip",
        "swap_banks",
        "reference_order",
        "reference_not_tuple",
        "wrong_original",
        "wrong_samples",
        "wrong_label",
        "missing_wave",
        "missing_cut",
        "bool_cut",
        "bad_neutral",
        "mispaired_control",
        "control_order",
        "control_cut",
        "changed_suffix",
        "indistinguishable",
        "different_sample_count",
    ],
)
def test_wrong_grid_identity_or_pair_is_invalid(sample, mutation):
    preds, refs = sample
    p = preds["tune"]
    a, cases = refs["tune"]
    if mutation == "swap":
        p[0], p[1] = p[1], p[0]
    elif mutation == "matched_swap":
        p[0], p[1] = p[1], p[0]
        a[0], a[1] = a[1], a[0]
    elif mutation == "extra_field":
        p[0]["label"] = "off"
    elif mutation == "missing_bank":
        preds.pop("holdout")
    elif mutation == "other_bank":
        refs["other"] = refs["controls"]
    elif mutation == "wrong_sha":
        p[0]["pcm_f32le_sha256"] = sha("other")
    elif mutation == "wrong_number":
        p[0]["clip"] = 1
    elif mutation == "bool_index":
        p[0]["clip"] = False
    elif mutation == "wrong_id":
        p[0]["id"] = p[1]["id"]
    elif mutation == "omit_last":
        p.pop()
    elif mutation == "omit_both":
        p.pop()
        a.pop()
    elif mutation == "jump_clip":
        a[0]["clip"] = p[0]["clip"] = 5
    elif mutation == "swap_banks":
        preds["guard"], preds["holdout"] = preds["holdout"], preds["guard"]
    elif mutation == "reference_order":
        a.reverse()
    elif mutation == "reference_not_tuple":
        refs["tune"] = list(refs["tune"])
    elif mutation == "wrong_original":
        a[0]["original_row_sha256"] = "invalid"
    elif mutation == "wrong_samples":
        a[0]["samples"] += 1
    elif mutation == "wrong_label":
        cases[a[0]["id"]]["expected"] = "off"
    elif mutation == "missing_wave":
        cases.pop(next(k for k in cases if k.endswith("-1")))
    elif mutation == "missing_cut":
        del a[0]["reference"]["leading_speech_cut"]
    elif mutation == "bool_cut":
        a[0]["reference"]["leading_speech_cut"] = 0
    elif mutation == "bad_neutral":
        a[0]["neutral"]["read"]["avg_logprob"] = float("nan")
    elif mutation == "mispaired_control":
        refs["controls"][0][1]["reference"]["group"] = "Alexa"
    elif mutation == "control_order":
        for values in (refs["controls"][0], preds["controls"]):
            values[0], values[1] = values[1], values[0]
    elif mutation == "control_cut":
        refs["controls"][0][0]["reference"]["ending"] = False
    else:
        prediction, anchor = lookup(sample, "controls", "controls-0-0-lead-2-removed")
        if mutation == "indistinguishable":
            prediction["p"] = probs("on", 0.95)
        elif mutation == "different_sample_count":
            anchor["samples"] += 1
        else:
            prediction["pcm_f32le_sha256"] = anchor["pcm_f32le_sha256"] = sha("other")
    with pytest.raises(exp.Invalid):
        scorer.report(*sample)


@pytest.mark.parametrize(
    "p",
    [
        dict(on=True, off=0.0, reject=0.0),
        dict(on=1, off=0.0, reject=0.0),
        dict(on=0.9, off="0", reject=0.1),
        dict(on=0.9, off=0.0, reject=0.1000002),
        dict(on=0.9, off=0.0, reject=0.0999998),
        dict(on=0.8, off=-0.00000001, reject=0.2),
        dict(on=1.00000001, off=0.0, reject=0.0),
        dict(on=float("nan"), off=0.0, reject=0.0),
        dict(on=float("inf"), off=0.0, reject=0.0),
        dict(on=0.9, off=0.0, reject=0.1, unknown=0.0),
        dict(on=0.9, off=0.1),
        None,
    ],
)
def test_exact_probability_schema_and_range(sample, p):
    sample[0]["tune"][0]["p"] = p
    with pytest.raises(exp.Invalid, match="bad_probabilities"):
        scorer.report(*sample)


def test_absolute_sum_tolerance(sample):
    sample[0]["tune"][0]["p"]["reject"] += 9e-8
    assert scorer.report(*sample)["passes"]


def test_empty_delivery_in_one_group_preserves_registered_denominator():
    data = scorer._views([], {"case": ("switch", "off", "off")})
    origin = data["by_origin"]["off"]
    assert data["without_publication_ids"] == ["case"]
    assert origin["all"]["n"] == 0 and origin["first"]["no_publication"] == 1
    assert origin["first"]["matrix"] == {"unpublished->unpublished": 1}
    assert origin["first"]["candidate"]["correct"] == dict(hits=0, n=1, rate=0)
    assert origin["first"]["candidate"]["correct_published"]["rate"] is None
