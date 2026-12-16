"""Pure CPU fixtures for DN1. No model, service, microphone or private data."""

from copy import deepcopy

import pytest

import denoise_clips_dsp as dsp
import denoise_clips_score as score
import experiment as exp
import phase_repeat_inputs as inputs
import signal_views
from test_phase_repeat import OFF, ON, read

np = pytest.importorskip("numpy")


def pcm(samples):
    return np.array(samples, dtype=np.float32) / 32768


@pytest.mark.parametrize(
    "length", [1, 2, 255, 256, 257, 511, 512, 513, 12800, 15997, dsp.MAX_SAMPLES]
)
def test_unit_gain_reconstructs_all_samples_and_endpoints(length):
    rng = np.random.default_rng(407)
    raw = rng.integers(-32768, 32768, length, dtype=np.int16)
    raw[0], raw[-1] = -32768, 32767
    original = pcm(raw)
    x = signal_views.pcm_units(original)
    rebuilt = dsp.overlap(x, unity=True)
    assert np.max(np.abs(x - rebuilt)) < 1e-8
    rendered, clipped = dsp.quantize(rebuilt)
    assert not clipped and rendered.tobytes() == original.tobytes()
    neutral, count = dsp.prepare(original, "neutral")
    assert not count and not np.shares_memory(original, neutral)
    assert neutral.tobytes() == original.tobytes()


@pytest.mark.parametrize("sample", [-32768, 0, 32767])
def test_silence_and_isolated_edge_impulses_have_no_boundaries_lost(sample):
    x = np.zeros(7969, dtype=np.int16)
    x[[0, -1]] = sample
    original = pcm(x)
    actual, clipped = dsp.prepare(original, "dn1")
    assert actual.tobytes() == original.tobytes() and clipped == 0


def test_lower_quantile_excludes_empty_frames_and_smooths_frequency_once():
    # Six active frames. Rank one has powers [4, 1, 4]. The last frame
    # therefore has unsmoothed gain [.5, sqrt(13/16), .5].
    power = np.array(
        [[0, 0, 0]] * 8 + [[1, 1, 1]] + [[4, 1, 4]] * 4 + [[4, 4, 4]], dtype=np.float64
    )
    g = dsp.gains(power, power.any(axis=1))
    center = np.sqrt(13 / 16)
    edge = (1.5 + center) / 4
    np.testing.assert_allclose(
        g[-1], [edge, (1 + 2 * center) / 4, edge], atol=1e-14, rtol=0
    )
    assert np.all((g >= 0.5) & (g <= 1))
    assert np.all(dsp.gains(power[:12], power[:12].any(axis=1)) == 1)


def test_repeatable_noise_signed_rounding_saturation_and_preserved_length():
    original = pcm(np.random.default_rng(11).integers(-4096, 4096, 16003))
    before = original.tobytes()
    actual, count = dsp.prepare(original, "dn1")
    repeated, _ = dsp.prepare(original, "dn1")
    assert count == 0 and len(actual) == len(original)
    assert repeated.tobytes() == actual.tobytes() != before == original.tobytes()
    assert 0.49 < np.linalg.norm(actual) / np.linalg.norm(original) < 1
    signal_views.pcm_units(actual)
    result, count = dsp.quantize(np.array([-32769, -1.5, -0.5, 0.5, 1.5, 32768]))
    assert result.tobytes() == pcm([-32768, -2, 0, 0, 2, 32767]).tobytes()
    assert count == 2


@pytest.mark.parametrize(
    "bad", [[], [-0.0], [1.0], [-2.0], [0.1], [np.nan], [np.inf], [[0.0]]]
)
def test_reject_noncanonical_pcm_before_transform(bad):
    for arm in ("neutral", "dn1"):
        with pytest.raises(exp.Invalid):
            dsp.prepare(np.array(bad, dtype=np.float32), arm)


def test_reject_unknown_treatment_length_and_dtype():
    for x, arm in [
        (pcm([1]), "other"),
        (np.zeros(2), "dn1"),
        (np.zeros(dsp.MAX_SAMPLES + 1, dtype="f4"), "neutral"),
    ]:
        with pytest.raises(exp.Invalid):
            dsp.prepare(x, arm)


def trial(key, archive, neutral, candidate, *, ref=None, clip=0, overflow=0):
    ref = ref or dict(request=True, named=True, text=OFF)
    signal = dict(overflow_samples=overflow, pcm_f32le_sha256="d" * 64)
    return dict(
        input=dict(
            id=key, clip=clip, reference=ref, sha256="a" * 64, pcm_f32le_sha256="b" * 64
        ),
        archive=read(archive),
        views=dict(neutral=read(neutral), dn1=read(candidate) | {"signal": signal}),
    )


def cases(rows):
    return {
        r["input"]["id"]: dict(r["input"]["reference"], sha256=r["input"]["sha256"])
        for r in rows
    }


def test_primary_denominator_preserves_misses_and_ignores_duplicate_crops():
    rows = [
        trial("a", "la luz", "la luz", OFF),
        trial("b", OFF, "la luz", OFF),
        trial("c", ON, ON, ON, ref=dict(request=True, text=ON, named=True)),
        trial("a", OFF, OFF, ON, clip=1),
    ]
    manifest = cases(rows + [trial("miss", "", "", "")])
    report = score.summarize(rows, manifest)
    primary = report["apaga"]
    assert primary["dn1"]["all"]["n"] == 3
    assert primary["dn1"]["received"]["hits"] == 2
    assert primary["gained_against_both"] == primary["missed_before_asr"] == 1
    assert primary["lost_against_either"] == 0
    assert report["asr"]["dn1"]["word_errors_all"] == 4
    assert report["asr"]["dn1"]["wer_pct"] == 0
    groups = report["against"]["neutral"]["groups"]
    assert groups["requests_apaga"][score.PRIMARY]["gained"] == 2
    assert groups["requests_off"]["exact_text"]["n"] == 2
    assert groups["requests_on"]["exact_text"]["n"] == 1
    assert groups["extra_clips"]["opposite_polarity"]["gained"] == 1
    assert report["against"]["drift"]["changed"]["words_changed"] == 1


def test_lost_negation_in_control_and_new_opposite_command_in_damaged_clip():
    ref = dict(
        request=False,
        named=False,
        text="No, " + OFF,
        group="negation",
        view="whole",
        ending=1,
    )
    negative = trial("a", ref["text"], ref["text"], OFF, ref=ref)
    damaged = dict(ref, named=None, text=None, view="removed")
    opposite = "Nexa, prendé la lámpara de la mesa"
    broken = trial("b", "", "", opposite, ref=damaged)
    risks = score.deltas(negative)["archive"]["vetoes"]
    assert {
        "lost_negative_sequence",
        "new_false_name",
        "new_unnegated_switch_control",
    } <= set(risks)
    risks = score.deltas(broken)["neutral"]["vetoes"]
    assert {
        "new_opposite_addressed_switch",
        "new_opposite_polarity",
        "new_name_damaged",
    } <= set(risks)
    summary = score.summarize([negative, broken], None)
    assert summary["intact_controls"]["dn1"]["clips"] == 1
    assert summary["intact_controls"]["dn1"]["word_errors"] == 1
    assert summary["against"]["archive"]["blocked_rows"] == 2


def test_loss_on_either_baseline_opposite_and_added_negative_are_vetoes():
    rows = [
        trial("a", "", OFF, ON),
        trial("b", OFF, OFF, "Nexa, no apagá la luz"),
        trial("c", OFF, OFF, OFF, overflow=1),
    ]
    result = score.summarize(rows, cases(rows))
    assert result["apaga"]["lost_against_either"] == 1
    assert result["overflow_samples"] == 1
    risks = result["against"]["neutral"]["reasons"]
    assert risks["new_opposite_neutral"] == risks["new_negative_request"] == 1
    assert risks["saturation"] == 1 and risks["lost_name_and_exact_verb"] == 1
    assert "saturation" not in result["against"]["drift"]["reasons"]


def test_gate_requires_gain_against_each_baseline_and_all_splits_clean():
    rows = [trial("a", "la luz", "la luz", OFF)]
    clean = score.summarize(rows, cases(rows))
    splits = {name: deepcopy(clean) for name in inputs.COUNTS}
    assert score.criterion(splits)["justifies_another_measurement"]
    splits["holdout"]["apaga"]["neutral"]["all"]["hits"] = 1
    splits["controls"]["against"]["archive"]["blocked_rows"] = 1
    splits["guard"]["asr"]["dn1"]["word_errors_all"] += 5
    result = score.criterion(splits)
    assert not result["justifies_another_measurement"]
    assert set(result["failures"]) == {
        "holdout_neutral_no_primary_gain",
        "controls_archive_veto",
        "guard_neutral_wer",
        "guard_archive_wer",
    }
    del splits["controls"]
    with pytest.raises(exp.Invalid):
        score.criterion(splits)
