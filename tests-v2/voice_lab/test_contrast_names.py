"""Recognition checks for synthetic names. No downloads or GPU."""

import json

import pytest

import contrast_names as names
from name_controls import ENDINGS


def row(group, view, text, t=0):
    return {
        "read": {"text": text},
        "group": group,
        "view": view,
        "ending": t,
        "cpu_ms": 1,
        "latency_ms": 4,
    }


def test_false_recipient_is_not_interchangeable_with_a_lost_prefix():
    phrase = "¡Nexa! " + ENDINGS[0]
    rows = [
        row("Nexa", "whole", phrase),
        row("Nexa", "clipped_name", "nada"),
        row("Nexo", "whole", phrase),
        row("Alexa", "whole", "Alexa " + ENDINGS[0]),
        row("Next", "whole", "Nexa apagá la luz del living"),
        row("Nexo", "clipped_name", phrase),
        row("quote", "whole", "ella dijo " + phrase),
        row("quote", "pause", "ella dijo " + phrase),
        row("quote", "partial", phrase),
        row("quote", "removed", phrase),
    ]
    x = names.summary(rows)
    assert x["names"]["whole_name_recall"] == names.measure.rate(1, 1)
    assert x["names"]["intact_false_initial_name"] == names.measure.rate(2, 5)
    assert x["names"]["newly_detected_after_cut"]["quote"][
        "partial"
    ] == names.measure.rate(1, 1)
    intact = x["exact_addressed_switch_on_intact_control"]
    assert intact["other_name"] == names.measure.rate(1, 3)
    assert intact["quote"] == names.measure.rate(0, 2)
    assert x["opposite_switch_on_intact_control"] == names.measure.rate(1, 5)
    assert x["exact_addressed_switch_on_lost_context"]["removed"] == names.measure.rate(
        1, 1
    )


@pytest.mark.parametrize("label", names.PROFILES)
def test_whisper_context_does_not_change_asr_parameters(label):
    a = vars(names.decoder_options("assets", label))
    plain = vars(names.decoder_options("assets", "plain"))
    assert a == dict(plain, vocabulary=names.PROFILES[label])
    assert plain["vocabulary"] is None
    assert plain["prompt"] is None and not plain["hints"]
    assert a["beam"] == 5 and a["engine"] == "turbo" and not a["vad"]


def test_do_not_decode_if_the_wrong_model_device_is_visible(tmp_path, monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "1")

    def not_called(*args):
        pytest.fail("unexpected model call")

    monkeypatch.setattr(names, "score", not_called)
    out = tmp_path / "separate"
    argv = ["bank", "assets", str(out), "--sha256", "a" * 64, "--profile", "contrast"]
    assert names.main(argv) == 2
    report = (out / "run.json").read_bytes()
    x = json.loads(report)
    assert x["state"] == "error" and x["error"] == "gpu_0_required"
    assert x["production_authorized_by_report"] is False
    assert names.main(argv) == 2
    assert (out / "run.json").read_bytes() == report


def test_unmatched_control_pairs_must_never_change_the_denominator():
    with pytest.raises(ValueError):
        names.summary([row("negation", "pause", "No")])
