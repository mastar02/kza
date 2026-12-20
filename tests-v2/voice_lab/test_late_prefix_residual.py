"""LP6-R. In-memory FJ1/FJ3 doubles and deterministic synthetic mixtures."""

from copy import deepcopy
from hashlib import sha256
import json
import sys
from types import SimpleNamespace

import numpy as np
import pytest

import corpus
from experiment import Invalid, require
from fresh_bank import to_wave
import function_journey as fj
import journey_crops
import journey_inputs
import journey_onset
import journey_score
import late_prefix_residual as lp
from test_boundary_trace import _manifest
from test_journey_onset import CONTROL, ROOT, VARIANT, _batch

FAR = "tune-0-004-1"
PAUSE = "holdout-0-001-2"
OVERLAP = "holdout-0-001-3"
RAIL = "tune-1-004-0"
UNDECLARED = "tune-1-004-1"
WRONG = "tune-2-004-0"
BAD_OVERLAP = "holdout-1-001-3"
WEAK = "tune-0-001-0"
LATE = "tune-1-001-0"


def _filter(b, a, samples):
    """Independent recurrence in place of SciPy on the test machine."""
    assert b == [1] and a == [1, -0.82]
    y = np.empty_like(samples)
    state = 0.0
    for i, x in enumerate(samples):
        state = x + 0.82 * state
        y[i] = state
    return y


@pytest.fixture(scope="module")
def inventory():
    rows = [r for split in fj.SPLITS for r in _manifest(split)]
    raw, signals = {}, {}
    with pytest.MonkeyPatch.context() as patch:
        patch.setitem(sys.modules, "scipy.signal", SimpleNamespace(lfilter=_filter))
        for c in rows:
            key = c["id"]
            if key not in (
                VARIANT,
                FAR,
                PAUSE,
                OVERLAP,
                RAIL,
                WRONG,
                UNDECLARED,
                BAD_OVERLAP,
                WEAK,
                LATE,
                CONTROL,
            ):
                continue
            # Isolate the mixer from the renderer. Put the last impulse beyond
            # all short missing prefixes so the direct/echo counts are exact.
            x = np.zeros(c["end"] - c["onset"], dtype=np.float32)
            x[-1] = 0.1
            if key == LATE:
                x[480] = 0.01
            elif key == WEAK:
                x[0] = 0.1 / (0.82 * 32768)  # one LSB after scaling
            elif key != CONTROL:
                x[0] = 0.1
            mix, marks = corpus.mix(
                x, np.tile([0.05, -0.05], 8000), c["seed"], c["profile"], c["pause_ms"]
            )
            assert marks.items() <= c.items()
            wide = np.rint(mix.astype(np.float64) * (1 << 31))
            q = np.clip(np.floor(wide / 65536), -32768, 32767).astype("<i2")
            if key == RAIL:
                q[c["end"] + 1] = 32767
                c["clipped"] = 1
            elif key == UNDECLARED:
                q[c["end"] + 1] = -32768
            elif key in (WRONG, BAD_OVERLAP):
                # Even an otherwise authenticated WAV must match *all* of
                # the pre-onset floor, including the final negative control.
                q[c["onset"] - (8000 if key == BAD_OVERLAP else 0) - 1] += 1
            raw[key] = to_wave(q.tobytes())
            signals[key] = q.astype("<f4") / 32768
            c["sha256"] = sha256(raw[key]).hexdigest()
    cases, info = fj._matrix(rows)
    return cases, info["matrix_sha256"], raw, signals


@pytest.fixture
def bank(inventory, monkeypatch):
    cases, pin, raw, signals = inventory

    def read(files, path, expected):
        assert path.parent == ROOT / cases[path.stem]["split"] and path.suffix == ".wav"
        buf = raw[path.stem]
        require(sha256(buf).hexdigest() == expected, "fixture_seal")
        return buf

    try:
        __import__("scipy.signal")  # exercise the real filter where available
    except ImportError:
        monkeypatch.setitem(
            sys.modules, "scipy.signal", SimpleNamespace(lfilter=_filter)
        )
    monkeypatch.setattr(journey_inputs, "MATRIX", pin)
    monkeypatch.setattr(journey_crops._Files, "read", read)
    return cases, signals


def _triple(bank, key=VARIANT, *, lo=31, hi=70, **params):
    rows, asr = _batch(bank, key, lo=lo, hi=hi, **params)
    (item,) = journey_score.analyze(ROOT, bank[0], rows, asr)
    (row,) = rows
    return row, item, journey_onset._wave(ROOT, row, item)


def test_echo_and_risk_without_disclosure(bank):
    triples = [
        _triple(bank, VARIANT, earlier=True),
        _triple(bank, FAR, lo=32, warning=True),
        _triple(bank, CONTROL, hyp="secret_canary"),
    ]
    original = deepcopy(triples)
    report = lp.analyze(ROOT, bank[0], triples)
    assert triples == original
    assert lp.analyze(ROOT, bank[0], tuple(reversed(triples))) == report
    assert report["total"]["n"] == report["total"]["measured"] == 3
    assert report["by_risk"]["risky"]["unverified_attempt"] == 2
    assert report["by_outcome"]["effect"]["measured"] == 2
    assert report["by_warning"]["true"]["measured"] == 1
    assert report["by_cohort"]["control"]["residual"]["lower_samples"] == 0
    direct = report["by_profile"]["near"]["residual"]
    far = report["by_profile"]["far"]["residual"]
    assert direct["lower_samples"] == direct["lower_zones"] == 1
    assert far["lower_samples"] == far["lower_zones"] == 4
    assert far["samples"] == 2240 and far["zones"] == 14
    assert far["first_zone"] == 1 and far["last_zone"] == 0
    assert report["production_authorized_by_report"] is False
    output = json.dumps(report, allow_nan=False)
    for _, item, w in triples:
        for marker in (
            w["id"],
            w["sha256"],
            w["pcm_sha256"],
            item["case"]["text"],
            "secret_canary",
        ):
            assert marker not in output


def test_pure_noise_quantization_and_late_signal_are_distinct(bank):
    triples = [_triple(bank, k) for k in (CONTROL, WEAK, LATE)]
    report = lp.analyze(ROOT, bank[0], triples)
    residual = report["total"]["residual"]
    assert residual["samples"] == 3 * 1280
    assert residual["observed_samples"] == 2
    assert residual["lower_samples"] == 1
    assert residual["first_witness"] == {"none": 2, "30to80": 1}
    control = report["by_cohort"]["control"]["residual"]
    assert control["observed_samples"] == control["observed_energy_s16_sq"] == 0
    assert control["samples"] == 1280
    assert control["first_witness"] == {"none": 1}
    assert residual["lower_energy_s16_sq"] < residual["observed_energy_s16_sq"]


def test_both_edges_and_wholly_missed_target_stop_at_reference_end(bank):
    triples = [_triple(bank, VARIANT, lo=57), _triple(bank, PAUSE, lo=31, hi=55)]
    summary = lp.analyze(ROOT, bank[0], triples)["total"]
    assert summary["geometry"] == {"onset": 1, "both": 1}
    assert summary["nominal_samples"] == 26 * 1280 + 640
    assert summary["residual"]["samples"] == summary["nominal_samples"]
    assert summary["residual"]["lower_samples"] == 4


def test_inapplicable_geometry_never_reopens_wav(bank, monkeypatch):
    triples = [
        _triple(bank, CONTROL, kind=None),
        _triple(bank, VARIANT, lo=30),
        _triple(bank, FAR, lo=30, hi=55),
        _triple(bank, WEAK, unaligned=True),
    ]
    monkeypatch.setattr(
        journey_crops, "_tracks", lambda *_: pytest.fail("unexpected wave lookup")
    )
    summary = lp.analyze(ROOT, bank[0], triples)["total"]
    assert summary["geometry"] == {"none": 1, "no_command": 1, "tail": 1, "unknown": 1}
    assert summary["status"] == {"not_applicable": 4}
    assert summary["lost"] == summary["measured"] == 0
    assert summary["residual"] is None


@pytest.mark.parametrize(("key", "width"), [(RAIL, 1280), (UNDECLARED, 960)])
def test_interference_and_saturation_excluded_even_outside_the_missing_span(
    bank, key, width
):
    report = lp.analyze(ROOT, bank[0], [_triple(bank, OVERLAP), _triple(bank, key)])
    summary = report["total"]
    assert summary["lost"] == 2 and summary["nominal_samples"] == 320 + width
    assert summary["status"] == {"overlap": 1, "saturation": 1}
    assert summary["measured"] == 0 and summary["residual"] is None


@pytest.mark.parametrize(
    ("offset", "band"),
    [
        (159, "lt10"),
        (160, "10to30"),
        (479, "10to30"),
        (480, "30to80"),
        (1279, "30to80"),
        (1280, "ge80"),
    ],
)
def test_zones_start_at_onset_including_short_last_zone(offset, band):
    q = np.zeros(offset + 1, dtype="<i2")
    q[-1] = -3
    first, m = lp._metrics(q, np.zeros_like(q))
    assert first == band
    assert m["zones"] == offset // 160 + 1
    assert m["first_zone"] == int(offset < 160)
    assert m["last_zone"] == m["lower_energy_s16_sq"] == 1


def test_quantization_bound_and_subtraction_do_not_wrap():
    q = np.array([-2, -1, 0, 1, 2, 3, -3, 32766], dtype="<i2")
    floor = np.zeros_like(q)
    floor[-1] = -32767
    _, m = lp._metrics(q, floor)
    assert m["observed_samples"] == 7 and m["lower_samples"] == 3
    assert m["observed_energy_s16_sq"] == 28 + 65533**2
    assert m["lower_energy_s16_sq"] == 2 + 65531**2


def _invalid(cases, triples):
    with pytest.raises(Invalid, match="^lp6_invalid$"):
        lp.analyze(ROOT, cases, triples)


@pytest.mark.parametrize("key", [WRONG, BAD_OVERLAP])
def test_prefix_equality_is_checked_even_if_other_seals_match(bank, key):
    triple = _triple(bank, key)
    row, item, wave = triple
    with pytest.raises(Invalid, match="^lp6_prefix$"):
        lp._measure(ROOT, item["case"], wave, row["events"][1]["body"])
    assert triple[2]["status"] == "unique"
    _invalid(bank[0], [triple])


def test_recheck_pcm_even_if_geometry_and_seals_agree(bank):
    triple = _triple(bank)
    row, item, w = triple
    pin = "0" * 64
    for event in row["events"]:
        if event["event"] in ("publication", "asr"):
            event["body"]["pcm_sha256"] = pin
    w["pcm_sha256"] = pin
    with pytest.raises(Invalid, match="^lp6_clip$"):
        lp._measure(ROOT, item["case"], w, row["events"][1]["body"])
    _invalid(bank[0], [(row, item, w)])


def test_empty_duplicates_mixed_scene_and_unknown_input(bank):
    cases, _ = bank
    t = _triple(bank)
    for bad in ([], [t, t], [list(t)], [t, _triple(bank, FAR, delayed=True)]):
        _invalid(cases, bad)
    altered = deepcopy(cases)
    altered[CONTROL]["sha256"] = "0" * 64
    _invalid(altered, [t])


@pytest.mark.parametrize(
    "field",
    ["id", "risk", "cut", "clock", "profile", "shape", "geometry", "signal", "status"],
)
def test_inconsistency_is_closed(bank, field):
    row, item, w = triple = _triple(bank)
    if field == "id":
        w["id"] = CONTROL
    elif field == "risk":
        # The wave and item share a bits dictionary.
        w["bits"]["risky"] = False
    elif field == "cut":
        row["events"][1]["body"]["leading_speech_cut"] = 0
    elif field == "clock":
        item["clock"]["age_turn_ms"] = 9001
    elif field == "profile":
        w["profile"] = "overlap"
    elif field == "shape":
        w["canary"] = "untrusted"
    elif field == "geometry":
        w["leading_lost"] -= 1
    elif field == "signal":
        item["signal"]["command_n"] = True
    elif field == "status":
        w["status"] = "absent"
    _invalid(bank[0], [triple])
