"""HX919. Fabricated BA1 manifests, capture metadata and CPU observations."""

from copy import deepcopy
import struct

import pytest

from experiment import Invalid
import function_journey as fj
from hybrid_run import encode, sha
import secondary_wire as wk
from temporal_reads_frame import frame
from test_boundary_trace import _manifest

F = 1280
PRIMARY = "  ¡Nexa, apagá la luz!  "
SECONDARY = "  Nexa, no apagues la luz.  "


@pytest.fixture(scope="module")
def case():
    return _manifest("tune")[2]


def _clip(samples=42 * F, kind=5):
    return dict(
        start=8 * F,
        end=8 * F + samples,
        kind=kind,
        score=0.902,
        rms=0.027,
        solo=False,
        leading_speech_cut=True,
        command_tail="continued",
        shadow=SECONDARY if kind == 5 else "",
        shadow_ms=1801 if kind == 5 else 0,
    )


def _row(c, text=PRIMARY):
    return dict(
        key="b" * 64,
        samples=c["end"] - c["start"],
        text=text,
        avg_logprob=-0.375,
        compression_ratio=1.5,
        no_speech_prob=0.125,
        worker_ms=0,
        wall_ns=329000,
        cpu_ns=12000,
    )


def _f32(x):
    return struct.unpack("<f", struct.pack("<f", x))[0]


@pytest.mark.parametrize("tail", ["quiet", "unknown", "continued"])
def test_byte_exact_wk366_with_unchanged_reading_and_metadata(case, tail):
    c = _clip() | dict(command_tail=tail)
    row = _row(c)
    nano = "  Nexa, prendé la luz.  "
    before = deepcopy((case, c, row))
    result = frame(case, c, row, nano)
    bound = case | fj._annotation(case)
    assert result == frame(bound, c, row, nano)
    assert (case, c, row) == before
    assert result.keys() == {"parakeet", "nano", "reason"}
    assert result["reason"] is None
    assert result["parakeet"]["key"] != result["nano"]["key"]
    witnesses = {"parakeet": {"text": SECONDARY}, "nano": {"text": nano}}
    item = dict(clip=c, witnesses=witnesses)
    reading = {
        k: row[k]
        for k in ("text", "avg_logprob", "compression_ratio", "no_speech_prob")
    }
    for name, witness in witnesses.items():
        p = result[name]
        assert encode(p) == encode(wk._payload(bound, item, reading, name))
        assert p["shadow"] == witness["text"] and p["reads"] == [reading]
        assert p["score"] == _f32(c["score"]) and p["rms"] == _f32(c["rms"])
        assert p["command_tail"] == tail and p["kind"] == 5
        assert p["solo"] is p["ambiguous"] is False and p["leading_speech_cut"] is True
        assert p["initial"] == "on_off" and p["model"] == "silent"
        assert p["samples"] == 42 * F
        assert (p["age_ms"], p["bound_age_ms"]) == (1600, 3600)
        assert p["key"] == sha(
            encode([case["id"], {k: v for k, v in p.items() if k != "key"}])
        )
    result["nano"]["reads"][0]["text"] = ""
    assert result["parakeet"]["reads"] == [reading] and (case, c, row) == before


def test_empty_reads_are_not_missing_or_replaced_by_other_text(case):
    c = _clip()
    p = frame(case, c, _row(c, ""), "")
    assert p["reason"] is None
    assert p["parakeet"]["shadow"] == SECONDARY and p["nano"]["shadow"] == ""
    for name in ("nano", "parakeet"):
        assert len(p[name]["reads"]) == 1 and p[name]["reads"][0]["text"] == ""
    assert frame(case, c, _row(c), "   ")["nano"]["shadow"] == "   "


@pytest.mark.parametrize("kind", [1, 5])
def test_clock_exclusion_and_exact_boundary(case, kind):
    c = _clip(24 * F, kind)
    assert frame(case, c, _row(c), "") == dict(
        parakeet=None, nano=None, reason="short_clock"
    )
    c = _clip(25 * F, kind)
    p = frame(case, c, _row(c), "")["parakeet"]
    assert (p["age_ms"], p["bound_age_ms"]) == (240, 2240)


def test_half_frame_excludes_only_the_lane_that_needs_nano(case):
    c = _clip(112000)
    p = frame(case, c, _row(c), None)
    assert p["reason"] == "nano_length" and p["nano"] is None
    a = p["parakeet"]
    assert a["shadow"] == SECONDARY and a["samples"] == 112000
    assert (a["age_ms"], a["bound_age_ms"]) == (5240, 7240)
    for n, nano in ((112000, None), (42 * F, "other text")):
        primary = _clip(n, 1)
        pair = frame(case, primary, _row(primary), nano)
        assert pair["reason"] is None and pair["parakeet"] == pair["nano"]
        assert pair["nano"]["shadow"] == "" and pair["nano"]["kind"] == 1


def test_case_identity_and_actual_inputs_bind_keys_but_not_clocks_or_ordinal(case):
    other = _manifest("tune")[3]
    control = _manifest("guard")[0]
    c = _clip()
    row = _row(c)
    pair = frame(case, c, row, SECONDARY)
    assert pair["parakeet"] == pair["nano"]
    shifted = c | dict(start=c["start"] + F, end=c["end"] + F, shadow_ms=0)
    assert frame(case, shifted, row | dict(wall_ns=1), SECONDARY) == pair
    changed = frame(case, c, row | dict(no_speech_prob=1.0), SECONDARY)
    assert changed["nano"]["key"] != pair["nano"]["key"]
    scripts = [frame(m, c, row, SECONDARY)["nano"] for m in (case, other, control)]
    assert len(wk.echo._batch(scripts).splitlines()) == 3
    assert scripts[-1]["reads"][0]["text"] == PRIMARY
    with pytest.raises(Invalid, match="^ft63_batch$"):
        wk.echo._batch([pair["parakeet"], pair["nano"]])


@pytest.mark.parametrize(
    "changes",
    [
        dict(kind=True),
        dict(kind=2),
        dict(kind=1),
        dict(shadow="  "),
        dict(shadow="x\0"),
        dict(shadow="x" * 8193),
        dict(shadow_ms=True),
        dict(shadow_ms=2**32),
        dict(command_tail="missing"),
        dict(leading_speech_cut=1),
        dict(solo=0),
        dict(rms=False),
        dict(score=float("nan")),
        dict(start=1),
        dict(end=50 * F + 1),
        dict(end=150 * F),
        dict(end=96 * F),
        dict(extra=False),
    ],
)
def test_bad_publication_cannot_reach_the_simulator(case, changes):
    c = _clip() | changes
    with pytest.raises(Invalid, match="^hx919_clip$"):
        frame(case, c, _row(c), "")


@pytest.mark.parametrize(
    "change,reason",
    [
        (dict(samples=41 * F), "wt102_row"),
        (dict(samples=24.0 * F), "wt102_row"),
        (dict(key="A" * 64), "hx919_wla"),
        (dict(text=None), "wt102_row"),
        (dict(text="á" * 2049), "wt102_row"),
        (dict(text="x\0"), "wt102_row"),
        (dict(avg_logprob=0.25), "wt102_scores"),
        (dict(compression_ratio=1.1), "wt102_wire"),
        (dict(no_speech_prob=False), "fa1_float"),
        (dict(wall_ns=0), "wt102_clock"),
        (dict(extra=True), "wt102_row"),
    ],
)
def test_malformed_row_is_not_an_exclusion_even_on_a_short_clip(case, change, reason):
    c = _clip(24 * F)
    with pytest.raises(Invalid, match=f"^{reason}$"):
        frame(case, c, _row(c) | change, "")


@pytest.mark.parametrize("bad", [None, 0, False, b"", "y\0", "á" * 2049, "\ud800"])
def test_whole_frame_needs_an_actual_nano_observation(case, bad):
    c = _clip()
    with pytest.raises(Invalid, match="^hx919_nano$"):
        frame(case, c, _row(c), bad)


def test_reject_padding_or_changed_case_annotations(case):
    c = _clip(112000)
    with pytest.raises(Invalid, match="^hx919_nano$"):
        frame(case, c, _row(c), "")
    annotated = case | fj._annotation(case)
    for bad in (
        annotated | dict(initial="off_off"),
        case | dict(goal="f02"),
        case | dict(samples=True),
    ):
        with pytest.raises(Invalid, match="^hx919_case$"):
            frame(bad, c, _row(c), None)


def test_raw_and_annotated_ba1_scripts_share_all_initial_states():
    raw = _manifest("tune")
    clip = _clip()
    row = _row(clip)
    for expected, initial in (
        ("on", "off_off"),
        ("off", "on_off"),
        ("room_off", "on_on"),
    ):
        case = next(c for c in raw if c["expected"] == expected)
        result = frame(case, clip, row, "")
        assert result == frame(case | fj._annotation(case), clip, row, "")
        for name in ("parakeet", "nano"):
            assert result[name]["initial"] == initial
            assert result[name]["reads"][0]["text"] == PRIMARY
