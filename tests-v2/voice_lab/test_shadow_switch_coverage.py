"""SV615. Synthetic BA1 labels, fabricated deliveries and tiny SV1 archives."""

import json
import struct

import pytest

from experiment import Invalid
import rebind_reads as binder
import shadow_switch_coverage as lab
from test_boundary_trace import _manifest
import test_shadow_inputs as sv1

archive = sv1.archive

F = 1280
OFF = "Nexa, apagá las luces del escritorio."
SIZES = {"tune": (348, 112, 68), "guard": (576, 185, 88), "holdout": (280, 152, 46)}


def _sample(case, kind=5):
    text = case["text"]
    shadow = text if kind == 5 else ""
    meta = dict(
        kind=kind,
        score=0.6,
        rms=0.001,
        solo=True,
        leading_speech_cut=False,
        command_tail="quiet",
        shadow=shadow,
        shadow_ms=4 if shadow else 0,
    )
    clip = dict(start=16 * F, end=66 * F, **meta)
    event = dict(id=case["id"], sha256=case["sha256"], detected=1, clips=[clip])
    first = dict(
        text=text,
        model_id=binder.MODEL,
        latency_ms=1,
        compression_ratio=0.1,
        avg_logprob=-0.5,
        no_speech_prob=0.03,
    )
    row = dict(
        schema=case["schema"],
        id=case["id"],
        sha256=case["sha256"],
        samples=50 * F,
        clip=0,
        latency_ms=2,
        cpu_ms=1.0,
        reads=[first, dict(first, text=OFF)],
        reread_padding_ms=320,
        reread_ms=1,
        **meta,
    )
    columns = {
        "base": dict(name="base", left_ms=320, right_ms=320, text=shadow, latency_ms=8),
        **{name: dict(text=OFF, latency_ms=1, cpu_ms=1) for name in lab.sv.ENGINES},
    }
    return event, row, columns


@pytest.fixture
def grid(monkeypatch, tmp_path):
    banks, calls = {}, []
    for split, (n, delivered, paired) in SIZES.items():
        cases = {c["id"]: c for c in _manifest(split)}
        assert len(cases) == n
        events, rows, witnesses = [], [], {}
        for i, (key, case) in enumerate(cases.items()):
            if i < delivered:
                event, row, columns = _sample(case, 5 if i < paired else 1)
                rows.append(row)
                if i < paired:
                    witnesses[key] = columns
            else:
                event = dict(id=key, sha256=case["sha256"], detected=0, clips=[])
            events.append(event)
        banks[split] = cases, events, rows, witnesses

    def load(root, split):
        assert root == tmp_path and split in SIZES
        calls.append(split)
        return banks[split]

    monkeypatch.setattr(lab.sv, "load", load)
    # Pin the fixture's synthetic wave digests, independently of the scorer.
    monkeypatch.setattr(
        lab.journey,
        "MATRIX",
        "c0f73ad3e2d6faf880c1feca89b2a223d4cc273e7ea25b328bd7c7120dc9a9cb",
    )
    return tmp_path, banks, calls


def test_sealed_sv1_inputs(archive):
    rows = list(lab._bank(archive.root, archive.split))
    assert [c for c, _ in rows] == archive.packet.cases
    a, b, c = [v for _, v in rows]
    assert a["primary"] and not a["multi_rate"]
    assert b["absent"] and b["detected_without_command"]
    assert c["multi_rate"] and c["comparable"] and c["disagree"]
    archive.path.write_bytes(archive.path.read_bytes().replace(b"prueba", b"pruebo"))
    with pytest.raises(Invalid, match="^vp2_changed$"):
        list(lab._bank(archive.root, archive.split))


def test_full_counts_and_closed_output(grid):
    root, banks, calls = grid
    # A padded second Turbo reading and all SM1R substitutes still say OFF.
    banks["holdout"][2][12]["reads"][0]["text"] = "CANARY_SYNTH"
    result = lab.report(root)
    assert calls == list(SIZES)
    groups = result["groups"]
    assert [
        groups[g]["n"] for g in ("all", "request", "control", "f02", "off_plural")
    ] == [1204, 222, 982, 28, 8]
    assert [groups["control_" + g]["n"] for g in lab._CONTROLS] == [
        88,
        32,
        60,
        124,
        602,
        12,
        64,
    ]
    total = groups["all"]
    assert [
        total[k]
        for k in ("absent", "delivered", "primary", "multi_rate", "agree", "disagree")
    ] == [755, 449, 247, 202, 201, 1]
    assert total["ambiguous_unknown"] == total["missing_age"] == 449
    assert total["contested"] == total["leading_cut"] == 0
    assert [total[f + "_reference"] for f in lab._SURFACES] == [0, 0, 0, 8]
    plural = groups["off_plural"]
    assert [
        plural[k]
        for k in (
            "absent",
            "delivered",
            "multi_rate",
            "in578_off_primary",
            "in578_off_shadow",
            "in578_off_both_clear_quiet",
        )
    ] == [4, 4, 4, 3, 4, 3]
    assert groups["in578_off_pair"]["n"] == 3
    for split, expected in SIZES.items():
        g = result["by_split"][split]["all"]
        assert (g["n"], g["delivered"], g["multi_rate"]) == expected
    for name, counts in groups.items():
        for key, count in counts.items():
            assert type(count) is int and count >= 0
            assert count == sum(v[name][key] for v in result["by_split"].values())
    encoded = json.dumps(result)
    assert all(
        s not in encoded for s in ("CANARY_SYNTH", "Nexa", "holdout-0-", "sha256")
    )


def test_control_with_three_observable_vetoes_is_one_pair(grid):
    root, banks, _ = grid
    _, events, rows, columns = banks["guard"]
    row = rows[0]
    changes = dict(shadow=OFF, score=0.59, rms=0.0, solo=False)
    events[0]["clips"][0].update(changes)
    row.update(changes)
    row["reads"][0]["text"] = columns[row["id"]]["base"]["text"] = OFF
    groups = lab.report(root)["by_split"]["guard"]
    pair = groups["in578_off_pair"]
    assert groups["control_prohibition"]["in578_off_both"] == 1
    assert pair["n"] == pair["pair_zero_rms"] == pair["pair_below_060"] == 1
    assert pair["pair_contested"] == pair["pair_observed_veto"] == 1
    assert pair["pair_clear"] == pair["in578_off_both_clear"] == 0
    assert groups["request"]["in578_off_both"] == 0


@pytest.mark.parametrize(
    "name,text",
    [
        ("in577_1", "NEXA, ¿cómo está la luz del escritorio, por favor?"),
        ("in577_2", "Nexa, ¿me decís cómo está la luz del escritorio?"),
        ("in578_on", "Nexa, prendé las luces del escritorio."),
        ("in578_off", OFF),
    ],
)
def test_surface_is_word_agreement_not_routing(name, text):
    case = _manifest("guard")[0]
    event, row, _ = _sample(case)
    row["reads"][0]["text"] = text
    row["shadow"] = lab._SURFACES[name]
    facts = lab._facts(case, event, row)
    assert not facts["raw_agree"] and facts["agree"]
    assert facts[name + "_both_clear_quiet"] and not facts[name + "_reference"]
    assert sum(facts[f + "_both"] for f in lab._SURFACES) == 1
    row["reads"][0]["text"] = ""
    blank = lab._facts(case, event, row)
    assert blank["primary_empty"] and blank["multi_rate"] and blank[name + "_shadow"]
    assert not any(
        blank[k] for k in ("comparable", "agree", "disagree", name + "_both")
    )


def _step(number, bits):
    raw = struct.unpack("<I", struct.pack("<f", number))[0]
    return struct.unpack("<f", struct.pack("<I", raw + bits))[0]


@pytest.mark.parametrize(
    "field,bad,key",
    [
        ("rms", 0.0, "zero_rms"),
        ("score", _step(0.6, -1), "below_060"),
        ("avg_logprob", _step(-0.5, 1), "bad_logprob"),
        ("avg_logprob", 0.01, "bad_logprob"),
        ("no_speech_prob", _step(0.03, 1), "bad_silence"),
        ("compression_ratio", _step(0.1, -1), "bad_compression"),
        ("compression_ratio", _step(2, 1), "bad_compression"),
        ("solo", False, "contested"),
        ("leading_speech_cut", True, "leading_cut"),
    ],
)
def test_observed_veto_at_f32_boundaries(field, bad, key):
    case = _manifest("holdout")[12]
    event, row, _ = _sample(case)
    assert lab._facts(case, event, row)["in578_off_both_clear_quiet"]
    target = row if field in row else row["reads"][0]
    target[field] = bad
    facts = lab._facts(case, event, row)
    assert facts["pair_" + key] and facts["pair_observed_veto"]
    assert facts["in578_off_both"] and not facts["in578_off_both_clear"]
    assert facts["coverage"] and facts["ambiguous_unknown"]


@pytest.mark.parametrize("tail", ["continued", "unknown"])
def test_trim_and_tail_are_separate_from_device_cut(tail):
    case = _manifest("holdout")[12]
    event, row, _ = _sample(case)
    event["clips"][0].update(start=case["onset"] + 1, end=case["end"] - 1)
    row["command_tail"] = tail
    facts = lab._facts(case, event, row)
    assert facts["missing_start"] and facts["missing_end"] and not facts["coverage"]
    assert facts["tail_" + tail] and not facts["leading_cut"]
    assert facts["in578_off_both_clear"] and not facts["in578_off_both_clear_quiet"]


@pytest.mark.parametrize(
    "change,code",
    [
        ("reorder", "sv615_order"),
        ("rows", "sv615_delivery"),
        ("pair", "sv615_grid"),
        ("clip", "invalid_clip"),
        ("witness", "sv615_witness"),
        ("padding", "sv615_witness"),
        ("missing", "sv615_witness"),
        ("tail", "sv615_tail"),
        ("matrix", "sv615_matrix"),
    ],
)
def test_missing_or_mixed_evidence_aborts_entire_grid(grid, change, code):
    root, banks, _ = grid
    cases, events, rows, alters = banks["holdout"]
    last = alters[rows[45]["id"]]
    if change == "reorder":
        events.reverse()
    elif change == "rows":
        rows[-2:] = reversed(rows[-2:])
    elif change == "pair":
        alters.popitem()
    elif change == "clip":
        events[151]["clips"][0]["solo"] = False
    elif change == "witness":
        last["base"]["text"] = "SYNTHETIC_CANARY"
    elif change == "padding":
        last["base"]["left_ms"] = 320.0
    elif change == "missing":
        del last["nano"]
    elif change == "tail":
        events[151]["clips"][0]["command_tail"] = rows[-1]["command_tail"] = "new"
    else:
        list(cases.values())[-1]["seed"] += 1
    with pytest.raises(Invalid, match=f"^{code}$"):
        lab.report(root)
