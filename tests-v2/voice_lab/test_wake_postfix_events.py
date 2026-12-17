"""WE5. Small exact S16 fixtures and a synthetic in-memory inventory."""

from dataclasses import replace
import hashlib
from itertools import product
import json
import struct

import pytest

from experiment import Invalid
import wake_postfix_events as lab

F = 1280


def _sha(raw):
    return hashlib.sha256(raw).hexdigest()


def _bits(value):
    return int.from_bytes(struct.pack("<f", value), "little")


def _below(value):
    return struct.unpack("<f", struct.pack("<I", _bits(value) - 1))[0]


def _sample(
    *,
    n=24,
    item=0,
    profile=0,
    vad=None,
    amplitude=None,
    primary=(),
    bank=(),
    add=(),
    remove=(),
    published=False,
    **report,
):
    key = f"blind-40-{item:03d}-{profile}"
    vad = {5: 0.35} if vad is None else vad
    raw, pcm = bytearray(), bytearray()
    pins, scores, actual, trace = [], [], [], []
    for i in range(n):
        level = (amplitude or {}).get(i, i + 70)
        if isinstance(level, tuple):
            raw.extend(struct.pack("<1280h", *level))
            frame = struct.pack("<1280f", *(v / 32768 for v in level))
            level = (sum(x * x for x in level) / F) ** 0.5
        else:
            raw.extend(struct.pack("<h", level) * F)
            frame = struct.pack("<f", level / 32768) * F
        pins.append(_sha(frame))
        pcm.extend(frame)
        p, b, v = 0.4 if i in primary else 0, 0.55 if i in bank else 0, vad.get(i, 0)
        post = 0.55 if i in add else 0 if i in remove else b
        actual.append([p, b, 1.25])
        scores.append(
            dict(
                primary=_bits(p),
                bank=_bits(b),
                vad=_bits(v),
                probe=_bits(0.99),
                native_wake_ms=_bits(1.25),
            )
        )
        trace.append(list(map(_bits, (p, b, v, abs(level) / 32768, b, post))))
    pin = _sha(b"wav" + raw)
    case = dict(
        id=key,
        sha256=pin,
        split="blind",
        suite="ba15",
        clipped=0,
        item=item,
        pair=item % 12,
        voice_index=0,
        category=lab.CATEGORIES[item // 12],
        profile=lab.PROFILES[profile],
        request=item < 12,
        onset=4 * F,
        end=n * F,
        samples=n * F,
        text="SENTINEL",
    )
    event = dict(
        id=key,
        sha256=pin,
        frames=n,
        trace=actual,
        detected=int(published),
        clips=[dict(shadow="SENTINEL")] if published else [],
    )
    record = dict(
        signal=dict(id=key, wav=pin, pcm=_sha(pcm), frames=pins),
        scores=scores,
    )
    row = dict(
        id=key,
        sha256=pin,
        pcm=_sha(pcm),
        frames=n,
        anchor=5,
        eligible=True,
        trace=trace,
        first=None,
        post_first=None,
        combined_first=None,
        new=False,
        lost=False,
        earlier=False,
        exposed=False,
    )
    row.update(report)
    return row, case, event, record, bytes(raw)


def _gain(**kw):
    return _sample(add=(15,), post_first=15, combined_first=15, new=True, **kw)


@pytest.mark.parametrize(
    "vad,amplitude,anchor,why",
    [
        ({}, {}, None, "no_anchor"),
        ({5: _below(0.35)}, {}, None, "no_anchor"),
        ({5: 0.35}, {5: 65}, None, "no_anchor"),
        ({5: 0.35}, {5: -66}, 5, None),
        ({0: 0.35, 6: 0.4}, {}, 0, "short_history"),
        ({4: 0.35, 12: 0.6}, {}, 4, "short_history"),
        ({0: 0.20, 5: 0.35, 14: 0.8}, {}, 5, "prior_vad"),
        ({4: 0.20, 5: 0.35}, {}, 5, "prior_vad"),
        ({0: _below(0.20), 5: 0.35}, {}, 5, None),
        ({0: 0.3, 6: 0.35}, {}, 6, None),
        ({2: 0.5, 5: 0.35}, {2: 0}, 5, "prior_vad"),
    ],
)
def test_anchor_requires_both_heads_and_never_retries(vad, amplitude, anchor, why):
    data = _sample(vad=vad, amplitude=amplitude, anchor=anchor, eligible=why is None)
    w = lab.validate(*data)
    assert (w.anchor, w.abstention) == (anchor, why)
    assert w.replaced == (5 if why is None else 0)
    if why:
        data[0]["trace"][15][-1] = _bits(0.1)
        with pytest.raises(Invalid, match="we5_outside"):
            lab.validate(*data)


@pytest.mark.parametrize("n,available", [(6, 0), (15, 0), (16, 1), (19, 4), (20, 5)])
def test_partial_intervention_does_not_change_eligibility_or_pad(n, available):
    w = lab.validate(*(_gain(n=n) if available else _sample(n=n)))
    cell = lab._cell([w])
    assert cell["eligible"] == 1 and cell["replaced_frames"] == available
    assert cell["eligible_empty"] == int(not available)
    assert cell["truncated"] == int(0 < available < 5)


@pytest.mark.parametrize("frame", [0, 4, 5, 14, 20, 23])
def test_post_outside_the_exact_five_frames_is_bitwise_identical(frame):
    data = _sample()
    data[0]["trace"][frame][-1] = _bits(-0.0)
    with pytest.raises(Invalid, match="we5_outside"):
        lab.validate(*data)


@pytest.mark.parametrize(
    "tail,offset",
    [((157, 110, 195, 178), -1), ((167, 111, 195, 168), 0)],
)
def test_rms_adjacent_binary32_values_come_from_real_s16_energy(tail, offset):
    # Sum of squares 5,497,558 or 5,497,559; only the latter reaches the
    # inclusive binary32 threshold. Both fixtures have the same VAD vote.
    samples = (65,) * (F - 4) + tail
    data = _sample(
        amplitude={5: samples}, anchor=None if offset else 5, eligible=not offset
    )
    assert data[0]["trace"][5][3] == _bits(0.002) + offset
    assert lab.validate(*data).replaced == (0 if offset else 5)


def test_both_edges_can_change_and_trigger_inclusive_crossings():
    data = _sample(add=(15, 19), post_first=15, combined_first=15, new=True)
    w = lab.validate(*data)
    assert w.extra == (15, 19) and w.bank_added == 2
    data[0]["trace"][15][-1] -= 1
    with pytest.raises(Invalid, match="we5_post_first"):
        lab.validate(*data)
    data[0].update(post_first=19, combined_first=19)
    assert lab.validate(*data).extra == (19,)


def test_primary_threshold_first_frame_and_bank_threshold_are_binary32():
    data = _sample(primary=(0,), bank=(1,), first=0, post_first=0, combined_first=0)
    wave = lab.validate(*data)
    assert wave.primary and wave.bank and wave.first == 0
    row, _, event, record, _ = data
    for j, field, cutoff in [(0, "primary", 0.40), (1, "bank", 0.55)]:
        event["trace"][j][j] = _below(cutoff)
        record["scores"][j][field] -= 1
        row["trace"][j][j] -= 1
    row["trace"][1][4:] = [_bits(_below(0.55))] * 2
    row.update(first=None, post_first=None, combined_first=None)
    assert lab.validate(*data).first is None


@pytest.mark.parametrize("field", sorted(lab.FIELDS))
def test_every_native_field_is_required(field):
    data = _sample()
    del data[0][field]
    with pytest.raises(Invalid, match="we5_fields"):
        lab.validate(*data)


@pytest.mark.parametrize(
    "field,bad",
    [
        ("unknown", "SENTINEL"),
        ("id", "other"),
        ("pcm", "0" * 64),
        ("sha256", "0" * 64),
        ("frames", 24.0),
        ("frames", 23),
        ("anchor", 6),
        ("anchor", 5.0),
        ("eligible", 1),
        ("eligible", False),
        ("first", 0),
        ("post_first", None),
        ("post_first", 15.0),
        ("combined_first", 16),
        ("new", 1),
        ("new", False),
        ("lost", True),
        ("earlier", True),
        ("exposed", True),
        ("trace", []),
    ],
)
def test_rejects_relabelled_and_mistyped_rows(field, bad):
    data = _gain()
    data[0][field] = bad
    with pytest.raises(Invalid) as exc:
        lab.validate(*data)
    assert "SENTINEL" not in str(exc.value)


@pytest.mark.parametrize("field", ["anchor", "first", "post_first", "combined_first"])
def test_false_is_never_index_zero(field):
    data = _sample(
        primary=(0,),
        vad={0: 0.5},
        anchor=0,
        eligible=False,
        first=0,
        post_first=0,
        combined_first=0,
    )
    lab.validate(*data)
    data[0][field] = False
    with pytest.raises(Invalid, match="we5_" + field):
        lab.validate(*data)


@pytest.mark.parametrize("column", range(6))
def test_each_head_is_bound_to_cache_waveform_or_negative_control(column):
    data = _sample()
    data[0]["trace"][14][column] += 1
    with pytest.raises(Invalid, match="we5_reference|we5_control|we5_outside"):
        lab.validate(*data)


@pytest.mark.parametrize(
    "bad",
    [
        False,
        0.0,
        None,
        -1,
        2**32,
        _bits(-0.01),
        _bits(1.01),
        _bits(float("nan")),
        _bits(float("inf")),
    ],
)
def test_mutable_post_is_a_finite_binary32_probability(bad):
    data = _sample()
    data[0]["trace"][15][5] = bad
    with pytest.raises(Invalid):
        lab.validate(*data)


@pytest.mark.parametrize(
    "bad",
    [
        lambda a: a[0]["trace"][15].append(0),
        lambda a: a[0]["trace"].pop(),
        lambda a: a[0]["trace"][15].__setitem__(0, False),
        lambda a: a[0]["trace"][15].__setitem__(4, _bits(-0.0)),
        lambda a: a[1].update(clipped=1),
        lambda a: a[1].update(request=1),
        lambda a: a[1].update(category="quoted"),
        lambda a: a[1].update(pair=1),
        lambda a: a[1].update(onset=-1),
        lambda a: a[2].update(sha256="SENTINEL"),
        lambda a: a[2]["trace"][10].__setitem__(2, 1.35),
        lambda a: a[3]["scores"][5].update(vad=_bits(0.36)),
        lambda a: a[3]["scores"][0].update(primary=_bits(0.1)),
        lambda a: a[3]["scores"][0].update(probe=_bits(float("nan"))),
        lambda a: a[3]["signal"]["frames"].reverse(),
        lambda a: a[3]["signal"].update(pcm="SENTINEL"),
        lambda a: a.__setitem__(4, bytes(len(a[4]))),
        lambda a: a.__setitem__(4, a[4][:-2]),
    ],
)
def test_corrupt_source_cannot_look_like_an_abstention(bad):
    data = list(_sample())
    bad(data)
    with pytest.raises(Invalid) as exc:
        lab.validate(*data)
    assert "SENTINEL" not in str(exc.value)


def test_control_exposure_ignores_earlier_and_simultaneous_primary_hits():
    data = _sample(
        item=12,
        primary=(3, 15),
        add=(15, 18),
        exposed=True,
        first=3,
        post_first=3,
        combined_first=3,
    )
    w = lab.validate(*data)
    assert w.extra == (18,) and w.bank_added == 2
    assert lab._cell([w])["exposed"] == 1
    data[0]["exposed"] = False
    with pytest.raises(Invalid, match="we5_exposed"):
        lab.validate(*data)


@pytest.mark.parametrize(
    "onset,end,expected",
    [
        (16 * F, 17 * F, "premature"),
        (16 * F - 1, 17 * F, "timely"),
        (F, 6 * F, "timely"),
        (F, 6 * F - 1, "late"),
    ],
)
def test_exclusive_frame_end_controls_both_timing_boundaries(onset, end, expected):
    data = _gain()
    data[1].update(onset=onset, end=end)
    w = lab.validate(*data)
    assert w.timing(15) == expected
    stats = lab._cell([w])
    assert stats["post_first"][expected] == 1
    assert stats["new_timely"] == int(expected == "timely")


def _inventory(*overrides):
    # Expand two in-memory validated fixtures into the frozen BA15 shape.
    base = {n: lab.validate(*_sample(n=n)) for n in (124, 125)}
    result = {}
    for i, (v, item, p) in enumerate(product(range(4), range(72), range(4))):
        key = f"blind-{40+v}-{item:03d}-{p}"
        result[key] = replace(
            base[125 if i < 501 else 124],
            key=key,
            voice=v,
            category=lab.CATEGORIES[item // 12],
            pair=item % 12,
            profile=lab.PROFILES[p],
        )
    for data in overrides:
        w = lab.validate(*data)
        assert result[w.key].frames == w.frames
        result[w.key] = w
    return result


def test_one_pass_strata_and_no_individual_records_or_claims():
    waves = _inventory(
        _gain(n=125),
        _sample(
            n=125, profile=1, bank=(18,), first=18, post_first=18, combined_first=18
        ),
        _sample(
            n=125,
            profile=2,
            primary=(0,),
            first=0,
            post_first=0,
            combined_first=0,
            published=True,
        ),
        _sample(
            n=125, profile=3, primary=(0,), first=0, post_first=0, combined_first=0
        ),
    )
    result = lab.summarize(waves)
    assert not result["discarded"] and result["blocked_by"] == []
    assert result["all"]["frames"] == 143349
    assert result["all"]["n"] == 1152
    assert result["requests"]["n"] == 192 and result["controls"]["n"] == 960
    assert result["off_literal"]["n"] == 16
    assert result["off_literal_continuous"]["n"] == 8
    assert (
        result["by_initial"]["no_crossing"]["off_literal_continuous"]["new_timely"] == 1
    )
    for group in ("published", "rate_only_undetected", "other_unpublished"):
        assert result["by_initial"][group]["off_literal"]["n"] == 1
    for field in ("by_voice", "by_initial", "by_profile"):
        assert sum(s["all"]["n"] for s in result[field].values()) == 1152
        assert sum(s["off_literal"]["n"] for s in result[field].values()) == 16
    assert all(r["n"] == 192 for r in result["by_category"].values())
    assert result["synthetic_only"] and not result["production_authorized_by_report"]
    assert (
        not result["independent_validation"] and not result["physical_actions_measured"]
    )
    encoded = json.dumps(result, allow_nan=False)
    assert all(x not in encoded for x in ("blind-", "SENTINEL", "sha256", "trace"))


@pytest.mark.parametrize("profile,item", [(2, 0), (3, 0), (0, 1)])
def test_pause_overlap_or_other_requests_never_satisfy_the_target(profile, item):
    result = lab.summarize(_inventory(_gain(n=125, profile=profile, item=item)))
    assert result["all"]["new_timely"] == 1
    assert result["blocked_by"] == ["no_timely_continuous_literal_gain"]


def test_exposure_veto_even_if_primary_masks_every_added_frame():
    control = _sample(
        n=125,
        item=60,
        primary=(15,),
        add=(15,),
        first=15,
        post_first=15,
        combined_first=15,
        exposed=True,
    )
    result = lab.summarize(_inventory(_gain(n=125, profile=1), control))
    assert result["blocked_by"] == ["exposed_control"]
    cell = result["by_category"]["omitted"]
    assert cell["bank_added_frames"] == cell["exposed"] == 1
    assert cell["extra_frames"] == cell["earlier"] == cell["new"] == 0


def test_delayed_or_premature_gain_does_not_satisfy_the_target():
    late, early = _gain(n=125), _gain(n=125, profile=1)
    late[1]["end"] = 6 * F - 1
    early[1]["onset"] = 16 * F
    result = lab.summarize(_inventory(late, early))
    assert result["blocked_by"] == [
        "new_premature",
        "no_timely_continuous_literal_gain",
    ]
    cell = result["off_literal_continuous"]
    assert cell["new"] == 2 and cell["new_timely"] == 0
    assert cell["post_first"]["late"] == cell["new_premature_first"] == 1


def test_regressions_survive_a_timely_gain_and_the_union():
    earlier = _sample(
        n=125,
        item=12,
        primary=(20,),
        add=(15,),
        first=20,
        post_first=15,
        combined_first=15,
        earlier=True,
        exposed=True,
    )
    lost = _sample(
        n=125, item=1, bank=(15,), remove=(15,), first=15, combined_first=15, lost=True
    )
    later = _sample(
        n=125,
        item=2,
        bank=(16,),
        remove=(16,),
        add=(17,),
        first=16,
        post_first=17,
        combined_first=16,
    )
    shared = _sample(
        n=125, item=3, primary=(1,), add=(16,), first=1, post_first=1, combined_first=1
    )
    shared[1]["onset"] = 17 * F
    result = lab.summarize(_inventory(_gain(n=125), earlier, lost, later, shared))
    assert result["discarded"]
    assert result["blocked_by"] == [
        "earlier_control",
        "exposed_control",
        "new_premature",
        "request_delayed",
        "request_lost",
    ]
    assert result["all"]["new_premature_first"] == 0
    assert result["all"]["extra_premature_frames"] == 1
    assert (
        result["requests"]["combined_first"]["absent"] + 1
        == result["requests"]["post_first"]["absent"]
    )
    assert result["requests"]["bank_removed_frames"] == 2


@pytest.mark.parametrize("bad", ["loss", "swap", "duplicate", "frames"])
def test_rejects_partial_permuted_or_repeated_passes(bad):
    waves = _inventory()
    key, second = list(waves)[:2]
    if bad == "loss":
        del waves[key]
    elif bad == "swap":
        waves[key] = waves.pop(key)
    elif bad == "duplicate":
        waves[key] = waves[second]
    else:
        waves[key] = replace(waves[key], frames=123)
    with pytest.raises(Invalid):
        lab.summarize(waves)
