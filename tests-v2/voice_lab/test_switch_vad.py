"""Synthetic IN614 bank snapshots and exact FJ1 crop matches, without ASR."""

from copy import deepcopy
from itertools import combinations, product

import numpy as np
import pytest

from corpus import FRAME as F
from experiment import Invalid
from hybrid_run import encode, sha
import switch_journey as runner
from switch_vad import _coverage, assess
import test_switch_signal as fixtures

grid, trial, sample = fixtures.grid, fixtures.trial, fixtures.sample


def _score(s):
    before = deepcopy((s.case, s.row))
    result = assess(s.root, s.case, s.row)
    assert (s.case, s.row) == before
    assert all(type(v) in (bool, int) and v >= 0 for v in result.values())
    assert (
        sum(
            result[k] for k in ("no_publication", "ambient_only", "mixed", "other_only")
        )
        == 1
    )
    assert result["publication_n"] == sum(
        result[k] for k in ("ambient_n", "follow_up_n", "command_n")
    )
    for prefix, total in (("", "publication_n"), ("ambient_", "ambient_n")):
        assert result[total] == sum(
            result[prefix + k + "_n"]
            for k in ("unique", "absent", "ambiguous", "unaligned")
        )
    return result


def _replace(s, *publications):
    """Use the actual synthetic track. Preserve event order, even if not temporal."""
    raw = np.frombuffer(s.wav.read_bytes(), "<i2", offset=44)
    pcm = raw.astype("<f4") / np.float32(32768)
    events = s.row["events"]
    template = events[1]
    del events[1:]
    for i, (kind, lo, hi) in enumerate(publications):
        event = deepcopy(template)
        clip = pcm[lo * F : hi * F]
        event["body"].update(
            id=str(i), kind=kind, samples=len(clip), pcm_sha256=sha(clip.tobytes())
        )
        events.append(event)


@pytest.mark.parametrize("kind", [None, 1, 2, 3, 4, 5])
def test_publications_and_fj1_command_denominators_remain_distinct(sample, kind):
    r = _score(sample(kind=kind))
    assert r["no_publication"] is (kind is None)
    assert r["ambient_only"] is (kind == 2)
    assert r["other_only"] is (kind in (1, 3, 4, 5))
    assert r["follow_up_n"] == int(kind == 3)
    assert r["command_n"] == int(kind in (1, 4, 5))
    assert r["single_full"] is r["union_full"] is (kind is not None)
    assert r["ambient_single_full"] is (kind == 2)
    assert not (r["split_full"] or r["end_lost"] or r["onset_lost"])
    assert not {"success", "admitted", "effect", "text", "id"} & r.keys()


@pytest.mark.parametrize(
    "index,named,marked,body",
    [
        (12, True, False, False),
        (13, True, False, False),
        (15, True, False, False),
        (14, True, True, True),
        (30, True, True, True),
        (46, True, True, True),
        (62, False, False, True),
        (78, False, False, True),
        (94, False, False, False),
    ],
)
def test_only_a_separately_synthesized_nexa_has_its_own_interval(
    sample, index, named, marked, body
):
    r = _score(sample(index, kind=2, lo=0, hi=65 * F))
    assert r["named"] is named
    assert r["name_marked"] is r["name_single_full"] is marked
    assert r["body_marked"] is r["body_union_full"] is body
    assert r["name_samples"] == r["name_covered_samples"] == (10 * F if marked else 0)
    assert not (r["name_onset_lost"] or r["name_end_lost"])
    assert r["ambient_parts_full"] is marked


@pytest.mark.parametrize(
    "lo,hi,onset,end,covered",
    [
        (20, 30, False, False, 0),
        (57, 70, False, False, 0),
        (30, 40, True, False, 10),
        (47, 57, False, True, 10),
        (31, 56, False, False, 25),
        (30, 57, True, True, 27),
    ],
)
def test_half_open_phrase_and_independent_attack_and_tail(
    sample, lo, hi, onset, end, covered
):
    r = _score(sample(14, kind=2, lo=lo * F, hi=hi * F))
    assert r["onset_covered"] is onset and r["onset_lost"] is not onset
    assert r["end_covered"] is end and r["end_lost"] is not end
    assert r["ambient_covered_samples"] == covered * F
    assert r["name_union_full"] is onset and r["body_union_full"] is end


def test_partial_frames_count_only_the_intersection(sample):
    r = _score(sample(2, kind=2, lo=31 * F, hi=58 * F))
    assert r["onset_lost"] and r["name_onset_lost"] and r["name_end_covered"]
    assert r["name_covered_samples"] == 9 * F + F // 2
    assert r["covered_samples"] == r["samples"] - F // 2


def test_disjoint_spoken_pieces_leave_the_seven_frame_pause_uncovered(sample):
    s = sample(14, kind=2)
    _replace(s, (2, 47, 58), (2, 25, 40))
    r = _score(s)
    assert r["ambient_parts_full"] and r["ambient_only"]
    assert r["ambient_onset_covered"] and r["ambient_end_covered"]
    assert r["covered_samples"] == 20 * F and r["samples"] == 27 * F
    assert not (r["union_full"] or r["single_full"] or r["split_full"])


@pytest.mark.parametrize("join", [34, 35, 37])
def test_touching_overlapping_or_gapped_duplicates_do_not_fill_an_internal_hole(
    sample, join
):
    s = sample(14, kind=2)
    _replace(s, (2, join, 58), (2, 25, 35), (2, 25, 35))
    r = _score(s)
    assert r["unique_n"] == 3 and r["localized"]
    assert r["name_split_full"] is r["split_full"] is r["union_full"] is (join <= 35)
    assert r["covered_samples"] == (27 - max(0, join - 35)) * F
    assert not (r["single_full"] or r["onset_lost"] or r["end_lost"])


def test_half_open_union_matches_a_sample_set_for_all_small_intervals():
    spans = tuple(combinations(range(7), 2))
    for a, b, (lo, hi) in product(spans, repeat=3):
        ref = set(range(lo, hi))
        x, y = set(range(*a)), set(range(*b))
        hits = ref & (x | y)
        r = _coverage(sorted((a, b)), True, (lo, hi))
        assert r["covered_samples"] == len(hits)
        assert r["onset_covered"] is (lo in hits)
        assert r["end_covered"] is (hi - 1 in hits)
        assert r["single_full"] is (ref <= x or ref <= y)
        assert r["union_full"] is (ref == hits)
        assert r["split_full"] is (hits == ref and bool(ref - x) and bool(ref - y))


def test_command_completing_a_split_cannot_be_credited_to_ambient(sample):
    s = sample(14, kind=2)
    _replace(s, (2, 25, 40), (1, 40, 60))
    r = _score(s)
    assert r["mixed"] and r["command_n"] == r["ambient_n"] == 1
    assert r["split_full"] and r["ambient_name_single_full"]
    assert r["ambient_end_lost"] and not r["ambient_union_full"]


@pytest.mark.parametrize("fault", ["absent", "ambiguous", "unaligned"])
def test_unresolved_publication_cannot_prove_loss_or_fill_a_gap(sample, fault):
    s = sample(14, kind=2, lo=25 * F, hi=40 * F, repeat=fault == "ambiguous")
    _replace(s, (2, 25, 40), (2, 47, 60))
    first = s.row["events"][1]["body"]
    if fault == "absent":
        first["room"] = "living"
    if fault == "unaligned":
        first["samples"] -= F // 2
    r = _score(s)
    assert r[fault + "_n"] == r["unique_n"] == 1
    assert r["end_covered"] and r["body_single_full"]
    assert not (
        r["localized"] or r["onset_lost"] or r["onset_covered"] or r["union_full"]
    )


@pytest.mark.parametrize(
    "field,value",
    [
        ("kind", 0),
        ("kind", 6),
        ("kind", True),
        ("kind", 2.0),
        ("samples", -1),
        ("samples", True),
        ("rate", 8_000),
        ("pcm_sha256", "canary"),
    ],
)
def test_reject_invalid_even_on_last_publication_without_external_values(
    sample, field, value
):
    s = sample(14, kind=2)
    _replace(s, (2, 25, 60), (2, 60, 70))
    s.row["events"][-1]["body"][field] = value
    with pytest.raises(Invalid) as exc:
        assess(s.root, s.case, s.row)
    assert "canary" not in str(exc.value)


@pytest.mark.parametrize("field", ["prefix_end", "body_onset", "end"])
def test_even_a_resigned_fixture_needs_valid_marks(sample, monkeypatch, field):
    s = sample(14, kind=None)
    s.case[field] = s.case["onset"]
    lines = s.manifest.read_bytes().splitlines(keepends=True)
    lines[14] = encode(s.case)
    monkeypatch.setattr(runner, "BANK", fixtures._publish(s.manifest, b"".join(lines)))
    with pytest.raises(Invalid, match="^(in614_gap|ba15_geometry)$"):
        assess(s.root, s.case, s.row)


def test_empty_delivery_still_binds_case_and_wave(sample):
    s = sample(kind=None)
    s.row["case"]["initial"] = "off_off"
    with pytest.raises(Invalid, match="^fj622_condition$"):
        assess(s.root, s.case, s.row)
    s.row["case"]["initial"] = "on_off"
    s.wav.write_bytes(s.wav.read_bytes()[:-2])
    with pytest.raises(Invalid):
        assess(s.root, s.case, s.row)
