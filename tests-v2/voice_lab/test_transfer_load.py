"""FT61-V. Generated frame rows and reader receipts, no I/O or models."""

from copy import deepcopy
from random import Random

import pytest

from experiment import Invalid
import function_journey as fj
from hybrid_run import encode, sha
import journey_inputs
from test_boundary_trace import _manifest
from test_transfer_score import FAKE
from test_transfer_timing import fixture, parts
import transfer_load as load
import transfer_timing as clock


def _read(text, tokens=None, truncated=False):
    status = "truncated" if truncated else "ok" if text.strip() else "empty"
    return dict(text=text, status=status, tokens=tokens)


def _inputs(cases, frames):
    views = {}
    markers = {}
    for name in clock.PRESETS:
        column = []
        for i, seq in enumerate(frames.values()):
            clips = parts(seq, name)
            for p in clips:
                # Deliberately reuse the identical first input on two waves.
                index = 0 if i == 4 else i
                p["key"] = sha(encode((index, p["start"], p["end"])))
                markers[p["key"]] = index
            column.append(clips)
        views[name] = column
    texts = ["¿Néxa, sintético?", "Nexa", "Nexa_otro"]
    reverse = ["", "antes Nexa", "NEXA"]
    reads = dict(
        turbo=tuple(
            {k: _read(sel[i % 3]) for k, i in markers.items()}
            for sel in (texts, reverse)
        ),
        q17=tuple(
            {
                k: _read("Nexa", 64, True) if i == 1 else _read("", 1)
                for k, i in markers.items()
            }
            for _ in range(2)
        ),
    )
    return cases, views, frames, reads


@pytest.fixture
def sample(monkeypatch):
    # Short [1,8) and [9,16) close at 12 and 20. Pause has one [0,18).
    seqs = [
        fixture((4, 5, 12, 13), 32, primary={4: clock.PRIMARY_MIN}, probe={2: 1.0}),
        fixture(range(166), 166, probe={3: clock.PROBE_MIN}, primary={20: 1.0}),
        fixture(range(80), 80),
        fixture((), 22),
        fixture((4, 5), 24, bank={3: clock.BANK_MIN}),
    ]
    frames = {f"synthetic-{i}": seq for i, seq in enumerate(seqs)}
    cases = {
        k: dict(
            id=k,
            request=i in (0, 3),
            named=i != 2,
            samples=len(seq) * clock.F,
            split="holdout" if i in (1, 2, 3) else "tune",
        )
        for i, (k, seq) in enumerate(frames.items())
    }
    monkeypatch.setattr(clock.transcripts, "_cases", lambda cases: list(cases.values()))
    return _inputs(cases, frames)


def test_exact_exposure_partition_and_union_on_the_two_clocks(sample):
    before = encode(sample)
    result = load.report(*sample)
    assert encode(sample) == before
    assert result["rooms"] == [1, 2, 3, 4]
    assert result["synthetic_only"] and not result["production_authorized_by_report"]
    group = result["views"]["short"]["all"]
    assert (
        group["waves"],
        group["absent"],
        group["multiple"],
        group["max_windows"],
    ) == (5, 1, 2, 3)
    assert group["exposure_ms"] == 324 * 80
    first, later, total = (group[key]["any"] for key in ("first", "later", "all"))
    assert [(a["calls"], a["pcm_ms"]) for a in (first, later, total)] == [
        (4, 174 * 80),
        (3, 93 * 80),
        (7, 267 * 80),
    ]
    assert total["duration_ms"] == dict(n=7, p50=560, p95=6400, p99=6400, max=6400)
    assert total["overlap_ms"] == 3 * 80
    assert (
        total["occupied_ms"]
        == 276 * 80
        == first["occupied_ms"] + later["occupied_ms"] - 240
    )
    for i in range(4):
        assert total["calls_per_hour"][i] == pytest.approx(7 * 45000 * (i + 1) / 324)
        assert total["pcm_seconds_per_hour"][i] == pytest.approx(
            267 * 3600 * (i + 1) / 324
        )
        assert total["occupied_room_seconds_per_hour"][i] == pytest.approx(
            276 * 3600 * (i + 1) / 324
        )
    assert group["after_cap"]["calls"] == group["after_cap"]["contiguous"] == 2
    assert group["after_cap"]["pcm_ms"] == 86 * 80
    opened = group["all"]["open"]
    assert (opened["cap"], opened["eof"], opened["cap_eof"]) == (2, 1, 1)
    assert group["first"]["open"]["cap"] == 1
    assert group["first"]["open"]["cap_eof"] == 1
    pause = result["views"]["pause"]["all"]
    assert pause["all"]["any"]["calls"] == 6
    assert pause["all"]["any"]["overlap_ms"] == 0
    assert pause["first"]["closed"]["pcm_ms"] == (18 + 10) * 80


def test_pulse_partition_does_not_borrow_late_or_duplicate_evidence(sample):
    groups = load.report(*sample)["views"]["short"]
    pulse = groups["all"]["pulse"]
    assert pulse["regular"]["closed"]["calls"] == 2
    assert pulse["regular"]["any"]["pcm_ms"] == 14 * 80
    assert pulse["probe_extra"]["open"]["calls"] == 1
    assert pulse["neither"]["any"]["calls"] == 1
    assert groups["holdout"]["waves"] == 3
    assert groups["holdout_addressed_control"]["first"]["open"]["calls"] == 1
    assert groups["holdout_unaddressed_control"]["first"]["open"]["calls"] == 1
    missing = groups["holdout_request"]
    assert missing["exposure_ms"] == 22 * 80 and missing["absent"] == 1
    assert missing["all"]["any"]["duration_ms"] == dict(
        n=0, p50=None, p95=None, p99=None, max=None
    )
    assert missing["all"]["any"]["calls_per_hour"] == [0.0] * 4


def test_fixed_and_conditional_count_same_wave_multiplicity_and_direction(sample):
    groups = load.report(*sample)["views"]["short"]
    group = groups["all"]
    for copies in range(2, 7):
        fixed = group["fixed"][str(copies)]
        assert fixed["first"]["calls"] == copies * 4
        assert fixed["first_closed"]["calls"] == copies * 2
        assert fixed["all"]["calls"] == copies * 7
        assert fixed["all"]["pcm_ms"] == copies * 267 * 80
        assert fixed["all_closed"]["pcm_ms"] == copies * 21 * 80
    cond = group["conditional"]
    forward = cond["turbo"]["forward"]
    assert forward["first"]["second"]["calls"] == 3
    assert forward["first"]["second"]["pcm_ms"] == (7 + 80 + 7) * 80
    assert forward["first"]["total"]["calls"] == 7
    assert forward["first"]["total"]["pcm_ms"] == (174 + 94) * 80
    assert forward["first_closed"]["second"]["calls"] == 2
    reverse = cond["turbo"]["reverse"]["first"]
    assert (reverse["empty"], reverse["other"], reverse["second"]["calls"]) == (2, 1, 1)
    assert reverse["total"]["pcm_ms"] == (174 + 80) * 80
    other = cond["q17"]["forward"]["first"]
    assert (other["truncated"], other["empty"], other["second"]["calls"]) == (1, 3, 0)
    assert other["total"] == cond["q17"]["reverse"]["first"]["total"]
    assert (
        groups["addressed_control"]["conditional"]["turbo"]["forward"]["first"][
            "second"
        ]["calls"]
        == 2
    )


@pytest.mark.parametrize(
    "text,named",
    [
        ("Nexa", True),
        ("   ¡NE\u0301XA!", True),
        ("NEXA-uno", True),
        ("otra Nexa", False),
        ("Nexa_otro", False),
        ("Nexas", False),
        ("Nexa猫", False),
        ("nexia", False),
        ("猫 Nexa", False),
        ("...", False),
    ],
)
def test_only_exact_first_word_triggers(text, named):
    assert (load._mark(_read(text)) == "initial") is named


def test_labels_do_not_gate_and_later_cannot_rescue_a_second_read(sample):
    cases, views, _, readings = sample

    def group():
        return load.report(*sample)["views"]["short"]["all"]

    baseline = group()
    for c in cases.values():
        c["request"] = not c["request"]
        c["named"] = not c["named"]
    assert group() == baseline
    for row in views["short"]:
        for p in row[1:]:
            readings["turbo"][0][p["key"]] = _read("otra")
    assert group() == baseline


def test_closed_wins_exact_cap_and_eof_tie_and_counts_after_a_gap(sample):
    cases, _, frames, _ = sample
    for i, seq in enumerate(
        (fixture(range(74), 80), fixture((*range(80), 90, 91), 110))
    ):
        key = list(cases)[i]
        frames[key] = seq
        cases[key]["samples"] = len(seq) * clock.F
    result = load.report(*_inputs(cases, frames))["views"]
    tie = result["short"]["request"]["first"]
    assert tie["closed"]["calls"] == 1 and tie["open"]["calls"] == 0
    assert tie["closed"]["occupied_ms"] == 80 * 80
    assert result["pause"]["request"]["first"]["open"]["cap_eof"] == 1
    after = result["short"]["all"]["after_cap"]
    assert after["calls"] == 1 and after["contiguous"] == 0


def test_synthetic_fj1_matrix_all_six_engines_no_identifying_outputs(monkeypatch):
    cases, info = fj._matrix(c for s in fj.SPLITS for c in _manifest(s))
    assert info["matrix_sha256"] == FAKE
    monkeypatch.setattr(journey_inputs, "MATRIX", FAKE)
    frames = {k: fixture((30, 31), c["samples"] // clock.F) for k, c in cases.items()}
    batch = _inputs(cases, frames)
    readers = batch[3]
    for name in load.NAMES:
        readers.setdefault(name, deepcopy(readers["turbo"]))
    before = encode(batch)
    report = load.report(*batch)
    assert encode(batch) == before
    raw = encode(report)
    for private in (
        next(iter(cases)),
        next(iter(readers["turbo"][0])),
        "Nexa",
        "sintético",
        "nexa_otro",
        "sha256",
    ):
        assert private.encode() not in raw
    for profile, expected in (("short", 7), ("pause", 12)):
        groups = report["views"][profile]
        assert groups["all"]["waves"] == 1204
        assert groups["all"]["first"]["any"]["pcm_ms"] == expected * 1204 * 80
        assert groups["all"]["later"]["any"]["calls"] == 0
        assert groups["request"]["waves"] == 222
        assert groups["control"]["waves"] == 982
        assert groups["addressed_control"]["waves"] == 380
        assert groups["unaddressed_control"]["waves"] == 602
        assert groups["holdout"]["waves"] == 280
        assert groups["holdout_request"]["waves"] == 120
        for key in ("holdout_addressed_control", "holdout_unaddressed_control"):
            assert groups[key]["waves"] == 80
        assert set(groups["all"]["conditional"]) == set(load.NAMES)
    cases[next(iter(cases))]["named"] = False
    with pytest.raises(Invalid):
        load.report(*batch)


@pytest.mark.parametrize(
    "issue",
    [
        "reorder",
        "foreign",
        "nan",
        "not_f32",
        "closure",
        "missing_key",
        "extra_key",
        "reader",
        "direction",
        "malformed_tokens",
        "later_status",
        "later_length",
        "same_clip_different_key",
        "reverse_status",
        "spare",
        "later_geometry",
    ],
)
def test_reject_damaged_inputs_before_summarizing(sample, monkeypatch, issue):
    cases, views, frames, readers = sample
    key = next(iter(cases))
    first, later = views["short"][0]
    if issue == "reorder":
        frames[key] = frames.pop(key)
    if issue == "foreign":
        frames["foreign"] = frames[key]
    if issue in ("nan", "not_f32"):
        value = float("nan") if issue == "nan" else 0.4
        frames[key] = (*frames[key][:-1], frames[key][-1]._replace(bank=value))
    if issue == "closure":
        first["closed"] = 1
    if issue == "missing_key":
        del readers["turbo"][1][later["key"]]
    if issue == "extra_key":
        for col in readers["turbo"]:
            col["c" * 64] = _read("otra")
    if issue == "reader":
        readers["unknown"] = readers.pop("turbo")
    if issue == "direction":
        readers["q17"] = readers["q17"][:1]
    if issue == "malformed_tokens":
        readers["q17"][0][first["key"]] = _read("Nexa", 63, True)
    if issue == "later_status":
        readers["turbo"][0][later["key"]]["status"] = "empty"
    if issue == "same_clip_different_key":
        # Both profiles retain [0,80) on this wave. The complete key set
        # and all lengths remain valid after this one-sided substitution.
        views["short"][1][0]["key"] = views["short"][2][0]["key"]
    if issue == "later_length":
        original = later["key"]
        later["key"] = views["short"][1][0]["key"]
        for pair in readers.values():
            for col in pair:
                del col[original]
    if issue == "reverse_status":
        readers["turbo"][1][first["key"]]["status"] = "ok"
    if issue == "spare":
        first["padding"] = True
    if issue == "later_geometry":
        later["start"] -= clock.F

    def unexpected(*_):
        pytest.fail("unverified input reached aggregation")

    monkeypatch.setattr(load, "_group", unexpected)
    with pytest.raises(Invalid):
        load.report(*sample)


def test_different_second_calls_visible_even_if_duration_and_counts_are_equal(sample):
    _, views, _, readers = sample
    # First crops of waves 0 and 4 share a key. Only waves 1 and 2 differ.
    readers["turbo"][0][views["short"][0][0]["key"]] = _read("")
    arm = load.report(*sample)["views"]["short"]["all"]["conditional"]["turbo"]
    a, b = (arm[side]["first"] for side in ("forward", "reverse"))
    assert a["total"] == b["total"]
    assert a["second"] == b["second"]
    assert arm["second_changes"] == dict(forward_only=1, reverse_only=1)
    assert a["second_by_pulse"]["probe_extra"] == a["second"]
    assert b["second_by_pulse"]["neither"] == b["second"]
    assert a["second_by_pulse"]["regular"]["calls"] == 0


def test_summed_pcm_and_frame_set_union_across_resets_and_silence(sample):
    # Independent set oracle on short bursts, sustained hits and quiet tails.
    rng = Random(6108)
    frames, cases = {}, {}
    for i in range(120):
        n = rng.randint(24, 312)
        density = (0.0, 0.13, 0.33, 0.99)[i % 4]
        hits = [j for j in range(n) if rng.random() < density]
        frames[str(i)] = fixture(hits, n)
        cases[str(i)] = dict(
            id=str(i), request=True, named=True, split="tune", samples=n * clock.F
        )
    batch = _inputs(cases, frames)
    result = load.report(*batch)
    for name, extra in (("short", 4), ("pause", 10)):
        group = result["views"][name]["all"]
        for order, section in (
            ("first", slice(0, 1)),
            ("later", slice(1, None)),
            ("all", slice(None)),
        ):
            durations, observed, occupied = [], 0, set()
            for i, parts_for_wave in enumerate(batch[1][name]):
                for p in parts_for_wave[section]:
                    lo, hi = p["start"] // clock.F, p["end"] // clock.F
                    stop = hi + (extra if p["closed"] else 0)
                    observed += stop - lo
                    occupied.update((i, j) for j in range(lo, stop))
                    durations.append((hi - lo) * 80)
            durations.sort()
            totals = group[order]["any"]
            assert totals["pcm_ms"] == sum(durations)
            assert totals["observed_ms"] == 80 * observed
            assert totals["occupied_ms"] == 80 * len(occupied)
            assert totals["overlap_ms"] == 80 * (observed - len(occupied))
            for percentile in (50, 95, 99):
                index = (percentile * len(durations) - 1) // 100
                assert totals["duration_ms"][f"p{percentile}"] == durations[index]
        assert (
            result["views"][name]["holdout"]["first"]["any"]["calls_per_hour"]
            == [None] * 4
        )
