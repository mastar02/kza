"""In-memory EA2 metadata and paired synthetic closure checks."""

import hashlib
import json
from copy import deepcopy
from itertools import product

import pytest

import boundary_score as score
from experiment import Invalid

F = 1280
LOCAL = 0
EXPLICIT = 2 * 27
RIVAL = 6 * 27
QUOTE = 7 * 27
NEGATED = 8 * 27
CORRECTION = 9 * 27


def _sha(obj):
    return hashlib.sha256(str(obj).encode()).hexdigest()


@pytest.fixture(scope="module")
def grid():
    pauses = [0, 240, 400, 480, 560, 640, 720, 800, 960]
    profiles = ["natural", "soft_return", "far_echo"]
    labels = "off on off room_on time state phonetic quote negated correction correction correction"
    cases, rows = [], []
    for i, (voice, item, pause, profile) in enumerate(
        product(range(4), range(12), pauses, profiles)
    ):
        second = 52 * F + 16 * pause
        ref = dict(id=f"tune-ea2-{i:04}", sha256=_sha(("wav", i)), samples=110 * F)
        cases.append(
            dict(
                **ref,
                schema="nexa-synthetic-v1",
                split="tune",
                voice=voice,
                item=item,
                profile=profile,
                category=labels.split()[item],
                request=item < 6,
                onset=32 * F + [113, 433, 753, 1073][voice],
                first_end=52 * F,
                second_start=second,
                pause_ms=pause,
                end=second + 4 * F,
            )
        )
        rows.append(
            dict(
                **ref,
                pulse_end=38 * F,
                no_wake_clips=0,
                vad_sha256=_sha(("vad", i)),
                clip=None,
            )
        )
    return cases, rows


@pytest.fixture
def data(grid):
    cases, rows = grid
    return [list(map(dict, src)) for src in (cases, rows, rows)]


def deliver(rows, index, end=56 * F, *, start=22 * F, tail="quiet", cut=False):
    rows[index]["clip"] = dict(
        start=start,
        end=end,
        pcm=_sha((index, start, end)),
        tail=tail,
        cut=cut,
    )


def test_empty_still_includes_all_populations_without_disclosure_or_io(
    data, monkeypatch
):
    cases, a, b = data
    prior = deepcopy(data)

    def external(*args, **kwargs):
        raise AssertionError("unexpected I/O")

    with monkeypatch.context() as m:
        m.setattr("builtins.open", external)
        report = score.summarize(cases, a, b)
    assert prior == data
    assert report["schema"] == "nexa-boundary-score-v1"
    assert (
        report["synthetic_only"] and report["production_authorized_by_report"] is False
    )
    assert report["blocked"] and report["blockers"] == ["no_gain"]
    all_cases = report["overall"]
    assert report["cases"] == all_cases["n"] == 1296
    assert all_cases["requests"] == all_cases["controls"] == 648
    assert all_cases["corrections"] == 324
    assert all_cases["baseline"] == all_cases["candidate"]
    assert all_cases["transitions"]["tail"]["missing"]["missing"] == 1296
    assert all_cases["candidate"]["rates"]["control_quiet"]["n"] == 648
    assert all_cases["candidate"]["rates"]["request_complete"]["pct"] == 0
    assert all_cases["candidate"]["times_ms"]["duration"] == dict(
        n=0, p50=None, p95=None, p99=None
    )
    assert (
        report["by_item"]["0"]["baseline"]["rates"]["control_delivery"]["pct"] is None
    )
    assert report["by_category"]["off"]["requests"] == 216
    assert report["by_category"]["correction"]["controls"] == 324
    for field, n in [
        ("voice", 324),
        ("item", 108),
        ("profile", 432),
        ("pause_ms", 144),
    ]:
        groups = report["by_" + field]
        assert {x["n"] for x in groups.values()} == {n}
        assert len(groups) * n == 1296
    encoded = json.dumps(report, allow_nan=False)
    assert json.loads(encoded) == report
    assert "tune-ea2-" not in encoded and "pcm" not in encoded
    assert cases[0]["sha256"] not in encoded and b[0]["vad_sha256"] not in encoded


def test_first_word_only_to_complete_is_a_gain_independent_of_tail(data):
    cases, a, b = data
    # A ends exactly at the second onset for each pause. B includes both.
    for i in range(27):
        deliver(a, i, cases[i]["second_start"])
        deliver(b, i, cases[i]["end"], tail="unknown" if i == 0 else "quiet")
    report = score.summarize(*data)
    assert not report["blocked"] and not report["blockers"]
    assert not report["production_authorized_by_report"]
    local = report["by_item"]["0"]
    assert local["transitions"]["request_complete"] == dict(
        neither=81, gained=27, lost=0, both=0
    )
    assert local["transitions"]["request_complete_quiet"]["gained"] == 26
    assert local["transitions"]["close"]["before_second"]["after_second"] == 27
    assert local["transitions"]["delta_end_ms"] == dict(n=27, p50=320, p95=320, p99=320)
    assert local["baseline"]["times_ms"]["from_end"]["p50"] == -320
    assert local["candidate"]["tail"]["unknown"] == 1
    assert report["by_item"]["2"]["candidate"]["rates"]["request_complete"]["hits"] == 0
    assert (
        report["by_category"]["off"]["candidate"]["rates"]["request_complete"]["pct"]
        == 12.5
    )
    assert report["by_pause_ms"]["640"]["transitions"]["later"] == 3


def test_veto_on_identical_one_plus_one_does_not_recover_audio(data):
    _, a, b = data
    # Corrections expose only the first frame of the second part in both.
    for i, tail in [(CORRECTION, "continued"), (CORRECTION + 1, "unknown")]:
        deliver(a, i, 53 * F)
        deliver(b, i, 53 * F, tail=tail)
    report = score.summarize(*data)
    assert report["blockers"] == ["no_gain"]
    subset = report["by_category"]["correction"]
    changes = subset["transitions"]
    assert changes["same_interval"] == changes["same_end"] == 2
    assert (
        changes["quiet_to_continued_same_interval"]
        == changes["quiet_to_unknown_same_interval"]
        == 1
    )
    assert changes["correction_quiet_exposed_first"]["lost"] == 2
    assert changes["tail"]["quiet"]["continued"] == 1
    assert subset["baseline"]["rates"]["correction_quiet_exposed_first"]["hits"] == 2
    assert subset["candidate"]["rates"]["correction_exposed_first"]["hits"] == 2
    assert subset["candidate"]["rates"]["correction_quiet_exposed_first"]["hits"] == 0
    assert not any(subset["risks"].values())


def test_losses_are_not_netted_and_truncated_quiet_is_counted_even_if_cut(data):
    _, a, b = data
    deliver(b, LOCAL)
    deliver(a, EXPLICIT)
    deliver(a, EXPLICIT + 1)
    deliver(b, EXPLICIT + 1, 53 * F, cut=True)
    deliver(a, LOCAL + 1)
    deliver(b, LOCAL + 1, tail="continued")
    deliver(a, CORRECTION, 52 * F, tail="continued", cut=True)
    deliver(b, CORRECTION, 52 * F, cut=True)
    deliver(b, CORRECTION + 1, 53 * F)
    deliver(b, CORRECTION + 2, 51 * F)  # First part also incomplete.
    report = score.summarize(*data)
    assert report["blocked"] and "no_gain" not in report["blockers"]
    assert report["overall"]["risks"] == dict(
        new_risky_controls=3,
        new_quiet_incomplete_corrections=2,
        new_quiet_incomplete_requests=1,
        request_delivery_lost=1,
        request_audio_lost=1,
        request_complete_lost=2,
        request_complete_quiet_lost=3,
    )
    assert set(report["blockers"]) == set(report["overall"]["risks"])
    assert (
        report["by_item"]["9"]["candidate"]["rates"]["control_quiet_exposed_first"][
            "hits"
        ]
        == 2
    )


def test_every_control_change_is_paired_with_its_own_baseline(data):
    _, a, b = data
    deliver(b, RIVAL, tail="continued")  # new delivery, despite a tail veto
    deliver(a, QUOTE, cut=True, tail="continued")
    deliver(b, QUOTE, tail="continued")  # prefix warning removed
    deliver(a, NEGATED, 56 * F)
    deliver(b, NEGATED, 57 * F)  # new quiet interval
    deliver(a, CORRECTION, 53 * F)
    deliver(b, CORRECTION, 54 * F)  # still incomplete
    deliver(a, CORRECTION + 1, 53 * F)
    deliver(b, CORRECTION + 1, 53 * F, cut=True)  # protection added
    deliver(a, CORRECTION + 2)
    deliver(b, CORRECTION + 2, 58 * F, tail="continued")
    report = score.summarize(*data)
    assert report["overall"]["risks"]["new_risky_controls"] == 4
    for category in ("phonetic", "quote", "negated", "correction"):
        assert report["by_category"][category]["risks"]["new_risky_controls"] == 1
    assert report["overall"]["risks"]["new_quiet_incomplete_corrections"] == 1
    assert (
        report["overall"]["transitions"]["correction_quiet_exposed_first"]["both"] == 2
    )


def test_geometric_losses_and_prefix_signal_do_not_assume_an_early_end(data):
    _, a, b = data
    deliver(a, 0, 54 * F)
    deliver(
        b, 0, 57 * F, start=33 * F, tail="unknown"
    )  # more PCM but loses direct onset
    deliver(a, 1)
    deliver(b, 1, cut=True)
    deliver(a, 2, 57 * F)
    deliver(b, 2)  # loses only padding
    report = score.summarize(*data)
    group = report["overall"]
    assert group["risks"]["request_audio_lost"] == 1
    assert group["risks"]["request_complete_lost"] == 1
    assert group["candidate"]["first_in_deliveries"] == dict(
        absent=0, partial=1, full=2
    )
    assert group["candidate"]["second_in_deliveries"]["full"] == 3
    assert group["candidate"]["close"]["after_second"] == 3
    assert group["candidate"]["late_start"] == group["candidate"]["cut"] == 1
    assert group["candidate"]["rates"]["complete"]["hits"] == 1
    assert group["transitions"]["delta_end_ms"] == dict(n=3, p50=0, p95=240, p99=240)


def test_partial_final_frame_and_exact_cut_boundaries(data):
    cases, a, b = data
    deliver(a, 0, 51 * F, start=13 * F)  # first possible end and oldest start
    deliver(b, 0, 38 * F + 80000)
    deliver(b, 27, 56 * F)
    deliver(b, 54, 56 * F)
    for c in cases[27:54]:
        c["end"] += 1
    for c in cases[54:81]:
        c["end"] -= 1
    report = score.summarize(*data)
    arm = report["overall"]["candidate"]
    assert arm["times_ms"]["after_pulse"]["p99"] == 5000
    assert arm["close"]["during_second"] == 1
    assert arm["rates"]["complete"]["hits"] == 2
    assert report["overall"]["baseline"]["times_ms"]["after_pulse"]["p50"] == 1040


@pytest.mark.parametrize("source", [0, 1, 2])
@pytest.mark.parametrize("fault", ["missing", "extra", "swap", "duplicate", "tuple"])
def test_full_grid_in_order_only(data, source, fault):
    rows = data[source]
    if fault == "missing":
        rows.pop()
    elif fault == "extra":
        rows.append(rows[0])
    elif fault == "swap":
        rows[0], rows[1] = rows[1], rows[0]
    elif fault == "duplicate":
        rows[1] = rows[0]
    else:
        data[source] = tuple(rows)
    with pytest.raises(Invalid, match="^ea2_"):
        score.summarize(*data)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("schema", "nexa-synthetic-v2"),
        ("id", "tune-ea2-1296"),
        ("split", "holdout"),
        ("profile", "far_echo"),
        ("pause_ms", False),
        ("voice", False),
        ("item", 0.0),
        ("request", 1),
        ("category", "room_on"),
        ("samples", float("inf")),
        ("samples", 55 * F),
        ("first_end", 32 * F),
        ("second_start", 52 * F + 1),
        ("end", 52 * F),
        ("end", 56.0 * F),
        ("onset", 32 * F + 114),
        ("sha256", "A" * 64),
    ],
)
def test_manifest_marks_types_and_labels_cannot_be_forged(data, field, value):
    data[0][0][field] = value
    with pytest.raises(Invalid, match="^ea2_(case|marks)$"):
        score.summarize(*data)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("no_wake_clips", False),
        ("no_wake_clips", 1),
        ("pulse_end", 37 * F),
        ("pulse_end", 38.0 * F),
        ("id", "bogus"),
        ("samples", 110.0 * F),
        ("sha256", "b" * 64),
        ("vad_sha256", "b" * 64),
        ("vad_sha256", "0" * 63),
        ("clip", []),
        ("clip", False),
    ],
)
def test_row_binding_and_vad(data, field, value):
    data[2][0][field] = value
    with pytest.raises(Invalid, match="^ea2_(clip|row|vad)$"):
        score.summarize(*data)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("start", -F),
        ("start", False),
        ("start", 12 * F),
        ("start", 38 * F),
        ("start", 22 * F - 1),
        ("end", 50 * F),
        ("end", 51 * F + 1),
        ("end", 38 * F + 80001),
        ("end", 101 * F),
        ("cut", 1),
        ("tail", None),
        ("tail", "missing"),
        ("tail", []),
        ("pcm", "1" * 65),
        ("pcm", " " * 64),
        ("pcm", "0" * 64 + "\n"),
        ("pcm", 42),
    ],
)
def test_malformed_or_out_of_bounds_clips(data, field, value):
    deliver(data[1], 0)
    data[1][0]["clip"][field] = value
    with pytest.raises(Invalid, match="^ea2_(clip|interval)$"):
        score.summarize(*data)


def test_pcm_digest_must_match_identical_interval_and_length(data):
    _, a, b = data
    deliver(a, 0)
    deliver(b, 0)
    expected = b[0]["clip"]["pcm"]
    b[0]["clip"]["pcm"] = "f" * 64
    with pytest.raises(Invalid, match="^ea2_pcm$"):
        score.summarize(*data)
    b[0]["clip"].update(end=57 * F, pcm=expected)
    with pytest.raises(Invalid, match="^ea2_pcm_size$"):
        score.summarize(*data)


def test_exact_schemas_and_no_content_in_errors(data):
    cases, a, b = data
    deliver(a, 0)
    deliver(b, 0)
    for obj in (cases[0], a[0], b[0], a[0]["clip"], b[0]["clip"]):
        for key in list(obj):
            saved = obj.pop(key)
            with pytest.raises(Invalid, match="^ea2_(case|row|clip)$"):
                score.summarize(*data)
            obj[key] = saved
        obj["text"] = "not-for-logs"
        with pytest.raises(Invalid, match="^ea2_(case|row|clip)$"):
            score.summarize(*data)
        del obj["text"]


def test_independent_sample_oracle_on_every_wave_and_both_arms(data):
    from collections import Counter
    from random import Random

    rng = Random(5237148)
    cases, a, b = data
    expected = Counter()
    cuts = Counter()
    for i, case in enumerate(cases):
        raw = []
        # Probe all four direct boundaries independently of the score's overlap math.
        first = range(case["onset"], case["first_end"])
        second = range(case["second_start"], case["end"])
        for rows in (a, b):
            if rng.randrange(7):
                close = rng.choice(
                    [51 * F, second.start, second.start + F, second.stop, 100 * F]
                )
                deliver(
                    rows,
                    i,
                    close,
                    start=rng.randrange(13, 38) * F,
                    cut=rng.randrange(6) == 0,
                    tail=rng.choice(["unknown", "continued", "quiet"]),
                )
            clip = rows[i]["clip"]
            kept = range(clip["start"], clip["end"]) if clip else range(0)
            direct = all(
                x in kept for x in (first[0], first[-1], second[0], second[-1])
            )
            complete = direct and not clip["cut"]
            quiet = complete and clip["tail"] == "quiet"
            state = (
                "missing"
                if not clip
                else "after_second"
                if second[-1] in kept
                else "during_second"
                if second[0] in kept
                else "before_second"
            )
            raw.append((complete, quiet, kept, state))
        (a_ok, a_quiet, x, left), (b_ok, b_quiet, y, right) = raw
        cuts[left, right] += 1
        if case["request"]:
            expected["gained"] += b_ok and not a_ok
            expected["lost"] += a_ok and not b_ok
            expected["quiet_lost"] += a_quiet and not b_quiet
            if x and y:
                # With one continuous clip, a sample was lost iff the candidate
                # misses either edge of an originally included direct segment.
                retained = [
                    z
                    for r in (first, second)
                    for z in (r[0], r[-1], x[0], x[-1])
                    if z in r and z in x
                ]
                expected["audio_lost"] += any(z not in y for z in retained)
    report = score.summarize(*data)["overall"]
    assert all(
        n == cuts[k, j]
        for k, row in report["transitions"]["close"].items()
        for j, n in row.items()
    )
    assert len(cuts) == 16
    assert report["transitions"]["request_complete"]["gained"] == expected["gained"] > 0
    assert report["risks"]["request_complete_lost"] == expected["lost"] > 0
    assert report["risks"]["request_complete_quiet_lost"] == expected["quiet_lost"] > 0
    assert report["risks"]["request_audio_lost"] == expected["audio_lost"] > 0


def test_reused_wav_is_invalid_even_with_coordinated_relabeling(data):
    for rows in data:
        rows[1]["sha256"] = rows[0]["sha256"]
    with pytest.raises(Invalid, match="^ea2_reused_wave$"):
        score.summarize(*data)


@pytest.mark.parametrize("index", [1, 3, 26, 1295])
@pytest.mark.parametrize("part", ["first", "second"])
def test_each_direct_span_is_invariant_across_pause_and_profile(data, index, part):
    case = data[0][index]
    if part == "first":
        case["first_end"] += 1
        case["second_start"] += 1
    case["end"] += 1
    with pytest.raises(Invalid, match="^ea2_spans$"):
        score.summarize(*data)


def test_cap_counts_every_request_even_without_delivery_and_uses_the_pulse(data):
    cases, a, b = data
    cap = 38 * F + 80000
    for rows in data:
        for row in rows:
            row["samples"] = 180 * F
    # Every request from voice 0 exceeds the cap. The next voice includes
    # both exact equality (three profiles) and one sample past the boundary.
    for case in cases[:162]:
        case["end"] += 60 * F
    for index, extra in ((324, 0), (351, 1)):
        for case in cases[index : index + 27]:
            case["end"] = cap + extra + case["pause_ms"] * 16
        deliver(b, index, cap, tail="unknown")
    deliver(a, LOCAL, 53 * F)
    report = score.summarize(*data)
    within, beyond = report["by_cap"]["within"], report["by_cap"]["beyond"]
    assert report["cap_diagnostic_only"] is True
    assert report["by_voice"]["0"]["requests"] == 162
    assert beyond["requests"] == beyond["n"] == 162 + 24 + 27
    assert (
        within["requests"] + beyond["requests"] == report["overall"]["requests"] == 648
    )
    assert within["n"] + beyond["n"] == 1296
    assert within["candidate"]["rates"]["request_complete"]["hits"] == 1
    assert beyond["candidate"]["rates"]["request_complete"]["hits"] == 0
    assert beyond["candidate"]["close"]["during_second"] == 1
    assert beyond["risks"]["request_delivery_lost"] == 1
    assert report["blockers"] == ["request_delivery_lost"]


def test_empty_budget_group_has_no_fake_hits_or_denominator(data):
    report = score.summarize(*data)
    within, beyond = report["by_cap"]["within"], report["by_cap"]["beyond"]
    assert within == report["overall"]
    assert beyond["n"] == beyond["requests"] == beyond["controls"] == 0
    assert beyond["candidate"]["rates"]["complete"]["pct"] is None
    assert beyond["transitions"]["delta_end_ms"]["p50"] is None
