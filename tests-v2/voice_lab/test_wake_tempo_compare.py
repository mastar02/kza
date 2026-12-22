"""Synthetic pairs and sealed transport regressions for WA581."""

import json

import pytest

from experiment import Invalid
from test_wake_half_frame import _example, _line, _set
import wake_tempo_compare as w


def _row(samples=10240):
    n, rest = divmod(samples // 1280 * 1440, 1280)
    return dict(
        id="tempo",
        sha256="1" * 64,
        samples=samples,
        outputs=n,
        discarded=rest,
        linear40=[],
        linear60=[],
        expanded40=[],
        expanded60=[],
        pcm_sha256="2" * 64,
        trace_sha256="3" * 64,
    )


def _trial():
    cases, p, _, requests, controls = _example()
    primary = []
    waves = []
    seen = dict.fromkeys(w._BASE, 0)
    for c, line in zip(cases.values(), p.splitlines(), strict=True):
        group, name = c["cohort"], c["id"]
        wave = _row(c["samples"])
        wave.update(id=name, sha256=c["sha256"])
        if group != "control":
            # Create fixed numbers of synthetic absences, independently
            # of the actual WT307 readings. All f02 examples come first
            # within their own quota, not necessarily in the input grid.
            f02 = group + "_f02"
            if c["goal"] == "f02":
                seen[f02] += 1
                absent = seen[f02] <= w._BASE[f02]
            else:
                seen[group] += 1
                absent = seen[group] <= w._BASE[group] - w._BASE[f02]
            native = json.loads(line)
            native["primary40"] = [] if absent else [0]
            line = _line(native)
            row = requests["rows"][name]
            _set(row, **dict.fromkeys(requests["fields"], 0))
            if not absent:
                _set(row, primary_high=1, detected=1, selected=1, published=1)
            elif c["goal"] == "f02":
                wave["expanded40"] = wave["expanded60"] = [0, 1]
        primary.append(line + b"\n")
        waves.append(wave)
    return (
        cases,
        b"".join(primary),
        b"".join(reversed(primary)),
        waves,
        requests,
        controls,
    )


def _report(trial, *, missing=False, transpose=False, mutate=None):
    cases, p, q, waves, requests, controls = trial
    lines = [_line(item) + b"\n" for item in waves]
    if transpose:
        lines[:2] = lines[1::-1]
    f, b = b"".join(lines), b"".join(reversed(lines))
    if mutate:
        f, b = mutate(f, b)
    return w.report(cases, p, q, f, b, requests, None if missing else controls)


@pytest.mark.parametrize("frames", [1, 2, 7, 8, 9, 15, 16, 17, 312])
def test_emission_time_matches_complete_frames_no_flush(frames):
    row = _row(frames * 1280)
    assert w._row(_line(row), row) == ((False,) * 4,) * 2
    emitted = []
    left = 0
    for i in range(frames):
        completed, left = divmod(left + 1440, 1280)
        emitted.extend([i] * completed)
    assert emitted == [w._source(j) for j in range(row["outputs"])]
    assert left == row["discarded"]


@pytest.mark.parametrize(
    "hits,pair,distinct",
    [
        ([], False, False),
        ([7], False, False),
        ([6, 8], False, False),
        ([6, 7], True, True),
        ([7, 8], True, False),
        ([7, 8, 9], True, True),
        ([7, 8, 16, 17], True, False),
        ([7, 8, 15, 16, 17], True, True),
    ],
)
def test_two_votes_in_one_input_do_not_make_two_observations(hits, pair, distinct):
    assert w._votes(sorted(set([1] + hits)), hits, 18) == (
        True,
        bool(hits),
        pair,
        distinct,
    )


@pytest.mark.parametrize(
    "key,v",
    [
        ("samples", 10240.0),
        ("samples", 10241),
        ("outputs", 9.0),
        ("outputs", 10),
        ("discarded", False),
        ("discarded", 160),
        ("id", "other"),
        ("sha256", "2" * 64),
        ("pcm_sha256", "a" * 63),
        ("trace_sha256", "A" * 64),
        ("unused", 0),
        ("linear40", [True]),
        ("linear40", [1, 1]),
        ("linear40", [1, 0]),
        ("linear60", [0]),
        ("expanded40", [9]),
        ("expanded60", [8]),
        ("expanded40", [-1]),
        ("expanded40", [2.0]),
    ],
)
def test_rejects_drift_even_when_shared_between_orders(key, v):
    native = _row()
    with pytest.raises(Invalid):
        w._row(_line(native | {key: v}), native)


def test_duplicate_keys_are_not_an_alternative_transport():
    r = _row()
    with pytest.raises(Invalid):
        w._row(b'{"id":"nothing",' + _line(r)[1:], r)


def test_enough_pairs_only_authorize_a_simulation_with_complete_controls():
    trial = _trial()
    measured = _report(trial)
    assert measured["eligible_for_simulation"] is True
    assert all(measured["checks"].values())
    for key, n in (
        ("reference", 36),
        ("variant", 54),
        ("reference_f02", 2),
        ("variant_f02", 8),
    ):
        bucket = measured["groups"][key]
        assert bucket["absent"] == n
        assert bucket["absent_expanded_pair"] == (2 if key.startswith("ref") else 8)
        assert bucket["absent_gain_distinct"] == bucket["absent_expanded_pair"]
        assert bucket["absent_loss_distinct"] == 0
        for event in ("gain", "loss"):
            for kind in ("pair", "distinct"):
                assert bucket[f"published_{event}_{kind}"] == 0
    open_result = _report(trial, missing=True)
    assert not open_result["eligible_for_simulation"]
    assert not open_result["checks"]["no_new_control"]
    assert "observed" not in open_result["groups"]["control"]
    assert not any(k.startswith("published_") for k in open_result["groups"]["control"])
    assert open_result["groups"]["control"]["waves"] == 982


def test_one_loss_is_not_offset_by_many_gains_and_vice_versa():
    trial = _trial()
    cases, _, _, waves, requests, _ = trial
    wave = next(
        row
        for row in waves
        if cases[row["id"]]["cohort"] == "variant"
        and not row["expanded60"]
        and not any(requests["rows"][row["id"]]["sessions"]["base-forward"]["desk"])
    )
    wave["linear40"] = wave["linear60"] = [7, 8]
    s = _report(trial)
    assert not s["eligible_for_simulation"]
    assert s["checks"]["more_pair"] and s["checks"]["more_distinct"]
    assert not s["checks"]["no_loss_pair"] and s["checks"]["no_loss_distinct"]
    wave["expanded40"] = wave["expanded60"] = [7, 8]
    wave["linear40"] = wave["linear60"] = [6, 7]
    s = _report(trial)
    assert not s["eligible_for_simulation"]
    assert s["checks"]["no_loss_pair"] and not s["checks"]["no_loss_distinct"]


def test_control_crossings_include_extra_and_same_input_pair_is_an_exposure():
    trial = _trial()
    _, _, _, waves, _, ctrl = trial
    candidates = [row for row in waves if row["id"] in ctrl["rows"]]
    for i in (0, 1):
        candidates[i]["expanded40"] = candidates[i]["expanded60"] = [0, 1]
    assert _report(trial)["eligible_for_simulation"]
    candidates[2]["expanded40"] = candidates[2]["expanded60"] = [7, 8]
    s = _report(trial)
    assert not s["eligible_for_simulation"] and not s["checks"]["no_new_control"]
    assert s["groups"]["control"]["unseen_expanded_pair"] == 1
    assert s["groups"]["control"]["unseen_expanded_distinct"] == 0


def test_literal_cannot_borrow_a_pair_from_a_variant_or_published_request():
    trial = _trial()
    for wave in trial[3]:
        c = trial[0][wave["id"]]
        if c["cohort"] == "reference" and c["goal"] == "f02":
            hits = [7, 8] if wave["expanded60"] else [0, 1]
            wave["expanded40"] = wave["expanded60"] = hits
    s = _report(trial)
    assert not s["eligible_for_simulation"] and not s["checks"]["literal"]
    assert s["groups"]["reference_f02"]["expanded_distinct"] == 4


def test_a_changed_pin_order_or_missing_line_rejects_before_comparison():
    t = _trial()
    with pytest.raises(Invalid, match="wa581_identity"):
        _report(t, transpose=True)
    with pytest.raises(Invalid, match="wa581_repeat"):
        _report(t, mutate=lambda f, b: (f, b.replace(b"3" * 64, b"7" * 64, 1)))
    with pytest.raises(Invalid, match="wa581_series"):
        _report(t, mutate=lambda f, b: (f[:-1], b))
    del t[-1]["rows"][next(iter(t[-1]["rows"]))]
    with pytest.raises(Invalid, match="wk562_table"):
        _report(t)


@pytest.mark.parametrize("samples", [0, 10241, 313 * 1280, 10240.0])
def test_agreeing_invalid_sample_counts_are_not_a_valid_clock(samples):
    row = _row(samples)
    with pytest.raises(Invalid, match="^wa581_identity$"):
        w._row(_line(row), row)


def test_exact_wire_keys_order_and_inclusive_line_limit():
    case = _row()
    row = case.copy()
    del row["linear40"]
    with pytest.raises(Invalid, match="^wa581_fields$"):
        w._row(_line(row), case)
    row["linear40"] = []
    assert row == case
    with pytest.raises(Invalid, match="^wa581_fields$"):
        w._row(_line(row), case)
    line = _line(case).ljust(8192)
    assert w._row(line, case) == ((False,) * 4,) * 2
    with pytest.raises(Invalid, match="^wa581_line$"):
        w._row(line + b" ", case)


@pytest.mark.parametrize("side", ["forward", "reverse", "both"])
@pytest.mark.parametrize(
    "change",
    [
        pytest.param(bytearray, id="wrong-type"),
        pytest.param(lambda data: b"", id="empty"),
        # Keep the number of LFs correct to isolate the final delimiter.
        pytest.param(lambda data: data + b" ", id="no-final-lf"),
        pytest.param(lambda data: data.replace(b"\n", b"\r\n"), id="crlf"),
        pytest.param(lambda data: data.partition(b"\n")[2], id="missing-line"),
        pytest.param(lambda data: data.rjust((10 << 20) + 1), id="oversized"),
    ],
)
def test_either_series_must_match_the_envelope_before_repeat(side, change):
    def corrupt(f, b):
        return (
            f if side == "reverse" else change(f),
            b if side == "forward" else change(b),
        )

    with pytest.raises(Invalid, match="^wa581_series$"):
        _report(_trial(), mutate=corrupt)


@pytest.mark.parametrize(
    "size,reason", [(10 << 20, "wa581_line"), ((10 << 20) + 1, "wa581_series")]
)
def test_series_limit_precedes_independent_line_limit(size, reason):
    # Even 1204 lines of 8192 bytes plus LF fit below 10 MiB. At the
    # inclusive series limit the matching traversal must reach the line guard.
    def pad(f, b):
        prefix = b" " * (size - len(f))
        head, last = b[:-1].rsplit(b"\n", 1)
        return prefix + f, head + b"\n" + prefix + last + b"\n"

    with pytest.raises(Invalid, match=f"^{reason}$"):
        _report(_trial(), mutate=pad)


def test_literal_is_presence_but_the_two_overall_advantages_are_strict():
    trial = _trial()
    cases, _, _, waves, _, _ = trial
    for wave in waves:
        if cases[wave["id"]]["cohort"] == "reference" and wave["expanded60"]:
            wave["linear40"] = wave["linear60"] = [0, 1]
    report = _report(trial)
    literal = report["groups"]["reference_f02"]
    assert literal["absent_expanded_distinct"] == 2
    assert literal["absent_gain_distinct"] == 0
    assert report["checks"]["literal"] and report["eligible_for_simulation"]

    # Tie both counts across the 90 absences, with no individual loss.
    for wave in waves:
        if wave["expanded60"]:
            wave["linear40"] = wave["linear60"] = [0, 1]
    tied = next(wave for wave in waves if wave["linear60"])
    for linear, expanded, failed in (
        ([0, 1], [0, 1], {"more_pair", "more_distinct"}),
        ([7, 8], [0, 1], {"more_pair"}),
        ([], [7, 8], {"more_distinct"}),
    ):
        tied["linear40"] = tied["linear60"] = linear
        tied["expanded40"] = tied["expanded60"] = expanded
        report = _report(trial)
        assert {k for k, ok in report["checks"].items() if not ok} == failed
        assert not report["eligible_for_simulation"]


def test_published_waves_are_diagnostic_only_even_with_multiple_publications():
    trial = _trial()
    cases, _, _, waves, requests, controls = trial
    published = {}
    assert controls["fields"] == requests["fields"] == w.study._METERS
    publication = requests["fields"].index("published")
    for wave in waves:
        case = cases[wave["id"]]
        cohort = case["cohort"]
        table = controls if cohort == "control" else requests
        desk = table["rows"][wave["id"]]["sessions"]["base-forward"]["desk"]
        if desk[publication]:
            group = cohort + "_f02" if case["goal"] == "f02" else cohort
            published.setdefault(group, []).append(wave)
    ref, var = published["reference_f02"], published["variant_f02"]
    published["reference"][0].update(linear40=[0, 1], linear60=[0, 1])
    ref[0].update(linear40=[7, 8], linear60=[7, 8])
    ref[1].update(
        linear40=[7, 8], linear60=[7, 8], expanded40=[0, 1], expanded60=[0, 1]
    )
    var[0].update(
        linear40=[0, 1], linear60=[0, 1], expanded40=[7, 8], expanded60=[7, 8]
    )
    var[1].update(expanded40=[7, 8], expanded60=[7, 8])
    _set(
        requests["rows"][var[1]["id"]],
        extra_high=1,
        detected=2,
        selected=2,
        published=2,
    )
    published["control"][0].update(expanded40=[0, 1], expanded60=[0, 1])
    before = _line([requests, controls])
    report = _report(trial)
    assert _line([requests, controls]) == before
    assert all(report["checks"].values()) and report["eligible_for_simulation"]
    keys = (
        "published_gain_pair",
        "published_loss_pair",
        "published_gain_distinct",
        "published_loss_distinct",
    )
    for group, counts in (
        ("reference", (0, 2, 1, 1)),
        ("reference_f02", (0, 1, 1, 0)),
        ("variant", (1, 0, 0, 1)),
        ("variant_f02", (1, 0, 0, 1)),
        ("control", (1, 0, 1, 0)),
    ):
        bucket = report["groups"][group]
        assert {k: v for k, v in bucket.items() if k.startswith("published_")} == dict(
            zip(keys, counts, strict=True)
        )


def test_meter_mutations_cannot_move_the_denominator_or_relabel_a_crossing():
    trial = _trial()
    requests, controls = trial[-2:]
    last = next(reversed(controls["rows"].values()))
    extra = controls["fields"].index("extra_high")
    last["sessions"]["wla2-forward"]["desk"][extra] += 1
    with pytest.raises(Invalid, match="^wk562_drift$"):
        _report(trial)
    last["sessions"]["wla2-forward"]["desk"][extra] -= 1
    requests["fields"].reverse()
    with pytest.raises(Invalid, match="^wk562_table$"):
        _report(trial)
    requests["fields"].reverse()
    # A legal crossing without a detection still changes the fixed census.
    publication = requests["fields"].index("published")
    row = next(
        r
        for r in requests["rows"].values()
        if r["sessions"]["base-forward"]["desk"][publication]
    )
    _set(row, detected=0, selected=0, published=0)
    with pytest.raises(Invalid, match="^wa581_baseline$"):
        _report(trial)
