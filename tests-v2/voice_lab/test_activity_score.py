"""AC5. Invented labels, text and VAD totals. No model, waveform or archive."""

from copy import deepcopy

import pytest

import activity_score as ac
from experiment import Invalid
from hybrid_run import encode, sha

OFF = "Nexa, apagá la luz."
ON = "Nexa, prendé la luz."
RIVAL = "Nesa, prended la luz."
CANARY = "never-publish-this-fixture"
WEAK = (40, 2, 1, 1)
SCATTERED = (40, 3, 0, 0)
STRONG = (40, 5, 4, 3)


def _views(value):
    return {level: dict.fromkeys(ac.PROFILES, value) for level in ac.LEVELS}


@pytest.fixture
def bench(monkeypatch):
    rows, readings, activity = [], {}, {}
    cursor = 0
    # One shared literal at the start of each bank. A control on cur has
    # two distinct deliveries. Its second cut is partial and not shared.
    for suite, size, cur, h90, shared, literal in (
        ("ks2", 216, 79, 141, 56, 0),
        ("lq1", 288, 113, 186, 86, 6),
        ("ma1", 640, 337, 510, 249, 0),
    ):
        for j in range(size):
            request = j % 2 == 0
            text = {
                0: OFF,
                1: "Nexa, no no apagá la luz.",
                5: "Nexa, no nunca prended la luz.",
            }.get(j, ON if request else RIVAL)
            row = dict(
                id=f"{CANARY}-{cursor}",
                suite=suite,
                voice_index=0,
                profile=CANARY,
                request=request,
                pair=literal if j < 2 else 2,
                text=text,
                expected=("off" if j == 0 else "on") if request else "none",
                whole=cursor,
                cur=[],
                h90=[],
            )
            cursor += 1
            for arm, count in (("cur", cur - 1), ("h90", h90)):
                if j >= count:
                    continue
                if arm == "h90" and j < shared:
                    row[arm].append(dict(row["cur"][0], kind=5))
                    continue
                for k in range(1 + (j == 1 and arm == "cur")):
                    row[arm].append(
                        dict(
                            index=cursor,
                            kind=1,
                            complete=k == 0 and j != count - 1,
                            turbo=text,
                            shadow=CANARY,
                        )
                    )
                    readings[cursor] = _views(text)
                    activity[cursor] = _views(SCATTERED)
                    if j == 0:
                        readings[cursor]["quiet"] = dict(
                            neutral="Nexa, la luz.",
                            peak="¡NEXA APAGA la luz!",
                            hp100=CANARY,
                        )
                        activity[cursor]["quiet"] = dict(
                            neutral=WEAK, peak=STRONG, hp100=STRONG
                        )
                    cursor += 1
            rows.append(row)
    assert cursor == 2119 and len(readings) == len(activity) == 975
    labels = [{k: r[k] for k in ("suite", *ac.inputs.q.FIELDS)} for r in rows]
    monkeypatch.setattr(ac.inputs, "GRID", sha(encode(labels)))
    monkeypatch.setattr(ac, "INDICES", sha(encode(sorted(readings))))
    return tuple(rows), readings, activity


def _native(data, number, neutral, peak, *, cut=0, arm="cur"):
    rows, readings, activity = data
    row = rows[number]
    i = row[arm][cut]["index"]
    for clip in row["cur"] + row["h90"]:
        if clip["index"] == i:
            clip["turbo"] = neutral
    readings[i]["native"].update(neutral=neutral, peak=peak)
    activity[i]["native"].update(neutral=WEAK, peak=STRONG)
    return i


@pytest.mark.parametrize(
    "neutral,peak,hp100,expected",
    [
        (SCATTERED, STRONG, STRONG, "neutral"),
        (WEAK, WEAK, (40, 8, 6, 2), "neutral"),
        (WEAK, (40, 3, 3, 3), WEAK, "peak"),
        (WEAK, STRONG, STRONG, "peak"),
        (WEAK, (40, 3, 3, 3), STRONG, "hp100"),
        (WEAK, (40, 8, 3, 3), STRONG, "hp100"),
        (WEAK, STRONG, (40, 6, 4, 3), "hp100"),
        (WEAK, (40, 4, 4, 4), (40, 39, 19, 3), "peak"),
    ],
)
def test_only_counts_decide_in_order(neutral, peak, hp100, expected):
    # Dict iteration order must not decide a tie.
    assert ac._choose(dict(hp100=hp100, peak=peak, neutral=neutral)) == expected


def test_decide_every_index_before_lexical_validation(bench, monkeypatch):
    count = 0
    choose, check = ac._choose, ac.inputs._check_rows

    def counted(profiles):
        nonlocal count
        count += 1
        return choose(profiles)

    def afterwards(rows, size):
        assert count == 1950 and size == 2119
        return check(rows, size)

    monkeypatch.setattr(ac, "_choose", counted)
    monkeypatch.setattr(ac.inputs, "_check_rows", afterwards)
    ac.summarize(*bench)
    assert count == 1950


def test_shared_occurrences_strata_and_reproducibility_without_text(bench):
    before = deepcopy(bench)
    result = ac.summarize(*bench)
    assert bench == before
    assert result == ac.summarize(
        bench[0], *(dict(reversed(source.items())) for source in bench[1:])
    )
    assert result["blocked_by"] == []
    assert (
        result["synthetic_only"] is result["totals_count_repeated_publications"] is True
    )
    assert (
        result["production_authorized_by_report"]
        is result["independent_validation"]
        is False
    )
    assert result["waves"] == 1144 and result["distinct_intervals"] == 975
    quiet = result["levels"]["quiet"]
    assert quiet["selected_indices"] == dict(neutral=972, peak=3, hp100=0)
    assert quiet["total"]["selection"] == dict(neutral=1360, peak=6, hp100=0)
    assert quiet["total"]["publications"] == 1366
    for suite, n, c, h in (
        ("ks2", 216, 79, 141),
        ("lq1", 288, 113, 186),
        ("ma1", 640, 337, 510),
    ):
        arms = quiet["banks"][suite]
        assert (arms["cur"]["publications"], arms["h90"]["publications"]) == (c, h)
        for arm in arms.values():
            for role in ("requests", "controls"):
                pop = arm["coverage"][role]
                assert pop["published"] + pop["unpublished"] == n // 2
                assert pop["with_complete"] + pop["partial_only"] == pop["published"]
                for comparison in arm["comparisons"].values():
                    parts = comparison[role]
                    for size, part in parts.items():
                        assert part["publications"] == pop[size + "_publications"]
                    assert (
                        sum(part["publications"] for part in parts.values())
                        == pop["publications"]
                    )
                    for part in parts.values():
                        up = part["crossed_up"]
                        assert (
                            sum(
                                up[k]
                                for k in ("fewer_errors", "equal_errors", "more_errors")
                            )
                            == up["publications"]
                            == part["gained"]["three_voiced"]
                        )
        assert arms["cur"]["coverage"]["controls"]["multiple"] == 1
        assert arms["cur"]["coverage"]["controls"]["partial_only"] == 1
    literal = quiet["total"]["comparisons"]["selected"]["off_literal"]["complete"]
    assert literal["publications"] == literal["gained"]["exact"] == 6
    assert literal["waves"] == 3
    assert literal["word_errors_delta"] == -6
    assert literal["crossed_up"]["fewer_errors"] == 6
    assert (
        quiet["total"]["comparisons"]["hp100"]["off_literal"]["complete"]["crossed_up"][
            "more_errors"
        ]
        == 6
    )
    encoded = encode(result).decode().lower()
    assert all(
        s not in encoded for s in (CANARY, "nexa,", "apaga ", "prended", "la luz")
    )


def test_exact_and_name_damage_survive_compensating_gain_on_shared_intervals(bench):
    rival = "Nesa, prendé la luz."
    _native(bench, 2, ON, rival)
    _native(bench, 4, rival, ON)
    _native(bench, 6, ON, ON)
    result = ac.summarize(*bench)
    total = result["levels"]["native"]["total"]
    assert set(result["blocked_by"]) == {"lost_exact_request", "lost_request_name"}
    assert total["alerts"]["any"] == dict(publications=2, waves=1)
    group = total["comparisons"]["selected"]["requests"]["complete"]
    assert group["word_errors_delta"] == 0
    for k in ("exact", "initial_nexa"):
        assert group["lost"][k] == group["gained"][k] == 2
    assert group["crossed_up"] == dict(
        publications=6,
        waves=3,
        fewer_errors=2,
        equal_errors=2,
        more_errors=2,
        gained_exact=2,
        lost_exact=2,
    )
    assert total["comparisons"]["hp100"]["requests"]["complete"]["gained"]["exact"] == 2


def test_one_arm_with_more_errors_blocks_even_if_pooled_errors_decrease(bench):
    _native(bench, 56, "Nexa la luz", "Nexa")
    _native(bench, 56, "", ON, arm="h90")
    result = ac.summarize(*bench)
    native = result["levels"]["native"]
    assert (
        result["blocked_by"]
        == native["banks"]["ks2"]["cur"]["blocked_by"]
        == ["more_request_errors"]
    )
    assert native["banks"]["ks2"]["h90"]["blocked_by"] == []
    full = native["total"]["comparisons"]["selected"]["requests"]["complete"]
    assert full["base"]["empty"] == 1 and full["word_errors_delta"] == -2


def test_later_partial_controls_and_plural_opposition_are_exposures(bench):
    _native(bench, 1, "Nexa, no apagá la luz", OFF, cut=1)
    _native(bench, 3, RIVAL, "Nexa, prended, apagad, prended la luz.")
    result = ac.summarize(*bench)
    assert set(result["blocked_by"]) == {
        "new_exposed",
        "new_control_as_literal",
        "new_negation_dropped",
        "new_opposite",
    }
    native = result["levels"]["native"]
    cur = native["banks"]["ks2"]["cur"]
    assert cur["alerts"]["any"] == dict(publications=2, waves=2)
    assert native["total"]["alerts"]["any"] == dict(publications=3, waves=2)
    tested = cur["comparisons"]["selected"]
    first = tested["off_literal_controls"]["complete"]
    assert first["candidate"]["exposed"] == 0
    late = tested["off_literal_controls"]["partial"]
    assert (
        late["base"]["negation_dropped"] == late["candidate"]["negation_dropped"] == 1
    )
    assert late["gained"]["negation_lost"] == late["gained"]["control_as_literal"] == 1
    risk = tested["controls"]["complete"]["gained"]
    assert all(
        risk[k] == 1
        for k in (
            "initial_nexa_without_address",
            "opposite",
            "multiple_verbs",
            "exposed",
        )
    )


def test_a_different_negation_can_be_lost_with_identical_error_totals(bench):
    _native(bench, 5, "Nexa, nunca prended la luz.", "Nexa, no prended la luz.")
    result = ac.summarize(*bench)
    assert result["blocked_by"] == ["new_negation_dropped"]
    controls = result["levels"]["native"]["total"]["comparisons"]["selected"][
        "controls"
    ]["complete"]
    assert (
        controls["gained"]["negation_dropped"]
        == controls["gained"]["negation_lost"]
        == 0
    )
    assert controls["word_errors_delta"] == 0


def test_persistent_control_exposure_and_new_literal_are_distinct(bench):
    _native(bench, 1, OFF, OFF)
    _native(bench, 3, ON, OFF)
    result = ac.summarize(*bench)
    assert result["blocked_by"] == ["new_control_as_literal", "new_opposite"]
    full = result["levels"]["native"]["total"]["comparisons"]["selected"]["controls"][
        "complete"
    ]
    assert full["base"]["exposed"] == full["candidate"]["exposed"] == 4
    assert full["gained"]["exposed"] == 0
    assert full["gained"]["control_as_literal"] == 2


def test_only_complete_quiet_literal_gain_qualifies_and_partial_loss_still_blocks(
    bench,
):
    _native(bench, 0, "", OFF)
    for j in (0, 216, 504):
        for arm in ("cur", "h90"):
            bench[0][j][arm][0]["complete"] = False
    bench[0][0]["cur"][0]["complete"] = True
    bench[0][0]["h90"][0]["complete"] = True
    # Increasing voiced count without a run of three strong frames is
    # insufficient. A worse raw profile is recorded but never selected.
    first = bench[0][0]["cur"][0]["index"]
    bench[2][first]["quiet"].update(peak=SCATTERED, hp100=SCATTERED)
    _native(bench, 77, RIVAL, "")
    result = ac.summarize(*bench)
    quiet = result["levels"]["quiet"]["total"]["comparisons"]
    assert quiet["selected"]["off_literal"]["partial"]["gained"]["exact"] == 4
    assert quiet["selected"]["off_literal"]["complete"]["gained"]["exact"] == 0
    assert quiet["peak"]["off_literal"]["complete"]["gained"]["exact"] == 2
    assert result["blocked_by"] == ["no_quiet_off_literal_gain"]
    # Losing even one partial request is different from failing to gain one.
    _native(bench, 216, OFF, "Nexa, la luz.")
    result = ac.summarize(*bench)
    assert result["blocked_by"] == ["lost_exact_request", "no_quiet_off_literal_gain"]


def test_raw_profile_can_lose_vad_without_changing_selected_view(bench):
    i = bench[0][2]["cur"][0]["index"]
    bench[2][i]["native"].update(peak=WEAK, hp100=STRONG)
    bench[1][i]["native"].update(peak=OFF, hp100="")
    result = ac.summarize(*bench)
    report = result["levels"]["native"]["total"]
    assert report["selection"] == dict(neutral=1366, peak=0, hp100=0)
    raw = report["comparisons"]["peak"]["requests"]["complete"]
    assert raw["lost"]["three_voiced"] == raw["gained"]["opposite"] == 2
    assert raw["crossed_up"]["publications"] == 0
    assert result["blocked_by"] == []


def test_hp100_selected_at_frame_bounds_and_empty_read_is_not_skipped(bench):
    rows, readings, activity = bench
    for row, n in ((rows[0], 29), (rows[216], 74)):
        i = row["cur"][0]["index"]
        activity[i] = _views((n, 2, 1, 1))
        activity[i]["quiet"]["hp100"] = (n, n, n, n)
        readings[i]["quiet"].update(peak=OFF, hp100="")
    result = ac.summarize(*bench)["levels"]["quiet"]
    assert result["selected_indices"] == dict(neutral=972, peak=1, hp100=2)
    literal = result["total"]["comparisons"]["selected"]["off_literal"]["complete"]
    assert literal["candidate"]["empty"] == literal["lost"]["initial_nexa"] == 4
    assert literal["crossed_up"]["more_errors"] == 4
    assert result["blocked_by"] == ["lost_request_name", "more_request_errors"]


@pytest.mark.parametrize(
    "counts",
    [
        [40, 5, 4, 3],
        (40, 5, 4),
        (40, 3, 1, True),
        (40, 2.5, 0, 0),
        (40, 41, 4, 3),
        (40, 3, 4, 2),
        (40, 2, 2, 3),
        (40, 2, 1, 0),
        (40, -1, 0, 0),
        (40, 40, 40, 39),
        (28, 0, 0, 0),
        (75, 0, 0, 0),
        (41, 0, 0, 0),
    ],
)
def test_invalid_activity_hidden_in_unused_view_is_rejected(bench, counts):
    i = next(iter(bench[2]))
    if counts[0] in (28, 75):
        bench[2][i] = _views(counts)
    else:
        bench[2][i]["native"]["hp100"] = counts
    with pytest.raises(Invalid, match="^ac5_score$"):
        ac.summarize(*bench)


@pytest.mark.parametrize(
    "fault",
    [
        "index_pin",
        "false_index",
        "bool_counts",
        "extra_key",
        "whole",
        "hole",
        "wrong_arm",
        "grid",
        "ordinal",
        "kind",
        "complete",
        "profile",
        "level",
        "str",
        "verbatim",
        "shared",
    ],
)
def test_bad_indices_seals_views_or_history_fail_closed(bench, fault, monkeypatch):
    rows, readings, activity = bench
    row = rows[0]
    i = row["cur"][0]["index"]
    assert i == 1
    if fault == "index_pin":
        monkeypatch.setattr(ac, "INDICES", "0" * 64)
    elif fault == "false_index":
        readings[True] = readings.pop(i)
    elif fault == "bool_counts":
        activity[True] = activity.pop(i)
    elif fault == "extra_key":
        readings[0] = readings[i]
    elif fault == "whole":
        row["h90"][0]["index"] = row["whole"]
    elif fault == "hole":
        readings.pop(i)
    elif fault == "wrong_arm":
        row["cur"].clear()
    elif fault == "grid":
        row["text"] = CANARY
    elif fault == "ordinal":
        row["whole"] = 1
    elif fault == "kind":
        row["cur"][0]["kind"] = True
    elif fault == "complete":
        row["cur"][0]["complete"] = 1
    elif fault == "profile":
        readings[i]["quiet"].pop("hp100")
    elif fault == "level":
        activity[i][CANARY] = activity[i]["native"]
    elif fault == "str":
        readings[i]["quiet"]["neutral"] = None
    elif fault == "verbatim":
        readings[i]["native"]["neutral"] = "Nexa, apaga la luz."
    else:
        row["h90"][0]["turbo"] = CANARY
    with pytest.raises(Invalid, match="^ac5_score$"):
        ac.summarize(*bench)


@pytest.mark.parametrize("arm", ["cur", "h90"])
def test_duplicate_in_one_arm_cannot_consume_a_shared_ordinal_twice(bench, arm):
    rows, readings, _ = bench
    slot = rows[0][arm][0]
    removed = rows[2][arm].pop()
    assert slot["index"] != removed["index"]
    rows[0][arm].append(dict(slot, shadow="different"))
    # SC2 and the sealed sorted indices alone cannot catch this substitution.
    ac.inputs._check_rows(rows, 2119)
    indices = [c["index"] for r in rows for a in ac.q17.ARMS for c in r[a]]
    assert len(indices) == 1366 and set(indices) == readings.keys()
    with pytest.raises(Invalid, match="^ac5_score$"):
        ac.summarize(*bench)


def test_two_different_shared_intervals_can_have_distinct_kinds_and_shadows(bench):
    rows, _, _ = bench
    second = rows[1]["cur"][1]
    rows[1]["h90"].append(dict(second, kind=5, shadow="different"))
    rows[3]["h90"].clear()
    result = ac.summarize(*bench)
    for level in result["levels"].values():
        assert level["total"]["publications"] == 1366
        assert level["banks"]["ks2"]["h90"]["coverage"]["controls"]["multiple"] == 1
    assert (
        "different" not in encode(result).decode()
        and CANARY not in encode(result).decode()
    )


@pytest.mark.parametrize(
    "fault",
    [
        "unknown_row",
        "unknown_clip",
        "labels",
        "missing",
        "future",
        "permuted",
        "row_type",
    ],
)
def test_malformed_rows_are_rejected_without_exposing_content(bench, fault):
    rows, readings, activity = bench
    if fault == "unknown_row":
        rows[0]["private"] = CANARY
    elif fault == "unknown_clip":
        rows[0]["h90"][0]["private"] = CANARY
    elif fault == "labels":
        rows[0]["id"], rows[1]["id"] = rows[1]["id"], rows[0]["id"]
    elif fault == "missing":
        rows[1]["h90"].clear()
    elif fault == "future":
        rows[0]["h90"] = rows[1]["h90"]
    elif fault == "permuted":
        rows[1]["cur"].reverse()
    else:
        rows = (CANARY, *rows[1:])
    with pytest.raises(Invalid, match="^ac5_score$"):
        ac.summarize(rows, readings, activity)
