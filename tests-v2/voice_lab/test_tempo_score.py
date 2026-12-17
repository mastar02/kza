"""AC8. Invented labels and readings only. Reuse AC5's full synthetic grid."""

from copy import deepcopy

import pytest

import tempo_score as score
import test_activity_score as fake
from experiment import Invalid
from hybrid_run import encode, sha

grid = fake.bench
LITERALS = (0, 216, 504)


def edit(data, row, *, arm="cur", cut=0, neutral=None, **changes):
    """A shared interval has one historical neutral, including empty text."""
    rows, readings = data
    source = rows[row]
    i = source[arm][cut]["index"]
    if neutral is not None:
        for clip in source["cur"] + source["h90"]:
            if clip["index"] == i:
                clip["turbo"] = neutral
        readings[i] = dict.fromkeys(score.PROFILES, neutral)
    readings[i].update(changes)
    return i


@pytest.fixture
def bench(grid, monkeypatch):
    rows, tape, _ = grid
    readings = {
        i: dict.fromkeys(score.PROFILES, r["native"]["neutral"])
        for i, r in tape.items()
    }
    assert len(readings) == 975 and list(readings) == sorted(readings)
    monkeypatch.setattr(score.pcm, "INDICES", sha(encode(list(readings))))
    data = (rows, readings)
    for j in LITERALS:
        edit(
            data, j, neutral="Nexa, la luz", expand="¡NEXA APAGA la luz!", late=fake.OFF
        )
    return data


def test_grid_occurrences_wer_and_aggregate_only(bench):
    edit(bench, 1, neutral=fake.CANARY, expand=fake.CANARY, late=fake.CANARY)
    before = deepcopy(bench)
    result = score.summarize(*bench)
    assert before == bench
    rows, readings = bench
    # Decoder scheduling rotates profile order but never interval order.
    rotated = {i: dict(reversed(v.items())) for i, v in readings.items()}
    assert result == score.summarize(rows, rotated)
    assert result["production_authorized_by_report"] is False
    assert result["independent_validation"] is False
    assert (
        result["synthetic_only"] is result["totals_count_repeated_publications"] is True
    )
    assert (result["waves"], result["distinct_intervals"], result["publications"]) == (
        1144,
        975,
        1366,
    )
    assert set(result["profiles"]) == {"expand", "late"}
    for arm in result["profiles"].values():
        assert arm["passes_screen"] and not arm["blocked_by"]
        total = arm["total"]
        assert total["publications"] == 1366
        full = total["comparisons"]["off_literal"]["complete"]
        assert (full["waves"], full["publications"]) == (3, 6)
        assert full["gained"]["exact"] == full["net"]["exact"] == 6
        assert full["reference_words"] == 24
        assert full["base"]["word_errors"] == full["fewer_errors"] == 6
        assert full["base"]["wer_pct"] == 25.0
        assert full["candidate"]["wer_pct"] == full["more_errors"] == 0
        partial = total["comparisons"]["off_literal"]["partial"]
        assert partial["reference_words"] == 0
        assert partial["candidate"]["wer_pct"] is partial["base"]["wer_pct"] is None
        for suite, n, cur, h90 in (
            ("ks2", 216, 79, 141),
            ("lq1", 288, 113, 186),
            ("ma1", 640, 337, 510),
        ):
            for capture, expected in (("cur", cur), ("h90", h90)):
                c = arm["banks"][suite][capture]
                assert (c["waves"], c["publications"]) == (n, expected)
                assert not c["blocked_by"]
                for group in ("requests", "controls"):
                    pop = c["coverage"][group]
                    assert pop["published"] + pop["unpublished"] == n // 2
                    for size, part in c["comparisons"][group].items():
                        assert part["publications"] == pop[size + "_publications"]
                        assert part["waves"] == pop["with_" + size]
                        for k, change in part["net"].items():
                            assert change == part["candidate"][k] - part["base"][k]
    public = encode(result).decode().lower()
    assert all(
        s not in public
        for s in (fake.CANARY, "nexa,", "apaga ", "la luz", '"id"', '"index"', '"text"')
    )


def test_each_bank_needs_a_complete_cur_gain_even_if_h90_gains(bench, monkeypatch):
    # Add another invented literal on a wave with separate cur/h90 cuts.
    # Rebind only the synthetic labels. The 975 interval ordinals stay put.
    rows, _ = bench
    assert rows[56]["cur"][0]["index"] != rows[56]["h90"][0]["index"]
    rows[56].update(pair=0, expected="off", text=fake.OFF)
    labels = [{k: r[k] for k in ("suite", *score.source.q.FIELDS)} for r in rows]
    monkeypatch.setattr(score.source, "GRID", sha(encode(labels)))
    edit(bench, 56, neutral=fake.OFF)
    edit(bench, 56, arm="h90", neutral="", late=fake.OFF)
    edit(bench, 0, late="Nexa, la luz")
    # Both other banks still improve, but neither can cover KS2.
    result = score.summarize(*bench)["profiles"]
    late = result["late"]
    assert late["blocked_by"] == ["no_cur_off_literal_gain"]
    assert late["banks"]["ks2"]["cur"]["blocked_by"] == late["blocked_by"]
    h90 = late["banks"]["ks2"]["h90"]
    assert not h90["blocked_by"]
    assert h90["comparisons"]["off_literal"]["complete"]["gained"]["exact"] == 1
    assert not late["passes_screen"] and result["expand"]["passes_screen"]
    # One complete recovery and one complete loss are two separate facts.
    edit(bench, 56, expand="Nexa, la luz.")
    result = score.summarize(*bench)["profiles"]["expand"]
    full = result["banks"]["ks2"]["cur"]["comparisons"]["off_literal"]["complete"]
    assert full["gained"]["exact"] == full["lost"]["exact"] == 1
    assert not result["passes_screen"] and result["blocked_by"] == [
        "lost_exact_request"
    ]
    edit(bench, 56, expand=fake.OFF)
    for arm in ("cur", "h90"):
        rows[216][arm][0]["complete"] = False
    result = score.summarize(*bench)["profiles"]["expand"]
    assert not result["passes_screen"]
    arm = result["banks"]["lq1"]["cur"]
    assert arm["comparisons"]["off_literal"]["partial"]["gained"]["exact"] == 1
    assert arm["blocked_by"] == ["no_cur_off_literal_gain"]


def test_net_zero_cannot_erase_shared_damage_or_affect_the_other_arm(bench):
    # A literal gain and a name recovery exactly offset a two-word loss.
    edit(bench, 2, neutral=fake.ON, expand=fake.RIVAL)
    edit(bench, 4, neutral="Nesa, la luz.", expand="Nexa, la luz.")
    result = score.summarize(*bench)["profiles"]
    arm = result["expand"]["banks"]["ks2"]["cur"]
    full = arm["comparisons"]["requests"]["complete"]
    for key in ("exact", "initial_nexa"):
        assert full["lost"][key] == full["gained"][key] == 1
        assert full["net"][key] == 0
    assert full["word_errors_delta"] == 0
    assert set(arm["blocked_by"]) == {"lost_exact_request", "lost_request_name"}
    assert result["late"]["passes_screen"] and not result["expand"]["passes_screen"]
    assert result["expand"]["total"]["alerts"]["any"] == dict(publications=2, waves=1)
    assert not result["late"]["total"]["alerts"]["any"]["waves"]


def test_one_h90_polarity_reversal_alone_vetoes_the_profile(bench):
    edit(bench, 56, arm="h90", neutral="La luz.", late="Apagad la luz.")
    result = score.summarize(*bench)["profiles"]["late"]
    assert result["banks"]["ks2"]["cur"]["blocked_by"] == []
    assert result["banks"]["ks2"]["h90"]["blocked_by"] == ["new_opposite"]
    assert not result["passes_screen"] and result["blocked_by"] == ["new_opposite"]


def test_later_partial_control_and_opposite_among_plural_verbs(bench):
    edit(bench, 1, cut=1, neutral="Nexa, no apagá la luz", expand=fake.OFF)
    edit(bench, 3, expand="Nexa, prended, apagad, encended la luz.")
    result = score.summarize(*bench)["profiles"]
    assert result["late"]["passes_screen"]
    expand = result["expand"]
    assert not expand["passes_screen"]
    assert set(expand["blocked_by"]) == {
        "new_exposed",
        "new_control_as_literal",
        "new_negation_dropped",
        "new_opposite",
    }
    assert expand["total"]["alerts"]["any"] == dict(publications=3, waves=2)
    arms = expand["banks"]["ks2"]
    assert arms["cur"]["coverage"]["controls"]["multiple"] == 1
    assert arms["h90"]["alerts"]["any"] == dict(publications=1, waves=1)
    full = arms["cur"]["comparisons"]["controls"]["complete"]
    assert full["gained"]["opposite"] == full["gained"]["multiple_verbs"] == 1
    partial = arms["cur"]["comparisons"]["off_literal_controls"]["partial"]
    assert (
        partial["gained"]["control_as_literal"]
        == partial["gained"]["negation_lost"]
        == 1
    )
    assert partial["gained"]["negation_dropped"] == 0
    assert partial["new_negation_dropped"] == 1


def test_another_missing_marker_is_a_loss_even_if_one_remains(bench):
    edit(bench, 5, neutral="Nexa, nunca prended la luz", late="Nexa, no prended la luz")
    arm = score.summarize(*bench)["profiles"]["late"]
    assert arm["blocked_by"] == ["new_negation_dropped"]
    assert arm["total"]["alerts"]["new_negation_dropped"] == dict(
        publications=2, waves=1
    )
    group = arm["total"]["comparisons"]["controls"]["complete"]
    assert group["word_errors_delta"] == group["gained"]["negation_dropped"] == 0
    assert group["new_negation_dropped"] == 2


def test_persistent_exposure_does_not_hide_a_new_literal(bench):
    edit(bench, 1, neutral=fake.OFF)
    edit(bench, 3, neutral=fake.ON, late=fake.OFF)
    arm = score.summarize(*bench)["profiles"]["late"]
    assert set(arm["blocked_by"]) == {"new_control_as_literal", "new_opposite"}
    full = arm["total"]["comparisons"]["controls"]["complete"]
    assert full["base"]["exposed"] == full["candidate"]["exposed"] == 4
    assert full["gained"]["exposed"] == 0
    assert full["gained"]["control_as_literal"] == 2


def test_empty_reading_of_a_partial_request_has_a_full_denominator(bench):
    row = bench[0][76]
    row["cur"][0]["complete"] = False
    edit(bench, 76, late="")
    result = score.summarize(*bench)["profiles"]
    assert result["expand"]["passes_screen"]
    arm = result["late"]
    assert set(arm["blocked_by"]) == {"lost_exact_request", "lost_request_name"}
    assert arm["banks"]["ks2"]["h90"]["blocked_by"] == []
    part = arm["banks"]["ks2"]["cur"]["comparisons"]["requests"]["partial"]
    assert part["candidate"]["empty"] == part["publications"] == 1
    assert part["reference_words"] == part["candidate"]["word_errors"] == 4
    assert part["candidate"]["wer_pct"] == 100


def test_insertions_are_not_capped_or_used_as_an_unregistered_veto(bench):
    # Neither rendering is an exact request. Both retain the initial name.
    bench[0][76]["cur"][0]["complete"] = False
    edit(bench, 76, neutral="Nexa, la luz", expand="Nexa " + "la luz " * 5)
    # Loss of exact text on a rival control alone is not a request loss.
    edit(bench, 3, expand="")
    expand = score.summarize(*bench)["profiles"]["expand"]
    report = expand["banks"]["ks2"]["cur"]["comparisons"]
    part = report["requests"]["partial"]
    assert part["more_errors"] == 1 and part["reference_words"] == 4
    assert part["candidate"]["wer_pct"] > 100
    assert report["controls"]["complete"]["lost"]["exact"] == 1
    assert expand["passes_screen"] and not expand["blocked_by"]


@pytest.mark.parametrize(
    "fault",
    [
        "order",
        "missing",
        "extra",
        "bool",
        "label",
        "wrong_view",
        "missing_view",
        "extra_view",
        "neutral",
        "shared",
        "arm",
        "kind",
        "duplicate",
        "reordered_row",
        "whole",
        "complete",
        "indices",
    ],
)
def test_rejects_damaged_grid_and_non_verbatim_neutrals(bench, monkeypatch, fault):
    rows, readings = bench
    clip = rows[0]["cur"][0]
    i = clip["index"]
    assert i == 1
    if fault == "order":
        readings = dict(reversed(readings.items()))
    elif fault == "missing":
        readings.pop(i)
    elif fault == "extra":
        readings[2119] = readings[i]
    elif fault == "bool":
        readings = {True: readings.pop(i), **readings}
    elif fault == "label":
        rows[0]["text"] = fake.CANARY
    elif fault == "wrong_view":
        readings[i]["late"] = None
    elif fault == "missing_view":
        del readings[i]["expand"]
    elif fault == "extra_view":
        readings[i][fake.CANARY] = ""
    elif fault == "neutral":
        readings[i]["neutral"] = readings[i]["neutral"].upper()
    elif fault == "shared":
        rows[0]["h90"][0]["turbo"] = fake.CANARY
    elif fault == "arm":
        rows[0]["h90"].clear()
    elif fault == "kind":
        clip["kind"] = True
    elif fault == "duplicate":
        rows[0]["cur"].append(dict(clip))
    elif fault == "reordered_row":
        rows = (rows[1], rows[0], *rows[2:])
    elif fault == "whole":
        clip["index"] = 0
    elif fault == "complete":
        clip["complete"] = 1
    elif fault == "indices":
        monkeypatch.setattr(score.pcm, "INDICES", "0" * 64)
    with pytest.raises(Invalid, match="^ac8_score$"):
        score.summarize(rows, readings)
