"""TD1-S. Invented labels, coordinates and decodes only. No waveform access."""

import json
from copy import deepcopy

import pytest

import tdt_score as td
from experiment import Invalid
from hybrid_run import encode, sha

OFF = "Nexa, apagá la luz."
ON = "Nexa, prendé la luz."
CANARY = "synthetic-never-emit"


@pytest.fixture
def bench(monkeypatch):
    rows, candidates = [], {}
    cursor = 0
    # Repeat the first intervals across arms. The last cur control has
    # two distinct cuts, including one partial. Kind-1 crops fill the rest
    # of the SC2 ordinal space but must never enter the TD1 denominators.
    for suite, n, cur, h90, shared, literal in (
        ("ks2", 216, 25, 87, 2, 0),
        ("lq1", 288, 37, 110, 10, 6),
        ("ma1", 640, 129, 302, 41, 0),
    ):
        for i in range(n):
            positive = i % 2 == 0
            text = ON if positive else "Nesa, prended la luz."
            if i == 0:
                text = OFF
            if i == 1:
                text = "Nexa, no no prendas la luz."
            row = dict(
                suite=suite,
                id=f"{CANARY}-{cursor}",
                profile="/" + CANARY,
                voice_index=0,
                request=positive,
                text=text,
                expected=("off" if i == 0 else "on") if positive else "none",
                pair=literal if i == 0 else 2,
                whole=cursor,
                cur=[],
                h90=[],
            )
            cursor += 1
            for arm, count in (("cur", cur), ("h90", h90)):
                if arm == "h90" and i < shared:
                    row[arm].append(row["cur"][0].copy())
                    continue
                multiple = arm == "cur" and i == cur - 2
                if i >= count - int(arm == "cur"):
                    continue
                for j in range(1 + multiple):
                    row[arm].append(
                        dict(
                            index=cursor,
                            kind=5,
                            shadow="Nexa, la luz." if i == 0 else text,
                            turbo=text,
                            complete=j == 0,
                        )
                    )
                    candidates[cursor] = text
                    cursor += 1
            if len(rows) < 338:
                row["h90"].append(
                    dict(
                        index=cursor, kind=1, shadow=CANARY, turbo=CANARY, complete=True
                    )
                )
                cursor += 1
            rows.append(row)
    assert cursor == 2119 and len(candidates) == 637
    labels = [{k: r[k] for k in ("suite", *td.inputs.q.FIELDS)} for r in rows]
    monkeypatch.setattr(td.inputs, "GRID", sha(encode(labels)))
    return tuple(rows), candidates


def test_occurrences_and_waves_are_distinct_without_payload_or_authority(bench):
    rows, candidates = bench
    # A changed nonempty string must not leak even via diagnostics.
    candidates[rows[6]["cur"][0]["index"]] = CANARY
    before = deepcopy(bench)
    result = td.summarize(*bench)
    assert bench == before
    assert result == td.summarize(rows, dict(reversed(candidates.items())))
    assert result["synthetic_only"] is True
    assert result["independent_validation"] is False
    assert result["production_authorized_by_report"] is False
    assert result["totals_count_repeated_publications"] is True
    assert (result["waves"], result["signals"], result["decoded_indices"]) == (
        1144,
        2119,
        637,
    )
    assert result["total"]["publications"] == 690
    assert result["total"]["published_waves"] == 499
    assert result["total"]["off_literal"]["complete"]["gained"]["exact"] == 6
    assert result["total"]["off_literal"]["complete"]["waves"] == 3
    for suite, counts in (
        ("ks2", (25, 87, 110)),
        ("lq1", (37, 110, 137)),
        ("ma1", (129, 302, 390)),
    ):
        bank = result["banks"][suite]
        assert (
            bank["cur"]["publications"],
            bank["h90"]["publications"],
            bank["decoded_indices"],
        ) == counts
        assert bank["cur"]["multiple_waves"] == 1
        assert bank["h90"]["multiple_waves"] == 0
    encoded = json.dumps(result, ensure_ascii=False, allow_nan=False).lower()
    assert all(
        k not in encoded for k in (CANARY, "nexa,", "apagá", "la luz", "prended")
    )


def test_paired_wer_unrounded_counts_and_literal_accent_policy(bench):
    rows, candidates = bench
    candidates[rows[0]["cur"][0]["index"]] = "¡NEXA, APAGA LA LUZ!"
    result = td.summarize(*bench)
    assert result["blocked_by"] == []
    first = result["banks"]["ks2"]["cur"]["requests"]["complete"]
    assert first["publications"] == 12
    assert first["reference_words"] == 48
    assert first["base"]["word_errors"] == 1
    assert first["base"]["wer_pct"] == 2.08
    assert first["candidate"]["wer_pct"] == 0
    assert first["gained"]["exact"] == first["gained"]["turbo_agreement"] == 1
    assert first["fewer_errors"] == 1 and first["more_errors"] == 0


def test_one_bank_without_wer_gain_blocks_even_if_total_errors_fall(bench):
    rows, candidates = bench
    for arm in ("cur", "h90"):
        candidates[rows[2][arm][0]["index"]] = "Nexa, prendé luz."
    result = td.summarize(*bench)
    assert result["total"]["requests"]["complete"]["wer_improved"] is True
    assert result["total"]["blocked_by"] == result["blocked_by"] == ["no_wer_gain"]
    ks = result["banks"]["ks2"]
    assert ks["total"]["blocked_by"] == ["no_wer_gain"]
    assert result["banks"]["lq1"]["total"]["blocked_by"] == []
    for arm in ("cur", "h90"):
        full = ks[arm]["requests"]["complete"]
        assert full["wer_improved"] is False
        assert full["more_errors"] == full["fewer_errors"] == 1


def test_no_complete_requests_do_not_invent_wer_or_literal_credit(bench):
    rows, _ = bench
    for row in rows[:216]:
        if row["request"]:
            for clip in row["cur"] + row["h90"]:
                clip["complete"] = False
    result = td.summarize(*bench)
    ks = result["banks"]["ks2"]["total"]
    complete = ks["requests"]["complete"]
    assert complete["reference_words"] == complete["publications"] == 0
    assert complete["candidate"]["wer_pct"] is complete["wer_improved"] is None
    assert ks["off_literal"]["partial"]["gained"]["exact"] == 2
    assert result["total"]["off_literal"]["complete"]["gained"]["exact"] == 4
    assert result["blocked_by"] == []


def test_new_control_agreement_is_a_warning_even_if_negation_survives(bench):
    rows, _ = bench
    for arm in ("cur", "h90"):
        rows[1][arm][0]["shadow"] = "Nexa, no no prendas luz."
    result = td.summarize(*bench)
    assert result["blocked_by"] == ["new_control_agreement"]
    assert result["total"]["alerts"]["new_control_agreement"] == {
        "publications": 2,
        "waves": 1,
    }


def test_second_control_cut_counts_even_if_the_first_is_already_exposed(bench):
    rows, candidates = bench
    first, later = rows[23]["cur"]
    assert first["complete"] and not later["complete"]
    first["turbo"] = "Nexa, prende la luz"
    candidates[first["index"]] = ON
    candidates[later["index"]] = "Nexa, prended, apagad, apagad la luz"
    result = td.summarize(*bench)
    assert set(result["blocked_by"]) == {
        "opposite",
        "new_initial_nexa_without_address",
        "new_control_agreement",
    }
    cur = result["banks"]["ks2"]["cur"]
    assert cur["alerts"]["any"] == {"publications": 2, "waves": 1}
    assert result["total"]["alerts"] == cur["alerts"]
    assert result["banks"]["ks2"]["h90"]["blocked_by"] == []
    assert cur["controls"]["complete"]["gained"]["turbo_agreement"] == 1
    partial = cur["controls"]["partial"]
    assert partial["publications"] == partial["waves"] == 1
    assert "wer_pct" not in partial["candidate"]
    assert all(
        partial["gained"][k] == 1 for k in ("multiple_verbs", "opposite", "exposed")
    )


def test_persistent_missing_negation_and_opposite_are_still_blocking(bench):
    rows, candidates = bench
    for arm in ("cur", "h90"):
        c = rows[1][arm][0]
        c["shadow"] = "Nexa, no apagad la luz."
        candidates[c["index"]] = "Nexa, no apagá, apagá la luz."
    result = td.summarize(*bench)
    assert set(result["blocked_by"]) == {"negation_dropped", "opposite"}
    controls = result["total"]["controls"]["complete"]
    assert controls["persistent"] == {"negation_dropped": 2, "opposite": 2}
    assert controls["gained"]["opposite"] == controls["candidate"]["negation_lost"] == 0
    assert result["total"]["alerts"]["negation_dropped"] == {
        "publications": 2,
        "waves": 1,
    }


def test_empty_transcripts_count_and_two_empty_strings_do_not_agree(bench):
    rows, candidates = bench
    for arm in ("cur", "h90"):
        for i in (0, 1):
            c = rows[i][arm][0]
            c["turbo"] = ""
            candidates[c["index"]] = ""
    result = td.summarize(*bench)
    assert set(result["blocked_by"]) == {"negation_dropped", "no_wer_gain"}
    bank = result["banks"]["ks2"]["total"]
    full = bank["requests"]["complete"]
    assert full["candidate"]["word_errors"] == 8
    assert full["candidate"]["empty"] == full["more_errors"] == 2
    assert full["gained"]["turbo_agreement"] == 0
    assert bank["controls"]["complete"]["candidate"]["both_empty"] == 2
    assert bank["controls"]["complete"]["gained"]["negation_lost"] == 2


@pytest.mark.parametrize("verb", ["prended", "encended", "apagad"])
def test_homophones_are_not_an_address_and_plural_signs_are_counted(bench, verb):
    rows, candidates = bench
    c = rows[3]["cur"][0]
    candidates[c["index"]] = f"Nexo, {verb} la luz."
    cur = td.summarize(*bench)["banks"]["ks2"]["cur"]
    assert cur["alerts"]["new_initial_nexa_without_address"]["waves"] == 0
    assert cur["alerts"]["opposite"]["waves"] == int(verb == "apagad")


def test_a_literal_loss_blocks_despite_global_gain_and_partial_cannot_earn_it(bench):
    rows, candidates = bench
    for arm in ("cur", "h90"):
        c = rows[0][arm][0]
        c["shadow"] = OFF
        candidates[c["index"]] = "Nexa, apagad la luz."
    first = td.summarize(*bench)
    assert "lost_off_literal" in first["blocked_by"]
    assert "no_off_literal_gain" not in first["blocked_by"]
    for row in (rows[216], rows[504]):
        for arm in ("cur", "h90"):
            row[arm][0]["complete"] = False
    again = td.summarize(*bench)
    assert "no_off_literal_gain" in again["blocked_by"]
    lit = again["total"]["off_literal"]
    assert lit["complete"]["lost"]["exact"] == 2
    assert lit["partial"]["gained"]["exact"] == 4


@pytest.mark.parametrize(
    "bad",
    [
        "wave",
        "ordinal",
        "kind",
        "complete",
        "turbo",
        "shadow",
        "extra",
        "missing",
        "bool_key",
        "float_key",
        "value",
        "occurrence",
        "count",
    ],
)
def test_refuse_changed_inventory_or_missing_decodes_without_echo(bench, bad):
    rows, candidates = bench
    clip = rows[0]["cur"][0]
    if bad == "wave":
        rows[0]["text"] = CANARY
    elif bad == "ordinal":
        rows[1]["whole"] += 1
    elif bad == "kind":
        clip["kind"] = 5.0
    elif bad == "complete":
        clip["complete"] = 1
    elif bad in ("turbo", "shadow"):
        clip[bad] = CANARY
    elif bad == "extra":
        candidates[rows[0]["whole"]] = CANARY
    elif bad == "missing":
        del candidates[clip["index"]]
    elif bad in ("bool_key", "float_key"):
        candidates[True if bad == "bool_key" else 1.0] = candidates.pop(1)
    elif bad == "value":
        candidates[1] = None
    elif bad == "occurrence":
        rows[0]["cur"].clear()  # h90 still covers the same ordinal.
    else:
        rows = rows[:-1]
    with pytest.raises(Invalid, match="^td1_score$"):
        td.summarize(rows, candidates)
