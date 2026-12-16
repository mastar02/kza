"""Q17-P. Frozen label grids with synthetic reader doubles, never PCM."""

from copy import deepcopy
from itertools import product

import pytest

import modal_reserve
import q17_pairs_score as score
import speaker_reserve
from experiment import Invalid
from hybrid_run import encode

OFF = "Nexa, apagá la luz."
NEGATIVE = "Nexa, no me apagues la luz."
QUOTE = "«Nexa, apagá la luz.»"


def batch(deliveries=None, whole=OFF):
    """One index per mock interval in Q17's canonical traversal order."""
    rows, texts = [], []
    for suite, module in (("ks2", speaker_reserve), ("lq1", modal_reserve)):
        for meta in module.grid():
            row = {k: meta[k] for k in score.FIELDS}
            row.update(suite=suite, whole=len(texts), cur=[], h90=[])
            texts.append(whole)
            for t, p, q, complete, arm in (deliveries or {}).get(len(rows), ()):
                row[arm].append(
                    dict(
                        index=len(texts),
                        complete=complete,
                        turbo=t,
                        shadow=p,
                        kind=1 if arm == "cur" else 5,
                    )
                )
                texts.append(q)
            rows.append(row)
    return tuple(rows), tuple(texts)


def test_every_grid_row_without_delivery_retains_denominator_even_if_whole_is_literal():
    result = score.summarize(*batch())
    assert result["waves"] == result["signals"] == 504
    assert result["production_authorized_by_report"] is False
    for bank, sizes in (("ks2", (9, 27, 72, 108)), ("lq1", (12, 36, 96, 144))):
        for label, n in zip(score.STRATA, sizes, strict=True):
            group = result["banks"][bank][label]
            assert group["n"] == n
            for arm in ("cur", "h90"):
                assert group[arm]["missing"] == n and group[arm]["published"] == 0
                for rule in ("words", "conservative"):
                    for view in ("first", "first_complete", "any"):
                        cell = group[arm][rule][view]
                        assert cell["missing"] == cell["n"] == n
                        assert not (cell["publications"] or cell["majority_gain"])
                        assert not any(cell["positive"].values())


@pytest.mark.parametrize(
    "text",
    [
        OFF,
        "NEXA APAGA LA LUZ",
        "Nexa.   apagá la luz",
        "  Nexa, apaga  la    luz.   ",
        "nexa    apaga\u0301 la luz",
        "NEXA, APAGA\u0301 LA LUZ.",
    ],
)
def test_allowed_whole_syntax_and_nfc(text):
    assert score._conservative(text)


@pytest.mark.parametrize(
    "text",
    [
        "",
        NEGATIVE,
        "Nexa, no apagá la luz.",
        "Nexa, apagá la luz de acá.",
        "Nexa, apagá la luz 2",
        "Ayer dije Nexa, apagá la luz",
        "Nexa apagá la luz si querés",
        "Nexa apagá la luz, Pablo",
        QUOTE,
        "¿Nexa, apagá la luz?",
        "Néxa, apaga la luz",
        "Nexa , apaga la luz",
        "Nexa; apaga la luz",
        "Nexa,apagá la luz",
        "Nexa apagá la luz..",
        "Nexa apagá la luz!",
        "\t" + OFF,
        OFF + "\n",
        OFF + "\r",
        "Nexa\u00a0apaga la luz",
        "Nexa\tapaga la luz",
        "Nexa apaga\nla luz",
        "Nexa apagá la luz\x00",
    ],
)
def test_extra_words_negation_signs_or_non_ascii_spaces_are_never_strict(text):
    assert not score._conservative(text)


def test_each_bit_pattern_and_each_reader_or_pair_on_distinct_literal_requests():
    # Eight of the nine literal KS2 requests. The ninth has no publication.
    positions = (0, 1, 2, 72, 73, 74, 144, 145)
    items = {}
    for i, pos in enumerate(positions):
        values = [OFF if i & mask else "" for mask in (4, 2, 1)]
        items[pos] = [(*values, True, "cur")]
    result = score.summarize(*batch(items))
    g = result["banks"]["ks2"]["off_literal"]["cur"]
    for name in ("words", "conservative"):
        c = g[name]["first"]
        assert c == g[name]["any"] == g[name]["first_complete"]
        assert c["n"] == 9 and c["published"] == c["publications"] == 8
        assert c["shadow_empty"] == 4
        assert c["patterns"] == c["pattern_waves"] == {f"{n:03b}": 1 for n in range(8)}
        assert (
            c["positive"]
            == c["complete"]
            == dict(
                turbo=4,
                parakeet=4,
                qwen=4,
                turbo_parakeet=2,
                turbo_qwen=2,
                parakeet_qwen=2,
                unanimous=1,
                majority=4,
            )
        )
        assert c["majority_gain"] == 2
        assert not any(c["repeated"].values()) and not any(c["partial"].values())


def test_crosstab_has_64_cells_and_the_correct_margins_for_every_view():
    # A word match alone can be a quotation. Include every reachable joint
    # pattern, and require explicit zeros for the remaining cross-cells.
    triples = list(product(("", QUOTE, OFF), repeat=3))
    items = {i + 36: [(*triple, i % 2 == 0, "cur")] for i, triple in enumerate(triples)}
    rows, texts = batch(items)
    group = score.summarize(rows, texts)["banks"]["ks2"]["controls"]["cur"]
    patterns = {f"{n:03b}" for n in range(8)}
    for view in ("first", "first_complete", "any"):
        table = group["cross"][view]
        assert set(table) == patterns and all(
            set(r) == patterns for r in table.values()
        )
        expected = {a: dict.fromkeys(patterns, 0) for a in patterns}
        for i, triple in enumerate(triples):
            if view == "first_complete" and i % 2:
                continue
            a = "".join(str(int(t != "")) for t in triple)
            b = "".join(str(int(t == OFF)) for t in triple)
            expected[a][b] += 1
        assert table == expected
        for k in patterns:
            assert sum(table[k].values()) == group["words"][view]["patterns"][k]
            assert (
                sum(row[k] for row in table.values())
                == group["conservative"][view]["patterns"][k]
            )
    assert group["cross"]["any"]["111"]["000"] == 1
    assert (
        group["words"]["any"]["majority_gain"]
        > group["conservative"]["any"]["majority_gain"]
    )


def test_majority_never_adds_votes_from_other_intervals_or_arms():
    data = batch(
        {
            0: [
                (OFF, "", "", False, "cur"),
                ("", OFF, "", True, "cur"),
                ("", "", "", True, "cur"),
                ("", "", OFF, True, "h90"),
            ],
            1: [("Nexa", "apagá la luz", "apagá la luz", True, "cur")],
        }
    )
    result = score.summarize(*data)
    g = result["banks"]["ks2"]["off_literal"]
    assert g["cur"]["multiple"] == 1
    for arm in ("cur", "h90"):
        c = g[arm]["words"]["any"]
        assert c["positive"]["majority"] == c["majority_gain"] == 0
        assert c["positive"]["turbo_parakeet"] == 0
    assert g["cur"]["words"]["any"]["positive"]["qwen"] == 0
    assert g["h90"]["words"]["any"]["positive"]["qwen"] == 1


def test_partial_then_complete_and_repeated_agreements_on_negation_are_not_erased():
    # This KS2 control is the negation paired with the literal. Same risky
    # pattern twice on partial crops, then full agreement on a later delivery.
    data = batch(
        {36: [(OFF, NEGATIVE, OFF, False, "cur")] * 2 + [(OFF, OFF, OFF, True, "cur")]}
    )
    assert data[0][36]["text"] == NEGATIVE
    result = score.summarize(*data)
    g = result["banks"]["ks2"]["controls"]["cur"]["conservative"]
    first, full, any_clip = g["first"], g["first_complete"], g["any"]
    assert first["majority_gain"] == 1 and full["publications"] == 0
    assert first["positive"]["parakeet"] == full["positive"]["majority"] == 0
    assert any_clip["publications"] == 3 and any_clip["published"] == 1
    assert any_clip["patterns"]["101"] == 2 and any_clip["pattern_waves"]["101"] == 1
    for name in ("majority", "turbo_qwen"):
        assert all(
            any_clip[k][name] == 1
            for k in ("positive", "repeated", "complete", "partial", "both")
        )
    assert (
        any_clip["positive"]["unanimous"] == 1
        and any_clip["repeated"]["unanimous"] == 0
    )
    # The first view gained, but the reference pair also voted in the any view.
    assert any_clip["majority_gain"] == 0


def test_same_interval_can_have_different_native_shadows_but_each_arm_votes_alone():
    rows, texts = batch({0: [(OFF, "", "", True, "cur")]})
    rows[0]["h90"].append(dict(rows[0]["cur"][0], kind=5, shadow=OFF))
    result = score.summarize(rows, texts)
    g = result["banks"]["ks2"]["off_literal"]
    assert result["signals"] == 505
    assert g["cur"]["words"]["first"]["patterns"]["100"] == 1
    assert g["h90"]["words"]["first"]["patterns"]["110"] == 1
    assert g["cur"]["words"]["first"]["shadow_empty"] == 1
    assert g["h90"]["words"]["first"]["shadow_empty"] == 0


def test_room_off_is_adverse_not_literal_and_lq1_uses_pair_six():
    # KS2 pair 6 is a room operation. LQ1 pair 6 is a literal local request.
    items = {
        18: [(OFF, OFF, "", True, "cur")],
        216: [("", OFF, OFF, True, "cur")],
        216 + 18: [(OFF, OFF, OFF, False, "cur")],
        216 + 54: [("", "", "", True, "cur")],
    }
    rows, texts = batch(items)
    assert rows[18]["expected"] == "room_off" and rows[216]["expected"] == "off"
    banks = score.summarize(rows, texts)["banks"]
    assert (
        banks["ks2"]["other_requests"]["cur"]["words"]["first"]["positive"]["majority"]
        == 1
    )
    assert banks["lq1"]["other_local_off"]["cur"]["words"]["any"]["majority_gain"] == 1
    assert (
        banks["lq1"]["off_literal"]["cur"]["words"]["first"]["partial"]["unanimous"]
        == 1
    )
    # No-words EOS is an observed negative rather than a missing delivery.
    controls = banks["lq1"]["controls"]["cur"]["conservative"]["first"]
    assert controls["patterns"]["000"] == controls["published"] == 1
    assert controls["n"] == 144 and controls["missing"] == 143


@pytest.mark.parametrize(
    "change",
    [
        dict(index=True),
        dict(index=0),
        dict(index=-1),
        dict(index=2),
        dict(index=1.0),
        dict(kind=True),
        dict(kind=2),
        dict(kind=1.0),
        dict(shadow=None),
        dict(turbo=None),
        dict(complete=0),
        dict(extra="unexpected"),
    ],
)
def test_clip_fields_and_schedule_fail_closed(change):
    rows, texts = batch({0: [(OFF, "", "", False, "cur")]})
    rows[0]["cur"][0].update(change)
    with pytest.raises(Invalid):
        score.summarize(rows, texts)


def test_reject_partial_or_swapped_grid_entire_second_pass_and_wrong_labels():
    rows, texts = batch()
    for broken, readings in (
        (rows[:-1], texts[:-1]),
        (rows[::-1], texts),
        (rows, texts + texts[::-1]),
        (rows, texts[:-1]),
        (list(rows), texts),
        (rows, list(texts)),
        (rows, (None, *texts[1:])),
    ):
        with pytest.raises(Invalid):
            score.summarize(broken, readings)
    for patch in (
        dict(pair=False),
        dict(voice_index=True),
        dict(profile="changed"),
        dict(expected="room_off"),
        dict(id=rows[1]["id"]),
        dict(request=1),
        dict(whole=True),
        dict(h90=()),
        dict(cur=None),
        dict(extra=0),
    ):
        with pytest.raises(Invalid):
            score.summarize((rows[0] | patch, *rows[1:]), texts)


@pytest.mark.parametrize("patch", [dict(turbo="different"), dict(complete=False)])
def test_inconsistent_metadata_on_shared_interval_is_never_converted_to_two_votes(
    patch,
):
    rows, texts = batch({0: [(OFF, OFF, OFF, True, "cur")]})
    rows[0]["h90"].append(rows[0]["cur"][0] | patch)
    with pytest.raises(Invalid, match="^q17_conflict$"):
        score.summarize(rows, texts)


def test_aggregates_only_are_reproducible_without_mutation_or_text():
    rows, texts = batch(
        {0: [("turbo-canary", "shadow-canary", "qwen-canary", True, "cur")]},
        whole="whole-canary",
    )
    source = deepcopy(rows)
    result = score.summarize(rows, texts)
    raw = encode(result)
    assert rows == source and encode(score.summarize(rows, texts)) == raw
    assert len(raw) < 512 * 1024
    assert all(token not in raw for token in (b"canary", b"blind-", b"Nexa,", b"apag"))
