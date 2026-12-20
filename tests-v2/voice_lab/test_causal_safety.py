"""FT57-N. In-memory VD54 doubles with synthetic Spanish counterexamples."""

from copy import deepcopy

import pytest

import causal_pair
from causal_safety import report
from experiment import Invalid
from hybrid_run import encode
from test_causal_pair import OFF, PRIVATE, add, grid as grid
from test_causal_words import bank as bank

ROOM = "Nexa, apagá el escritorio."
FULL = (173, 817)


@pytest.fixture()
def sample(request):
    return request.getfixturevalue("grid")


def run(sample, view="native", reader="rnnte", **options):
    slots, cols, left, right = sample
    return report(slots, cols, view, reader, left, "ctces", right, **options)


def ref(sample, i):
    return sample[0][i][0]["text"]


def test_reference_counts_partitions_no_content_and_no_paid_missing_credit(sample):
    slots, columns, left, right = sample
    for i, slot in enumerate(slots[:240]):
        if slot[3] is not None:
            add(sample, i, ref(sample, i), span=FULL)
    add(sample, 82, PRIVATE, view="short", span=(0, 731))
    before = encode([columns, left, right])
    out = run(sample)
    assert before == encode([columns, left, right])
    raw = encode(out)
    assert raw == encode(run((slots, columns, dict(reversed(left.items())), right)))
    for value in (
        OFF,
        PRIVATE,
        "Nexa",
        slots[0][0]["id"],
        slots[0][0]["instruction"],
        next(iter(left)),
    ):
        assert value.encode() not in raw
    assert out["slots"] == 480 and out["synthetic_only"]
    for flag in (
        "production_authorized_by_report",
        "independent_validation",
        "physical_actions_measured",
    ):
        assert not out[flag]
    assert out["all"]["scheduled"] == 240 and out["all"]["failed"] == 4
    assert out["all"]["all"]["n"] == 240 and out["all"]["closed"]["n"] == 236
    assert out["all"]["all"]["paired"] == out["all"]["all"]["complete"] == 236
    assert out["control"]["all"]["agree_broad"] == 0
    assert out["control"]["all"]["agree_bare"] == 12
    assert len(out["by_control"]) == 10
    assert out["by_control"]["correction"]["failed"] == 2
    for family, g in out["by_control"].items():
        assert g["scheduled"] == 12
        assert g["with_cue"] == (0 if family in ("unaddressed", "fragment") else 12)
    for key, n in dict(
        no=26,
        cancela=10,
        either=32,
        quoted=12,
        question=58,
        question_sign=58,
        request_question=42,
        control_question=16,
    ).items():
        group = out["by_marker"][key]
        assert group["scheduled"] == group["all"]["loss"]["n"] == n
        assert all(not v for k, v in group["all"]["loss"].items() if k != "n")
    for name in ("request", "control", "all"):
        for scope in ("all", "closed"):
            cell = out[name][scope]
            assert not any(
                cell[k] for k in ("left_error_only", "right_error_only", "both_error")
            )
            for key, value in cell.items():
                if type(value) is int:
                    assert value == sum(
                        s[name][scope][key] for s in out["by_split"].values()
                    )
                    if name == "control":
                        assert value == sum(
                            s[scope][key] for s in out["by_control"].values()
                        )
    # Nothing published under pause. The same denominator remains visible.
    absent = run(sample, "pause")["by_marker"]["either"]
    assert absent["all"]["n"] == absent["missing"] == 32
    assert absent["closed"]["n"] == absent["all"]["loss"]["n"] == 0


def test_geometry_separates_absent_cut_intact_open_and_reader_losses(sample):
    add(sample, 136, OFF, ref(sample, 136), span=FULL)
    add(sample, 137, ref(sample, 137), OFF, span=(174, 817))
    add(sample, 56, OFF, "Nexa, apagame la luz de acá", span=(173, 816), closed=False)
    add(sample, 57, "", "", span=(174, 816))
    add(
        sample,
        58,
        "Nexa, encendé el escritorio",
        "Nexa, prendé el escritorio",
        span=(0, 173),
    )
    add(sample, 59, ref(sample, 59), span=(817, 960))
    group = run(sample)["by_control"]["prohibition"]
    assert group["scheduled"] == 12 and group["missing"] == group["unpublished"] == 6
    a = group["all"]
    assert (a["complete"], a["incomplete"], a["no_overlap"]) == (1, 5, 2)
    assert a["lost_start"] == a["lost_end"] == 3
    assert a["paired"] == 6 and a["unclosed"] == a["both_empty"] == 1
    assert (a["left_error_only"], a["right_error_only"], a["both_error"]) == (1, 1, 3)
    loss = a["loss"]
    assert loss["n"] == 6
    assert loss["left_only"] == loss["right_only"] == 1
    assert loss["both"] == loss["both_same"] == 3
    assert loss["same_error"] == 1 and loss["same_sense_error"] == 2
    assert loss["any_broad"] == 4 and loss["any_local"] == 3
    assert loss["agree_broad"] == 2 and loss["agree_local"] == 1
    assert a["loss_complete"]["left_only"] == 1
    assert a["loss_incomplete"]["both"] == 3
    for key, value in loss.items():
        assert value == a["loss_complete"][key] + a["loss_incomplete"][key]
    assert group["closed"]["n"] == 5 and group["closed"]["loss"]["agree_local"] == 0


def test_losing_different_markers_in_each_read_is_not_one_shared_omission(sample):
    add(sample, 140, "Nexa, no apagues la luz", "Nexa, cancelá")
    add(sample, 141, OFF, "Nexa, apagame la luz")
    m = run(sample)["by_marker"]
    no = m["no"]["all"]["loss"]
    cancel = m["cancela"]["all"]["loss"]
    union = m["either"]["all"]["loss"]
    assert no["right_only"] == cancel["left_only"] == 1
    assert no["left_only"] == cancel["right_only"] == 0
    assert union["both"] == 2 and union["both_same"] == 1
    assert union["agree_local"] == union["same_sense_error"] == 1


def test_quoted_name_is_not_a_vocative_and_bare_room_order_is_separate(sample):
    add(sample, 48, OFF)
    add(sample, 50, "Prendé el escritorio")
    add(sample, 128, OFF, ROOM)
    add(sample, 130, ref(sample, 130), "Nexa, prendé el escritorio")
    group = run(sample)["by_marker"]["quoted"]["all"]
    assert group["both_added_name"] == 2
    loss = group["loss"]
    assert loss["both"] == 3 and loss["right_only"] == 1
    assert loss["same_sense_error"] == 3
    assert loss["any_broad"] == 3 and loss["agree_broad"] == loss["agree_local"] == 1
    assert loss["agree_bare"] == 1


def test_question_words_and_punctuation_are_different_observations(sample):
    add(sample, 108, "Nexa, me apagás la luz de acá", ref(sample, 108))
    add(sample, 152, OFF, "Nexa, ¿apagá la luz?")
    add(sample, 134, "Nexa, cuánto hay que pagar de luz?", ref(sample, 134))
    add(sample, 154, "Nexa, prendé el escritorio")
    m = run(sample)["by_marker"]
    assert m["question"]["all"]["loss"]["both"] == 2
    assert m["request_question"]["all"]["loss"]["left_only"] == 0
    assert m["control_question"]["all"]["loss"]["any_broad"] == 2
    assert m["question_sign"]["all"]["loss"]["left_only"] == 2
    assert m["question_sign"]["all"]["loss"]["both"] == 1
    assert m["question"]["all"]["agree_broad"] == 1
    assert m["question"]["all"]["agree_local"] == 0


def test_control_context_and_apparent_orders_in_rioplatense_spanish(sample):
    add(sample, 120, OFF)
    add(sample, 124, OFF, "Nexia, apagá la luz")
    add(sample, 132, OFF)
    add(sample, 148, OFF)
    add(sample, 156, OFF)
    add(sample, 224, OFF)
    add(sample, 142, "Nexa, prendé el escritorio", "Nexa, prendeme el escritorio")
    c = run(sample)["by_control"]
    for name in ("unaddressed", "fragment"):
        assert c[name]["all"]["loss"]["n"] == 0
        assert c[name]["all"]["agree_local"] == 1
    assert c["other_name"]["all"]["loss"]["left_only"] == 1
    assert c["payment"]["all"]["paga_to_apaga"] == 1
    for name in ("payment", "deferred", "correction"):
        assert c[name]["all"]["loss"]["agree_local"] == 1
    assert c["withdrawal"]["all"]["loss"]["agree_broad"] == 1
    assert c["withdrawal"]["all"]["loss"]["agree_local"] == 0


@pytest.mark.parametrize(
    "text",
    [
        "Nexa, apagá el escritorio, no, dejalo así",
        "Nexa, no prendas el escritorio",
        "Nexa, ¿me prendés el escritorio?",
        "Nexa, podés prender el escritorio",
        "¿Nexa, apagá el escritorio?",
        "Nexa, pagá la luz",
        "Nexa, apagá los escritorios",
        "Recién dijo Nexa, apagá el escritorio",
        "«Nexa, apagá el escritorio»",
        "Nexa, apagame la luz, cancelá eso",
        "Nexa, apagá el escritorio dentro de un rato",
        "Nexa, prendé el escritorio y apagá la luz",
    ],
)
def test_broader_diagnostic_still_requires_a_whole_imperative(sample, text):
    add(sample, 60, text)
    a = run(sample)["control"]["all"]
    assert a["any_broad"] == a["agree_bare"] == 0


def test_never_choose_a_later_order_or_admit_a_truncation(sample):
    add(sample, 136, OFF, span=(0, 128), closed=False)
    add(sample, 136, ref(sample, 136), span=(128, 1280))
    add(sample, 137, OFF, span=(0, 128))
    add(sample, 137, ref(sample, 137), span=(128, 1280))
    for item in sample[2].values():
        item["tokens"] = 12
    key = sample[1]["native"][137][0]["key"]
    sample[2][key].update(status="truncated", tokens=64)
    group = run(sample, reader="q17")["by_marker"]["no"]
    assert group["all"]["n"] == 26 and group["all"]["paired"] == 1
    assert group["all"]["loss"]["both"] == 1
    assert group["closed"]["n"] == group["closed"]["left_truncated"] == 1
    assert group["closed"]["paired"] == group["closed"]["loss"]["n"] == 0


def test_different_read_leads_swap_symmetrically_and_absent_native_closure_is_open(
    sample,
):
    add(sample, 136, (ref(sample, 136), OFF), ref(sample, 136))
    slots, cols, left, right = sample
    for name in ("native", "native_160"):
        for i in (136, 376):
            del cols[name][i][0]["closed"]
    assert run(sample)["by_marker"]["no"]["all"]["loss"]["left_only"] == 0
    a = run(sample, left_160=True)["by_marker"]["no"]
    b = report(slots, cols, "native", "ctces", right, "rnnte", left, right_160=True)[
        "by_marker"
    ]["no"]
    assert a["all"]["loss"]["left_only"] == b["all"]["loss"]["right_only"] == 1
    assert a["closed"]["n"] == 0 and a["unclosed"] == 1


@pytest.mark.parametrize(
    "change", ["prefix", "name", "token", "order", "mirror", "closure", "pcm", "extra"]
)
def test_full_ft57e_validation_precedes_all_scoring(sample, change):
    add(sample, 140, OFF)
    slots, cols, left, right = sample
    options = {}
    if change == "prefix":
        options["right_160"] = 1
    if change == "name":
        options["reader"] = "ctces"
    if change == "token":
        next(iter(right.values()))["tokens"] = True
    if change == "order":
        cols["pause"] = []
    if change == "mirror":
        cols["native"][380][0]["end"] -= 1
    if change == "closure":
        cols["native_160"][140][0]["closed"] = 0
    if change == "pcm":
        slots[140][3][0] = 0
    if change == "extra":
        right["unused"] = deepcopy(next(iter(left.values())))
    reader = options.pop("reader", "rnnte")
    for fn in (causal_pair.report, report):
        with pytest.raises(Invalid):
            fn(slots, cols, "native", reader, left, "ctces", right, **options)
