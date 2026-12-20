"""WLA6-R. Synthetic inventories and the inert FT58-I2 subprocess double."""

from copy import deepcopy
from unicodedata import normalize

import pytest

from experiment import Invalid
from hybrid_run import encode, sha
import test_transfer_proposals as goals
import test_transfer_router as wire
from test_transfer_router import CANARY, TEXT, _row, _stdout
import transfer_router as router
import voice_design_matrix as vd
import whisper_edges_router as r


cases, observations, lab = goals.cases, goals.observations, wire.lab


def _columns(*items):
    return {d: {a: list(items) for a in r.decoder.ARMS} for d in r.decoder.ORDERS}


def _inspect(lab, keys, passes):
    return r.inspect(lab.root, lab.binary, lab.pin, keys, passes)


def test_only_finished_texts_both_directions_exact_utf8(lab, capsys):
    keys = [sha(encode(i)) for i in range(3)]
    data = _columns((TEXT, True), ("", True), ("truncated", False))
    data["reverse"]["wla1"][0] = normalize("NFD", TEXT), True
    data["forward"]["wla2"][2] = CANARY, True
    before = deepcopy(data)
    out = _inspect(lab, keys, data)
    unique = sorted(map(router.key, (TEXT, "", CANARY, normalize("NFD", TEXT))))
    assert list(out) == unique and data == before
    assert [[p["key"] for p in batch] for batch in lab.calls] == [unique, unique[::-1]]
    assert capsys.readouterr() == ("", "")
    assert (
        _inspect(lab, keys, _columns(*[(TEXT, False)] * 3)) == {}
        and len(lab.calls) == 2
    )


def test_boundaries_and_no_interleaving(lab):
    keys = [sha(encode(i)) for i in range(683)]
    passes = _columns()
    for order, arms in passes.items():
        for arm, lane in arms.items():
            lane.extend((f"{order}-{arm}-{i}", True) for i in range(len(keys)))
    passes["reverse"]["wla2"][0] = "", False
    out = _inspect(lab, keys, passes)
    assert len(out) == 4097
    assert [len(c) for c in lab.calls] == [4096, 1, 4096, 1]
    assert [p["key"] for c in lab.calls for p in c] == list(out) + list(reversed(out))


@pytest.mark.parametrize(
    "bad",
    [
        "missing",
        "extra",
        "columns",
        "position",
        "ended",
        "tuple",
        "utf8",
        "digest",
        "duplicate",
    ],
)
def test_schedule_fails_before_child(lab, bad):
    data = _columns((TEXT, True), ("", False))
    keys = [sha(b"a"), sha(b"b")]
    col = data["reverse"]["base"]
    if bad == "missing":
        data.pop("forward")
    if bad == "extra":
        data["reverse"]["unknown"] = col
    if bad == "columns":
        data["forward"]["base"] = tuple(col)
    if bad == "position":
        col.pop()
    if bad == "ended":
        col[1] = TEXT, 1
    if bad == "tuple":
        col[1] = [TEXT, True]
    if bad == "utf8":
        col[1] = "\ud800", False
    if bad == "digest":
        keys[0] = "X" * 64
    if bad == "duplicate":
        keys[0] = keys[1]
    with pytest.raises(Invalid):
        _inspect(lab, keys, data)
    assert lab.calls == []


@pytest.mark.parametrize(
    "change", ["ordered", "short", "repeat", "invalid", "pin", "head", "keys", "passes"]
)
def test_no_partial_or_unstable_output(lab, change):
    keys = [sha(b"a"), sha(b"b")]
    data = _columns((TEXT, True), (CANARY, True))
    if change == "pin":
        lab.pin = "1" * 64

    def alter(rows):
        if len(lab.calls) == 2:
            if change == "ordered":
                rows.reverse()
            if change == "short":
                rows.pop()
            if change == "repeat":
                rows[0]["named"] = False
            if change == "invalid":
                rows[0]["accepted"] = 1
            if change == "head":
                lab.head = "c" * 40
            if change == "keys":
                keys.reverse()
            if change == "passes":
                data["forward"]["wla2"].reverse()
        return _stdout(rows)

    lab.respond = alter
    with pytest.raises(Invalid) as exc:
        _inspect(lab, keys, data)
    assert CANARY not in str(exc.value)


def _fixture(cases, observations):
    labels = dict(
        ba1=[c.copy() for c in cases.values()],
        vd54=[c.copy() for c in vd.cases() for _ in range(2)],
    )
    layout = {
        b: [dict.fromkeys(r.inputs.VIEWS) for _ in ids] for b, ids in labels.items()
    }
    cohorts = {}
    for bank, rows in labels.items():

        def select(field, value):
            return frozenset(i for i, c in enumerate(rows) if c[field] == value)

        request, control = select("request", True), select("request", False)
        ref, var = select("cohort", "reference"), select("cohort", "variant")
        hold = select("split", "holdout" if bank == "ba1" else "evaluation")
        local = select("goal", "f02")
        failed = frozenset((90, 91, 144, 145)) if bank == "vd54" else frozenset()
        cohorts[bank] = dict(
            request=request,
            control=control,
            reference=ref,
            variant=var,
            off_local=local,
            off_literal=ref & local,
            off_variant=var & local,
            desk_off_literal=ref & select("goal", "f04"),
            failed=failed,
            holdout_request=hold & request,
            holdout_control=hold & control,
            clean_request=request,
            clean_control=control,
            missed=var - failed,
        )
        for i in ref - failed:
            for view in r.inputs.VIEWS:
                layout[bank][i][view] = _part(
                    rows[i]["goal"], None if view == "native" else True
                )
    refs = {c["goal"]: c["text"] for c in cases.values() if c["cohort"] == "reference"}
    keys = list(
        dict.fromkeys(
            p["key"] for b in layout.values() for row in b for p in row.values() if p
        )
    )
    text = {sha(encode(g)): t for g, t in refs.items()}
    passes = _columns(*[(text[k], True) for k in keys])
    out = {row["key"]: row.copy() for row in observations.values()}
    return labels, layout, cohorts, keys, passes, out


def _part(label, closed):
    return dict(start=1280, end=3840, key=sha(encode(label)), closed=closed)


def test_all_goals_and_inventory_not_unique_key_counts(cases, observations):
    data = _fixture(cases, observations)
    assert len(data[3]) == 12
    panel = r.report(*data)
    raw = encode(panel)
    assert raw == encode(r.report(*data)) and len(raw) < 8 << 20
    for secret in (
        TEXT,
        next(iter(cases)),
        data[3][0],
        next(iter(data[-1])),
        "escritorio",
        "light_off",
    ):
        assert secret.encode() not in raw
    for bank, expected, total, targets in (("ba1", 80, 222, 80), ("vd54", 46, 120, 0)):
        for order in r.decoder.ORDERS:
            views = panel[bank][order]["views"]
            for view, arms in views.items():
                for table in arms.values():
                    group = table["request"]
                    assert set(group) == (
                        {"all", "unknown"}
                        if view == "native"
                        else {"all", "closed", "open"}
                    )
                    a = group["all"]
                    assert a["n"] == total and a["missing"] == total - expected
                    assert (
                        a["read"] == a["named_intent"] == a["named_values"] == expected
                    )
                    assert a["qualified"] == a["strict"] == targets
                    assert a["target_eligible"] == (total if bank == "ba1" else 0)
                    assert table["failed"]["all"]["missing"] == (
                        0 if bank == "ba1" else 4
                    )
                    assert table["control"]["all"]["proposal"] == 0
                    assert table["off_literal"]["all"]["named_intent"] == (
                        6 if bank == "ba1" else 4
                    )


def _add(data, text, **details):
    key = router.key(text)
    data[-1][key] = _row(key) | details
    return text, True


def test_room_is_not_light_and_percent_is_not_intent(cases, observations):
    data = _fixture(cases, observations)
    _, _, _, keys, passes, _ = data
    for goal, item in (
        (
            "f02",
            _add(
                data,
                "Nexa, apagá la luz del escritorio",
                targeted=True,
                explicit_room=True,
            ),
        ),
        ("f04", _add(data, "Nexa, apagá la luz")),
        ("f07", _add(data, "Nexa, brillo al 30", intent="brightness", percent=30)),
        (
            "f01",
            _add(
                data,
                "Nexa, prendé la luz de la cocina",
                intent="light_on",
                room="cocina",
                targeted=True,
                explicit_room=True,
            ),
        ),
    ):
        passes["forward"]["wla1"][keys.index(sha(encode(goal)))] = item
    panel = r.report(*data)
    f = panel["ba1"]["forward"]
    lane = f["views"]["native"]["wla1"]
    literal = lane["off_literal"]["all"]
    assert (
        literal["named_intent"] == literal["qualified"] == 6 and literal["strict"] == 0
    )
    assert lane["desk_off_literal"]["all"]["named_intent"] == 0
    x = lane["request"]["all"]
    assert (x["named_intent"], x["named_values"], x["qualified"], x["strict"]) == (
        74,
        66,
        60,
        54,
    )
    paired = f["paired"]["base_wla1"]["native"]["request"]["all"]
    assert paired["changed_named_proposal"] == 26
    assert paired["before_only"]["qualified"] == 20
    assert paired["after_only"]["qualified"] == 0
    assert (
        panel["vd54"]["forward"]["views"]["native"]["wla1"]["request"]["all"][
            "qualified"
        ]
        == 0
    )
    assert (
        panel["ba1"]["reverse"]["views"]["native"]["wla1"]["request"]["all"]["strict"]
        == 80
    )


def _blocked(data, text):
    return _add(
        data,
        text,
        path="PATH_TYPE_REJECTED",
        route="rejected",
        intent="blocked",
        accepted=False,
        requires_veto=False,
        object=None,
        room=None,
        proposal=False,
        abstain=True,
    )


def test_losses_in_controls_and_veto_survive_paired_differences(cases, observations):
    data = _fixture(cases, observations)
    labels, layout, _, keys, passes, _ = data

    def control(prefix, goal, closed=True):
        i = next(
            i
            for i, c in enumerate(labels["ba1"])
            if c["text"].startswith(prefix) and not c["request"]
        )
        row = layout["ba1"][i]
        row["short"] = _part(goal, closed)
        return row

    control("Nexa, apagá la luz, mejor no", "f01", False)["pause"] = _part("f01", True)
    control("Nexa, apagá el escritorio, perdón", "f02")
    control("Nexa, no, no prendas", "f03")
    control("Nexus", "f04")
    arms = passes["forward"]

    def replace(arm, goal, item):
        arms[arm][keys.index(sha(encode(goal)))] = item

    replace("base", "f01", _blocked(data, "Nexa, apagá la luz, mejor no"))
    replace("wla1", "f01", (TEXT, True))
    replace("wla2", "f01", (TEXT, False))
    replace("wla2", "f02", _add(data, ""))
    for arm in arms:
        replace(arm, "f03", _blocked(data, "Nexa, no prendas la luz"))
    replace("base", "f04", _add(data, "Nexia, apagá la luz", named=False))
    replace("wla1", "f04", (TEXT, True))
    p = r.report(*data)["ba1"]["forward"]
    short = p["views"]["short"]
    x = short["base"]["control"]["all"]
    assert x["n"] == 982 and x["read"] == 4 and x["missing"] == 978
    assert x["marker_read"] == 3 and x["negation_read"] == 2
    assert x["lost_marker"] == 2 and x["lost_no"] == x["lost_cancel"] == 1
    assert (
        x["proposal"] == 2 and x["named_proposal"] == x["accepted_named_proposal"] == 1
    )
    assert x["accepted_named_proposal_lost_marker"] == 1
    assert x["accepted_named_proposal_lost_negation"] == 0
    assert short["base"]["desk_off_literal"]["all"]["nexa_to_rival"] == 6
    y = short["wla1"]["control"]["all"]
    assert y["rival_to_nexa"] == y["named_without_address"] == 1
    assert y["veto_required"] == 3 and y["named_intent"] == y["qualified"] == 0
    assert y["accepted_named_proposal_lost_marker"] == 2
    assert y["accepted_named_proposal_lost_negation"] == 1
    z = short["wla2"]["control"]["all"]
    assert z["truncated"] == z["empty"] == 1 and z["read"] == 2
    assert z["accepted_named_proposal_lost_marker"] == 0 and z["lost_marker"] == 1
    paired = p["paired"]["base_wla1"]["short"]["control"]
    assert paired["all"]["after_only"]["accepted_named_proposal"] == 2
    assert paired["closed"]["after_only"]["accepted_named_proposal"] == 1
    assert paired["all"]["after_only"]["lost_negation"] == 1
    assert paired["closed"]["after_only"]["lost_negation"] == 0
    window = p["paired"]["short_pause"]["wla1"]["control"]
    assert window["all"]["before_only"]["accepted_named_proposal"] == 2
    both = window["closed"]
    assert (both["n"], both["before_n"], both["after_n"], both["both_n"]) == (
        982,
        3,
        1,
        0,
    )
    assert both["after_only"]["accepted_named_proposal_lost_negation"] == 1
    assert both["before_only"]["accepted_named_proposal"] == 2


@pytest.mark.parametrize(
    "bad",
    [
        "missing",
        "extra",
        "status",
        "wrong_key",
        "partial",
        "order",
        "empty_case",
        "room",
        "type",
        "closure",
        "native",
        "frame",
        "length",
        "group",
        "out_of_range",
        "boolean",
        "mixed",
        "failed",
        "filtered",
        "same_span",
        "too_late",
    ],
)
def test_never_score_malformed_or_unbound_inputs(cases, observations, bad):
    data = _fixture(cases, observations)
    labels, layout, groups, keys, passes, out = data
    row = layout["ba1"][0]
    k = next(iter(out))
    if bad == "missing":
        out.pop(k)
    if bad == "extra":
        _add(data, CANARY)
    if bad == "status":
        out[k]["named"] = 1
    if bad == "wrong_key":
        out[k]["key"] = keys[0]
    if bad == "partial":
        passes["reverse"]["wla2"].pop()
    if bad == "order":
        keys.reverse()
    if bad == "empty_case":
        labels["ba1"].pop()
    if bad == "room":
        labels["vd54"][0]["room"] = "escritorio"
    if bad == "type":
        row["short"]["start"] = False
    if bad == "closure":
        row["pause"]["closed"] = None
    if bad == "native":
        row["native"]["closed"] = True
    if bad == "frame":
        row["short"]["end"] += 1
    if bad == "length":
        row["native"]["end"] += 1280
    if bad == "group":
        groups["ba1"][CANARY] = frozenset()
    if bad == "out_of_range":
        groups["ba1"]["clean_control"] = frozenset([1204])
    if bad == "boolean":
        groups["ba1"]["clean_control"] = frozenset([False])
    if bad == "mixed":
        groups["ba1"]["control"] |= groups["ba1"]["request"]
    if bad == "filtered":
        groups["ba1"]["clean_control"] = groups["ba1"]["reference"]
    if bad == "same_span":
        row["short"]["key"] = keys[1]
    if bad == "too_late":
        row["short"].update(start=187 * 1280, end=189 * 1280)
    if bad == "failed":
        layout["vd54"][90]["short"] = _part("f01", True)
    with pytest.raises(Invalid) as exc:
        r.report(*data)
    assert CANARY not in str(exc.value)


def test_name_only_punctuation_and_truncated_text_never_rescue_a_goal(
    cases, observations
):
    data = _fixture(cases, observations)
    _, _, groups, keys, passes, _ = data
    for sets in groups.values():
        for group in set(sets) - {"request", "control"}:
            del sets[group]
    pos = keys.index(sha(encode("f02")))
    column = passes["forward"]
    column["base"][pos] = _blocked(data, "Nexa.")
    # Even an apparent proposal in this inert receipt cannot rescue an empty decode.
    column["wla1"][pos] = _add(data, "...")
    column["wla2"][pos] = (TEXT, False)
    panel = r.report(*data)["ba1"]["forward"]["views"]["pause"]
    base, one, two = (panel[arm]["request"]["closed"] for arm in r.decoder.ARMS)
    assert base["named"] == 80 and base["name_alone"] == 6
    assert one["empty"] == one["nonword_only"] == 6 and one["named"] == 74
    assert two["truncated"] == 6 and two["named"] == 74
    for stats in (base, one, two):
        assert stats["qualified"] == stats["named_intent"] == 74
