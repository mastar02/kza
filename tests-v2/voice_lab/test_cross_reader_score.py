"""CR187-S. Only artificial crops, synthetic utterances and inert receipts."""

from copy import deepcopy

import numpy as np
import pytest

import cross_reader_score as lab
from experiment import Invalid
from hybrid_run import encode, sha
from test_ct2_outcome import _tapes
from test_fresh_proposals import _blocked
from test_transfer_router import _row
from transfer_router import key

F = 1280
OFF, ON = "Nexa, apagá la luz", "Nexa, prendé la luz"
RIVAL, PREAMBLE = "Nexia, apagá la luz", "Dice Nexa, apagá la luz"
SAME, ALIAS = "NEXA. Apaga la luz.", "Nexa, apagame la luz"
NEG = "Nexa, no apagues la luz"
# Two literal requests and two rival controls (near, far), one prohibition.
NEAR, FAR, OTHER, OTHER_FAR, NO = 82, 83, 124, 125, 136


def _grid():
    slots, pcm, layout = [], {}, []
    catalog = lab.observer.catalog
    for i, case in enumerate(lab.observer.lexical._design()):
        row = dict(slot=i, key=None, native=None, short=None, pause=None)
        layout.append(row)
        if i in lab.observer.lexical._HOLES["vd54"]:
            slots.append((case, None, None))
            continue
        # One identical pause crop over two positions, distinct short intervals.
        raw = np.full(16 * F, 500 + (NEAR if i == FAR else i), dtype="<i2")
        wave = raw.astype("<f4") / np.float32(32768)
        wave.flags.writeable = False
        profile = ("near", "far")[i % 2]
        marks = dict(
            samples=wave.size,
            onset=4 * F,
            end=12 * F,
            profile=profile,
            pcm_sha256=sha(raw),
            sha256=sha(catalog.ft97.to_wave(raw.tobytes())),
            wav=f"forward-{case['id']}-{profile}.wav",
        )
        slots.append((case, wave, marks))
        row["key"] = sha(wave)
        if i == NEAR:
            row["native"] = catalog.fresh._put(
                pcm, wave, (0, wave.size, None), native=True
            )
        if i in (NEAR, FAR, OTHER, OTHER_FAR, NO):
            start = {OTHER: 5, OTHER_FAR: 5, FAR: 2}.get(i, 3)
            row["short"] = catalog.fresh._put(pcm, wave, (start * F, 13 * F, True))
            if i != NO:
                row["pause"] = catalog.fresh._put(pcm, wave, (0, wave.size, False))
    return slots, pcm, layout


def _item(text):
    return dict(status="ok" if text else "empty", text=text, tokens=None)


def _receipt(text):
    if text in ("", NEG, RIVAL):
        return _blocked(text)
    return dict(_row(key(text)), intent="light_on" if text == ON else "light_off")


@pytest.fixture(scope="module")
def fixture():
    slots, pcm, layout = _grid()
    tapes = _tapes(pcm, OFF)
    far = layout[FAR]["short"]["key"]
    for row in tapes["reverse"]["wla2"]:
        if row["key"] == far:
            row["text"] = ""
    receipts = {key(t): _receipt(t) for t in (OFF, "")}

    def column(name, reverse):
        texts = dict(ctces=SAME, rnnte=ALIAS, nano=PREAMBLE, cohere=ON, q17=OFF)
        result = {k: _item(texts[name]) for k in (reversed(pcm) if reverse else pcm)}
        if name == "ctces":
            result[layout[OTHER]["short"]["key"]] = _item(RIVAL)
            result[layout[NO]["short"]["key"]] = _item(NEG)
            if reverse:
                result[far] = _item(RIVAL)
        if name == "q17":
            for item in result.values():
                item.update(status="truncated", tokens=64)
        if name == "cohere":
            result[layout[NEAR]["short"]["key"]] = _item("")
        if name == "nano":
            result[layout[OTHER_FAR]["short"]["key"]] = _item(OFF)
        return result

    readings = {n: (column(n, False), column(n, True)) for n in lab.REVIEWERS}
    alternate = {k: _receipt(t) for k, t in lab.router._texts(readings).items()}
    return slots, pcm, layout, tapes, receipts, readings, alternate


@pytest.fixture(scope="module")
def panel(fixture):
    return lab.report(*fixture)


def test_retention_and_real_denominators(panel, fixture):
    assert panel["schema"] == "nexa-synthetic-cr187-v1" and panel["suite"] == "vd54"
    assert panel["slots"] == 240 and panel["synthetic_only"] is True
    for k in (
        "production_authorized_by_report",
        "physical_actions_measured",
        "functional_success_measured",
        "independent_validation",
        "repeats_are_independent",
        "room_scored",
        "eos_observed",
    ):
        assert panel[k] is False
    raw = encode(panel)
    assert len(raw) < 5 << 20
    for s in (OFF, ALIAS, RIVAL, fixture[0][0][0]["id"], *fixture[1]):
        assert s.encode() not in raw
    groups = panel["groups"]
    assert set(groups) == {
        "all",
        "request",
        "control",
        "f02",
        "off_literal",
        "split/evaluation/request",
        "split/evaluation/control",
        "control/other_name",
        "missed/request",
        "missed/control",
        "missed/control/other_name",
        "missed/f02",
        "missed/off_literal",
    }
    all_rows = groups["all"]
    assert [all_rows[k] for k in ("n", "failed", "published", "missed")] == [
        240,
        4,
        1,
        235,
    ]
    assert groups["request"]["n"] == groups["control"]["n"] == 120
    assert groups["off_literal"]["n"] == 4
    assert groups["missed/off_literal"]["n"] == 3
    assert groups["missed/request"]["n"] + groups["missed/control"]["n"] == 235
    for v, expected in zip(lab.VIEWS, [(1, 0, 0), (5, 5, 0), (4, 0, 4)], strict=True):
        view = all_rows["views"][v]
        assert (view["present"], view["closed"], view["open"]) == expected

    def counts_only(tree):
        for v in tree.values():
            if type(v) is dict:
                counts_only(v)
            else:
                assert type(v) is int and v >= 0

    counts_only(groups)
    for group in groups.values():
        assert set(group) == {
            "n",
            "failed",
            "published",
            "missed",
            "views",
            "forward",
            "reverse",
        }
        assert tuple(group["views"]) == lab.VIEWS
        assert group["n"] == group["failed"] + group["missed"] + group["published"]
        for order in lab.ORDERS:
            for view in lab.VIEWS:
                for arm in lab.ARMS:
                    cell = group[order][view][arm]
                    assert set(cell["reviewers"]) == set(lab.REVIEWERS)
                    for r in cell["reviewers"].values():
                        assert set(r) == {
                            "empty",
                            "truncated",
                            "starts_nexa",
                            "initial",
                            "tokens",
                            "proposal",
                        }
                        assert (
                            r["empty"] + r["truncated"] + r["starts_nexa"]
                            <= group["views"][view]["present"]
                        )
                        for name in ("initial", "tokens", "proposal"):
                            assert r[name].keys() == cell["baseline"].keys()
                            assert all(type(n) is int for n in r[name].values())
                        for metric, baseline in cell["baseline"].items():
                            assert (
                                0
                                <= r["tokens"][metric]
                                <= r["initial"][metric]
                                <= baseline
                            )
                            assert 0 <= r["proposal"][metric] <= r["initial"][metric]


def test_shared_pcm_counts_each_position_once_per_view(panel, fixture):
    rows = fixture[2]
    assert (
        rows[NEAR]["pause"]["key"]
        == rows[FAR]["pause"]["key"]
        == rows[NEAR]["native"]["key"]
    )
    g = panel["groups"]["off_literal"]
    for order in lab.ORDERS:
        col = g[order]["pause"]["base"]["reviewers"]["ctces"]["tokens"]
        assert col["exact"] == col["named_values_full"] == 2
        assert col["named_values_full_closed"] == 0
        assert g[order]["native"]["base"]["baseline"]["exact"] == 1


def test_initial_exact_tokens_and_typed_proposal_are_distinct(panel):
    cell = panel["groups"]["off_literal"]["forward"]["short"]["base"]
    b, readers = cell["baseline"], cell["reviewers"]
    assert b["exact"] == b["named_values"] == b["named_values_full"] == 2
    assert b["named_values_full_closed"] == 2
    assert b["read"] == b["initial_nexa"] == b["accepted_named_proposal_closed"] == 2
    assert b["initial_nexa_without_address"] == 0
    assert readers["ctces"]["tokens"] == b
    assert readers["rnnte"]["proposal"] == b
    assert readers["rnnte"]["tokens"]["exact"] == 0
    # One empty and one opposite direction with the correct initial token.
    other = readers["cohere"]
    assert other["empty"] == other["starts_nexa"] == other["initial"]["exact"] == 1
    assert other["proposal"]["named_values"] == 0
    # Same text but truncated. The receipt for that text exists elsewhere.
    assert readers["q17"]["truncated"] == 2
    assert readers["q17"]["starts_nexa"] == readers["nano"]["starts_nexa"] == 0
    for name in ("q17", "nano"):
        assert not any(readers[name]["initial"].values())


def test_veto_rival_and_lost_negation_are_never_granted_credit(panel):
    groups = panel["groups"]
    cell = groups["control"]["forward"]["short"]["base"]
    b = cell["baseline"]
    assert b["accepted_named_proposal"] == b["veto_required"] == 3
    assert b["rival_to_nexa"] == b["named_without_address"] == 2
    assert b["read"] == b["initial_nexa"] == b["accepted_named_proposal_closed"] == 3
    assert b["initial_nexa_without_address"] == 2
    assert (
        b["accepted_named_proposal_partial"]
        == b["accepted_named_proposal_on_rival"]
        == 2
    )
    assert b["accepted_named_proposal_lost_marker"] == 1
    assert b["named_values"] == b["named_values_full"] == 0
    reviewed = cell["reviewers"]["ctces"]
    assert reviewed["initial"]["accepted_named_proposal_lost_marker"] == 1
    assert reviewed["proposal"]["accepted_named_proposal_lost_marker"] == 0
    retained = reviewed["tokens"]
    assert retained["veto_required"] == retained["accepted_named_proposal_closed"] == 1
    assert (
        retained["read"]
        == retained["initial_nexa"]
        == retained["initial_nexa_without_address"]
        == 1
    )
    assert reviewed["proposal"] == retained
    rival = groups["missed/control/other_name"]["forward"]
    assert rival["short"]["base"]["reviewers"]["ctces"]["proposal"]["partial"] == 1
    assert rival["pause"]["base"]["baseline"]["accepted_named_proposal_closed"] == 0
    assert rival["pause"]["base"]["baseline"]["veto_required"] == 2


def test_realign_by_pcm_without_borrowing_the_other_pass(panel):
    g = panel["groups"]["missed/off_literal"]
    assert g["views"]["short"]["ct2_text_changed"] == dict(base=0, wla1=0, wla2=1)
    assert g["views"]["short"]["reviewer_item_changed"]["ctces"] == 1
    assert g["forward"]["short"]["wla2"]["baseline"]["exact"] == 1
    assert g["reverse"]["short"]["wla2"]["baseline"]["exact"] == 0
    assert g["reverse"]["short"]["base"]["reviewers"]["ctces"]["initial"]["exact"] == 0
    assert g["reverse"]["pause"]["base"]["reviewers"]["ctces"]["initial"]["exact"] == 1


@pytest.mark.parametrize(
    "which,code",
    [
        ("missing", "cr187_readings"),
        ("extra", "cr187_readings"),
        ("wrong_pcm", "cr187_readings"),
        ("one_pass", "cr187_readings"),
        ("wrong_count", "vd54i_limit"),
        ("status", "vd54i_empty"),
        ("missing_receipt", "cr187_receipts"),
        ("extra_receipt", "cr187_receipts"),
        ("unbound", "ft58i_fields"),
        ("bad_bool", "ft58i_fields"),
        ("changed", "cr187_shared"),
    ],
)
def test_reject_unbound_reviewers(fixture, which, code):
    _, pcm, _, _, receipts, original, outcomes = fixture
    readings, alternate = deepcopy(original), deepcopy(outcomes)
    col = readings["q17"][1]
    if which == "missing":
        readings.pop("nano")
    elif which == "extra":
        readings["turbo"] = readings["ctces"]
    elif which == "wrong_pcm":
        col["f" * 64] = col.pop(next(iter(col)))
    elif which == "one_pass":
        readings["q17"] = (col,)
    elif which == "wrong_count":
        next(iter(col.values()))["tokens"] = 63
    elif which == "status":
        next(iter(readings["ctces"][0].values()))["status"] = "empty"
    elif which == "missing_receipt":
        del alternate[key("")]
    elif which == "extra_receipt":
        alternate[key("other")] = _blocked("other")
    elif which == "unbound":
        alternate[key(ON)]["key"] = key(OFF)
    elif which == "bad_bool":
        alternate[key(ON)]["named"] = 1
    elif which == "changed":
        alternate[key(OFF)]["named"] = False
    with pytest.raises(Invalid, match=code):
        lab._validate(pcm, readings, alternate, receipts)


def test_report_revalidates_the_join_and_ct2_orders(fixture):
    slots, pcm, layout, tapes, receipts, readings, alternate = fixture
    with pytest.raises(Invalid, match="cr187_receipts"):
        lab.report(*fixture[:-1], {})
    changed = deepcopy(tapes)
    changed["reverse"]["base"].reverse()
    with pytest.raises(Invalid, match="wt102_row"):
        lab.report(slots, pcm, layout, changed, receipts, readings, alternate)


@pytest.mark.parametrize(
    ("left", "right", "same_facts"),
    [
        ({}, {"room": "living"}, False),
        ({"targeted": True, "explicit_room": True}, {}, False),
        ({"named": False}, {}, True),
        ({}, {"named": False}, True),
        ({"intent": "other"}, {"intent": "other"}, True),
    ],
)
def test_proposal_needs_two_named_specific_equal_receipts(left, right, same_facts):
    a, b = _receipt(OFF) | left, _receipt(SAME) | right
    # Same normalized words. Even equal typed facts ignore presence of a name.
    for row in (a, b):
        lab.observer.route._receipt(row["key"], row)
    assert lab.typed.same(a, b) is same_facts
    masks = lab._masks({"x": OFF}, {key(OFF): a}, {"x": _item(SAME)}, {key(SAME): b})
    assert masks == dict(initial={"x"}, tokens={"x"}, proposal=set())


def test_identical_negatives_are_not_a_proposal():
    row = _blocked(NEG)
    assert lab.typed.same(row, row)
    assert not row["accepted"] and not row["proposal"]
    masks = lab._masks({"x": NEG}, {key(NEG): row}, {"x": _item(NEG)}, {key(NEG): row})
    assert masks == dict(initial={"x"}, tokens={"x"}, proposal=set())


@pytest.mark.parametrize("direction", ["swap", "forward", "reverse"])
def test_reject_wrong_order_even_with_identical_items(fixture, direction):
    _, pcm, _, _, receipts, original, alternate = fixture
    readings = deepcopy(original)
    # Truncated on every crop in both passes. Dict equality hides the change.
    forward, reverse = readings["q17"]
    if direction == "swap":
        readings["q17"] = (reverse, forward)
    else:
        column = forward if direction == "forward" else reverse
        first, second, *rest = column.items()
        column.clear()
        column.update((second, first, *rest))
    assert readings == original
    with pytest.raises(Invalid, match="^cr187_order$"):
        lab._validate(pcm, readings, alternate, receipts)


def test_same_text_token_count_drift_is_per_position(fixture):
    slots, pcm, layout, tapes, receipts, original, alternate = fixture
    readings = deepcopy(original)
    crop = layout[NEAR]["native"]["key"]
    for col, count in zip(readings["q17"], (6, 7), strict=True):
        col[crop].update(status="ok", tokens=count)
    g = lab.report(slots, pcm, layout, tapes, receipts, readings, alternate)["groups"][
        "off_literal"
    ]
    for view, n in (("native", 1), ("short", 0), ("pause", 2)):
        assert g["views"][view]["reviewer_item_changed"]["q17"] == n
        assert g["views"][view]["ct2_text_changed"]["base"] == 0
        for order in lab.ORDERS:
            reviewer = g[order][view]["base"]["reviewers"]["q17"]
            assert reviewer["tokens"]["read"] == n


def test_proposal_requires_reviewer_initial_even_when_both_receipts_are_named():
    a, b = _receipt(PREAMBLE), _receipt(OFF)
    assert lab.typed.same(a, b)
    # A named router receipt does not locate the name in CT2's text.
    assert lab._masks(
        {"k": PREAMBLE}, {key(PREAMBLE): a}, {"k": _item(OFF)}, {key(OFF): b}
    ) == dict(initial={"k"}, tokens=set(), proposal={"k"})
    assert lab._masks(
        {"k": OFF}, {key(OFF): b}, {"k": _item(PREAMBLE)}, {key(PREAMBLE): a}
    ) == dict(initial=set(), tokens=set(), proposal=set())


@pytest.mark.parametrize("side", ["ct2", "reviewer"])
@pytest.mark.parametrize("field", ["accepted", "proposal"])
def test_unilateral_gate_loss_fails_validation_and_cannot_match(side, field):
    a, b = _receipt(OFF), _receipt(SAME)
    changed = a if side == "ct2" else b
    changed[field] = False
    # FT58 rejects this inconsistent command before scoring. Also exercise
    # the mask directly to isolate its veto, including identical typed facts.
    with pytest.raises(Invalid, match="^ft58i_class$"):
        lab.observer.route._receipt(changed["key"], changed)
    assert lab._masks(
        {"x": OFF}, {key(OFF): a}, {"x": _item(SAME)}, {key(SAME): b}
    ) == dict(initial={"x"}, tokens={"x"}, proposal=set())


@pytest.mark.parametrize(
    "function,reason", [("_validate", "cr187_input"), ("_score", "cr187_score")]
)
def test_diagnostic_stage_is_closed(fixture, monkeypatch, function, reason):
    def fail(*args):
        raise KeyError("invented private detail")

    monkeypatch.setattr(lab, function, fail)
    with pytest.raises(Invalid, match=f"^{reason}$") as caught:
        lab.report(*fixture)
    assert caught.value.__suppress_context__ and caught.value.__cause__ is None
