"""RW160. Only stored result states, under the original acoustic permission."""

import itertools
import json

import pytest

from test_acoustic_counts import CANARY, Local, ac, command, row, view


def trial(
    index,
    second="unavailable",
    third="unavailable",
    *,
    neutral="done",
    peer="done",
    pair=False,
):
    item = command(index, "direct")

    def profile(state):
        return (
            view("none", "unknown", state)
            if state in ("pending", "absent")
            else view("sustained", state=state)
        )

    item["trial_coverage"] = [
        profile(state) for state in (neutral, peer, neutral, neutral)
    ]
    item["pair_available"] = pair
    item["read_coverage"] = dict(second=second, third=third)
    return item


def inventory(*entries):
    local = Local(origins=True)
    local.flags = (*local.flags, "read_coverage")
    local.rows = list(entries)
    local.status["saved_requests"] = len(entries)
    return local


def summary(local):
    return local.read(command_origin=True, read_coverage=True)


def test_two_marginally_identical_banks_can_have_opposite_coverage(capsys):
    def measure(both):
        entries = [
            trial(
                i,
                "unavailable" if i in both else "done",
                neutral="unavailable",
                peer="done" if i > 2 else "unavailable",
                pair=True,
            )
            for i in (4, 3, 2, 1)
        ]
        got = summary(inventory(*entries))
        assert CANARY not in json.dumps(got)
        return got["living"]["command_direct"]

    yes, no = measure([4, 3]), measure([2, 1])
    for k, n in dict(
        clips=4,
        paired=4,
        neutral_state_unavailable=4,
        other_neutral_state_done=2,
        reads_unavailable_unavailable=2,
        reads_done_unavailable=2,
        without_reads=2,
        without_reads_neutral_unavailable=2,
    ).items():
        assert yes[k] == no[k] == n
    assert (
        yes["without_reads_other_neutral_done"]
        == yes["without_reads_only_other_neutral"]
        == 2
    )
    assert (
        no["without_reads_other_neutral_done"]
        == no["without_reads_only_other_neutral"]
        == 0
    )
    assert yes["without_reads_none_done"] == 0 and no["without_reads_none_done"] == 2
    assert capsys.readouterr() == ("", "")


@pytest.mark.parametrize("pair", [False, True])
def test_a_read_does_not_require_comparison_or_voice_and_neither_proves_readability(
    pair,
):
    item = trial(1, neutral="unavailable", pair=pair)
    item["trial_coverage"][1] = view("quiet")
    if not pair:
        item["trial_coverage"][1] = view("none", "unknown")
    c = summary(inventory(item))["living"]["command_direct"]
    assert c["without_reads_other_neutral_done"] == 1
    assert c["without_reads_other_neutral_sustained"] == 0
    assert c["without_reads_paired"] == int(pair)
    assert c["without_reads_only_other_neutral"] == 1


def test_nine_combinations_survive_paging_and_preserve_existing_views():
    pairs = list(itertools.product(("pending", "done", "unavailable"), repeat=2))
    entries = [
        trial(27 - i, *pair, neutral="done", peer="done")
        for i, pair in enumerate(pairs * 3)
    ]
    local = inventory(*entries)
    prior = inventory(
        *[{k: v for k, v in item.items() if k != "read_coverage"} for item in entries]
    )
    prior.flags = prior.flags[:-1]
    old = prior.read(command_origin=True)["living"]["command_direct"]
    c = summary(local)["living"]["command_direct"]
    assert local.requests == prior.requests
    assert [i for room, i in local.requests if room == "living"] == [0, 4] * 2
    assert len(local.ws.sent) == 6
    assert all(c[k] == v for k, v in old.items())
    assert c["clips"] == 27
    assert all(c["reads_" + a + "_" + b] == 3 for a, b in pairs)
    assert c["without_reads"] == 3
    assert c["without_reads_multiple_done"] == 3
    assert c["without_reads_other_neutral_sustained"] == 3
    assert c["without_reads_neutral_done"] == 3
    assert c["without_reads_only_other_neutral"] == 0


def test_pending_or_unobserved_signals_are_never_completed_or_named_as_only_option():
    entries = [
        trial(3, neutral="pending"),
        trial(2, neutral="unavailable", peer="absent"),
        trial(1, neutral="unavailable", peer="pending"),
    ]
    entries[1]["trial_coverage"][2] = view("brief")
    c = summary(inventory(*entries))["living"]["command_direct"]
    assert c["without_reads"] == 3
    assert c["without_reads_only_other_neutral"] == 0
    assert c["without_reads_other_neutral_done"] == 1
    assert c["without_reads_other_neutral_absent"] == 1
    assert c["without_reads_other_neutral_pending"] == 1
    assert c["without_reads_peak_done"] == 1
    assert c["without_reads_peak_sustained"] == 0
    assert c["without_reads_only_peak"] == 0
    assert c["without_reads_absent"] == 1
    assert c["without_reads_pending"] == 2
    assert c["without_reads_none_done"] == 0


def test_unobserved_trials_do_not_compete_even_when_another_result_exists():
    rows = [
        trial(3, neutral="absent", peer="absent"),
        trial(2, neutral="done", peer="absent"),
        trial(1, neutral="pending", peer="absent"),
    ]
    rows[0].update(channel_contrast="missing", rounding_contrast="missing")
    for r in rows[1:]:
        r.update(channel_contrast="zero", rounding_contrast="zero")
    c = summary(inventory(*rows))["living"]["command_direct"]
    assert c["without_reads"] == 3
    assert c["without_reads_neutral_done"] == 1
    assert c["without_reads_other_neutral_absent"] == 3
    assert c["without_reads_absent"] == 2
    assert c["without_reads_pending"] == 1
    assert c["without_reads_multiple_done"] == c["without_reads_none_done"] == 0
    assert all(c[f"without_reads_only_{p}"] == 0 for p in ac.PROFILES)


@pytest.mark.parametrize("state", ["done", "unavailable"])
def test_room_origin_and_noncommands_never_mix(state):
    direct = trial(5)
    ambiguous = trial(4) | dict(command_origin="ambiguous")
    cut = trial(3, peer="absent") | dict(command_origin="cut")
    other = row() | dict(
        index=2,
        command_origin="not_command",
        read_coverage=dict(second=state, third=state),
    )
    local = inventory(direct, ambiguous, cut, other)
    local.by_room = {"living": [direct, cut, other], "hall": [ambiguous]}
    got = summary(local)
    assert got["living"]["command_direct"]["without_reads_other_neutral_done"] == 1
    assert got["living"]["command_cut"]["without_reads_other_neutral_absent"] == 1
    assert got["living"]["command_direct"]["without_reads"] == 1
    assert got["living"][other["kind"]]["without_reads"] == int(state == "unavailable")
    assert got["living"][other["kind"]][f"reads_{state}_{state}"] == 1
    assert got["hall"]["command_ambiguous"]["without_reads"] == 1
    assert not got["escritorio"] and not got["cocina"]


@pytest.mark.parametrize(
    "origin,flag",
    [(False, True), (1, True), (True, 1), (True, 0), (True, None), (True, "true")],
)
def test_require_explicit_capabilities_before_any_io(origin, flag):
    local = inventory(trial(1))
    with pytest.raises(ac.Changed):
        local.read(command_origin=origin, read_coverage=flag)
    assert not local.requests and not local.ws.sent and local.counter == 0


@pytest.mark.parametrize(
    "fault",
    [
        "missing",
        "null",
        "extra",
        "positional",
        "short",
        "absent",
        "bool",
        "unknown",
        "text",
        "nested",
    ],
)
@pytest.mark.parametrize("when", [1, 2])
def test_missing_changed_or_unexpected_field_never_falls_back(fault, when, capsys):
    local = inventory(trial(1))

    def alter(reply):
        if local.counter != when:
            return
        item = reply["snapshot"]["rows"][0]
        cover = item["read_coverage"]
        if fault == "missing":
            del item["read_coverage"]
        if fault == "null":
            item["read_coverage"] = None
        if fault == "extra":
            cover["text"] = CANARY
        if fault == "positional":
            item["read_coverage"] = ["done", "done"]
        if fault == "short":
            del cover["third"]
        if fault == "absent":
            cover["second"] = "absent"
        if fault == "bool":
            cover["third"] = True
        if fault == "unknown":
            cover["third"] = "ready"
        if fault == "text":
            cover["second"] = CANARY
        if fault == "nested":
            cover["second"] = {"data": CANARY}

    local.alter = alter
    with pytest.raises(ac.Changed) as refusal:
        summary(local)
    assert not str(refusal.value)
    assert local.requests == [(r, 0) for r in ac.ROOMS] * (when - 1) + [
        ("escritorio", 0),
        ("living", 0),
    ]
    assert [v["type"] for v in local.ws.sent] == ["live_hello", "live_reset_ack"] + [
        "live_ack"
    ] * (when - 1)
    assert capsys.readouterr() == ("", "")


@pytest.mark.parametrize(
    "origin,extra",
    [(False, "command_origin"), (False, "read_coverage"), (True, "read_coverage")],
)
def test_old_request_never_accepts_new_fields(origin, extra, capsys):
    item = trial(1)
    if not origin:
        del item["command_origin" if extra == "read_coverage" else "read_coverage"]
    local = inventory(item)
    local.flags = (*ac.FLAGS, "command_origin") if origin else ac.FLAGS
    with pytest.raises(ac.Changed) as refusal:
        local.read(command_origin=origin)
    assert len(local.requests) == len(local.ws.sent) == 2
    assert not str(refusal.value)
    assert capsys.readouterr() == ("", "")


def test_server_without_projection_is_never_retried_with_weaker_options(capsys):
    local = inventory(trial(1))
    expected = (*ac.FLAGS, "command_origin", "read_coverage")
    local.flags = expected[:-1]
    asks = []
    base = local.api

    def old_api(query=None, connection=None):
        if query is not None:
            asks.append(tuple(k for k, v in query.items() if v is True))
            if "read_coverage" in query:
                raise ValueError(CANARY)
        return base(query, connection)

    local.api = old_api
    with pytest.raises(ac.Changed) as refusal:
        summary(local)
    assert not str(refusal.value)
    assert asks == [expected] and not local.requests and local.counter == 1
    assert refusal.value.__cause__ is None and refusal.value.__suppress_context__
    assert capsys.readouterr() == ("", "")
    assert [v["type"] for v in local.ws.sent] == ["live_hello", "live_reset_ack"]


def test_cross_row_reassignment_with_equal_counts_discards_both_passes():
    local = inventory(trial(2, "done"), trial(1))

    def alter(reply):
        if local.counter == 2:
            a, b = reply["snapshot"]["rows"]
            a["read_coverage"], b["read_coverage"] = (
                b["read_coverage"],
                a["read_coverage"],
            )

    local.alter = alter
    with pytest.raises(ac.Changed):
        summary(local)
    assert local.counter == 3
