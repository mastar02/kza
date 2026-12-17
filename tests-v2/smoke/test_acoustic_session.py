"""AC9. Synthetic session boundaries around the two private inventories."""

from copy import deepcopy
from uuid import UUID

import pytest

from test_acoustic_counts import CANARY, Local, ac, row


def refused(lab, *, cause=ac.Changed, **clocks):
    # collect deliberately hides transport failures. Do not allow an assertion
    # from a fake or exhaustion of a test clock to satisfy the negative case.
    with pytest.raises(ac.Changed) as error:
        lab.read(**clocks)
    assert type(error.value.__context__) is cause
    assert not error.value.args and error.value.__suppress_context__


def acks(lab):
    return [msg["receipts"] for msg in lab.ws.sent if msg["type"] == "live_ack"]


def timed(lab, *, wall, elapsed, valid):
    # The last status is read only after every page of both inventories.
    # Integer wall origins keep the one-second drift boundary exact.
    ticks = []

    def monotonic():
        ticks.append(lab.counter)
        return 100 if len(ticks) == 1 else 100 + elapsed

    clocks = dict(
        clock=lambda: 15 if lab.counter < 3 else 15 + wall, monotonic=monotonic
    )
    if valid:
        assert lab.read(**clocks)["living"]["follow_up"]["clips"] == 1
    else:
        refused(lab, **clocks)
    assert lab.counter == 3 and len(acks(lab)) == 2
    return ticks


@pytest.mark.parametrize(
    "wall,elapsed,valid",
    [
        (30, 29.999, True),
        (30, 30, False),  # Clocks agree. Only the monotonic budget expires.
        (0, -0.25, False),
        (-0.25, 0, False),
        (1, 0.001, True),
        (1, 0, False),
        (0, 1, False),
    ],
)
def test_clock_limits_are_independent_at_commit(wall, elapsed, valid):
    assert timed(Local(), wall=wall, elapsed=elapsed, valid=valid) == [0, 3]


@pytest.mark.parametrize("source", ["snapshot", "row"])
@pytest.mark.parametrize("first", [True, False])
def test_earliest_expiry_in_either_pass_survives_until_the_final_clock(source, first):
    def scenario(elapsed, valid):
        lab = Local()

        def expire(reply):
            item = reply["snapshot"]
            if source == "row":
                item = item["rows"][0]
            item["expires_at"] = 20 if (lab.counter == 1) == first else 21

        lab.alter = expire
        return timed(lab, wall=elapsed, elapsed=elapsed, valid=valid)

    # Both pages are independently fresh while scanned. A one-second change
    # in the projected time alone cannot be treated as a different inventory.
    assert scenario(4.999, True) == [0, 3]
    # The second scan enforces its own end before the final comparison.
    assert scenario(5, False) == ([0, 3] if first else [0])


@pytest.mark.parametrize(
    "key,bad",
    [
        ("private_mode", False),
        ("revision", "rotated"),
        ("voice_evaluation_only", True),
        ("saved_segments", 1),
    ],
)
def test_first_post_scan_authorization_is_a_barrier_even_if_restored(key, bad):
    lab = Local()
    original = lab.api
    checked = []

    def transient(query=None, connection=None):
        response = original(query, connection)
        if query is None:
            checked.append(lab.counter)
            if lab.counter == 2:
                response[key] = bad
        return response

    lab.api = transient
    refused(lab)
    assert checked == [1, 2]
    assert lab.requests == [(room, 0) for room in ac.ROOMS]
    assert len(acks(lab)) == 1


@pytest.mark.parametrize("when", ["reset", "ready", "first_check", "second_check"])
def test_closed_connection_discards_everything_at_the_observed_phase(when, capsys):
    lab = Local()
    receive = lab.ws.recv
    phases = []
    cutoff = ("reset", "ready", "first_check", "second_check").index(when) + 1

    def close(timeout):
        phases.append(timeout)
        if len(phases) == cutoff:
            raise ConnectionError(CANARY)
        return receive(timeout)

    lab.ws.recv = close
    refused(lab, cause=ConnectionError)
    scans = {"reset": 0, "ready": 0, "first_check": 1, "second_check": 2}[when]
    assert phases == ([3] if when == "reset" else [3, 3] + [0.01] * scans)
    assert lab.counter == 1 + scans and len(acks(lab)) == scans
    assert lab.requests == [(room, 0) for room in ac.ROOMS] * scans
    assert capsys.readouterr() == ("", "")


@pytest.mark.parametrize(
    "phase", ["reset_nonce", "ready_channel", "channel_type", "connection"]
)
def test_wrong_handshake_never_opens_an_inventory(phase):
    lab = Local()
    reset, ready = lab.ws.inbound
    if phase == "reset_nonce":
        reset["payload"]["nonce"] = str(UUID(int=0))
    elif phase == "ready_channel":
        ready["channels"] = ["voices:review", "voices:profiles"]
    elif phase == "channel_type":
        ready["channels"] = ac.CHANNEL
    else:
        ready["connection_id"] = str(UUID(int=0))
    refused(lab)
    assert not lab.requests and lab.counter == 1
    sent = ["live_hello"]
    if phase != "reset_nonce":
        sent.append("live_reset_ack")
    assert [m["type"] for m in lab.ws.sent] == sent


def fresh_receipt(snapshot, ordinal):
    base = 1_000_000 + 3 * ordinal

    def key(offset):
        return str(UUID(int=base + offset, version=4))

    snapshot["event_id"] = key(0)
    snapshot["receipt"] = dict(ticket=key(1), nonce=key(2))


def test_receipts_belong_to_each_page_even_when_inventory_digests_match():
    lab = Local(*(row() | dict(index=i) for i in range(26, 2, -1)))
    expected = []

    def assign(reply):
        snapshot = reply["snapshot"]
        fresh_receipt(snapshot, len(expected))
        expected.append([deepcopy(snapshot["receipt"])])

    lab.alter = assign
    assert lab.read()["living"]["follow_up"]["clips"] == 25
    assert len(expected) == 4 and acks(lab) == expected


@pytest.mark.parametrize(
    "field", ["event_id", "nonce", "extension", "channel", "cursor"]
)
def test_damaged_acknowledgment_or_scope_never_acknowledges_that_snapshot(field):
    lab = Local()
    injected = []

    def damage(reply):
        if lab.counter == 2:
            injected.append(field)
            snapshot = reply["snapshot"]
            if field == "event_id":
                snapshot["event_id"] = str(UUID(int=0))
            elif field == "nonce":
                snapshot["receipt"]["nonce"] = str(UUID(int=0xAB)).upper()
            elif field == "extension":
                snapshot["receipt"]["extra"] = CANARY
            elif field == "channel":
                snapshot["channel"] = "voices:review"
            else:
                snapshot["next_cursor"] = "unexpected"

    lab.alter = damage
    refused(lab)
    assert injected == [field]
    assert lab.counter == 2 and len(acks(lab)) == 1
    assert lab.requests == [(room, 0) for room in ac.ROOMS + ac.ROOMS[:2]]


def test_two_valid_scans_with_identical_counts_do_not_prove_identical_rows():
    def run(swap_on):
        lab = Local()
        lab.rows[1]["kind"] = lab.rows[0]["kind"]
        swapped = []

        def reorder(reply):
            if lab.counter in swap_on:
                a, b = reply["snapshot"]["rows"]
                assert a["trial_coverage"] != b["trial_coverage"]
                a["trial_coverage"], b["trial_coverage"] = (
                    b["trial_coverage"],
                    a["trial_coverage"],
                )
                swapped.append(lab.counter)

        lab.alter = reorder
        if swap_on == (2,):
            refused(lab)
            assert lab.counter == 3 and len(acks(lab)) == 2
            assert swapped == [2]
            return None
        result = lab.read()
        assert swapped == list(swap_on)
        return result

    # Both assignments alone are valid, with the exact same aggregates.
    assert run(()) == run((1, 2))
    run((2,))


def test_moving_a_page_without_changing_rows_breaks_the_room_binding():
    lab = Local()
    original = lab.api
    moved = []

    def relocate(query=None, connection=None):
        reply = original(query, connection)
        if query and lab.counter == 2:
            if query["room_id"] == "living":
                moved.append(reply["snapshot"])
                reply["snapshot"] = None
            elif query["room_id"] == "cocina":
                reply["snapshot"] = moved[0]
        return reply

    lab.api = relocate
    refused(lab)
    assert len(moved) == 1 and lab.counter == 3 and len(acks(lab)) == 2
    assert lab.requests == [(room, 0) for room in ac.ROOMS] * 2


def test_a_missing_continuation_page_aborts_before_other_rooms():
    lab = Local(*(row() | dict(index=i) for i in range(25, 2, -1)))

    def remove(reply):
        if lab.requests[-1][1]:
            reply["snapshot"] = None

    lab.alter = remove
    refused(lab)
    assert lab.counter == 1 and len(acks(lab)) == 1
    assert lab.requests == [("escritorio", 0), ("living", 0), ("living", 2)]


@pytest.mark.parametrize("excess", [0, 1])
def test_inventory_capacity_is_inclusive_and_stops_before_acknowledging_excess(excess):
    lab = Local()
    template = row()
    lab.status.update(saved_requests=8191, saved_segments=1)
    lab.rows = [template | dict(index=i) for i in range(8192 + excess, 0, -1)]
    lab.rows[0]["kind"] = "conversation"
    if excess:
        refused(lab)
        assert lab.counter == 1 and lab.requests[-1] == ("living", 10)
        assert len(acks(lab)) == 341
    else:
        counts = lab.read()
        assert counts["living"]["follow_up"]["clips"] == 8191
        assert counts["living"]["conversation"]["clips"] == 1
        assert lab.counter == 3 and len(acks(lab)) == 2 * 342


@pytest.mark.parametrize("duplicate", [False, True])
def test_room_change_does_not_reset_the_set_of_observed_indices(duplicate):
    lab = Local()
    original = lab.api

    def split(query=None, connection=None):
        nonlocal pending
        response = original(query, connection)
        if query and query["room_id"] == "living":
            pending = deepcopy(response["snapshot"])
            response["snapshot"]["rows"].pop()
            first = pending["rows"].pop(0)
            if duplicate:
                pending["rows"][0]["index"] = first["index"]
        elif query and query["room_id"] == "cocina":
            fresh_receipt(pending, lab.counter)
            response["snapshot"] = pending
            pending = None
        return response

    pending = None
    lab.api = split
    if duplicate:
        refused(lab)
        assert lab.counter == 1 and len(acks(lab)) == 1
        assert lab.requests == [(room, 0) for room in ac.ROOMS[:3]]
    else:
        counts = lab.read()
        assert counts["living"]["follow_up"]["clips"] == 1
        assert counts["cocina"]["recovered"]["clips"] == 1
        assert len(acks(lab)) == 4
