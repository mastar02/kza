"""AC9. Entirely fake in-memory transport and synthetic acoustic rows."""

from copy import deepcopy
from importlib.util import spec_from_file_location, module_from_spec
import json
from pathlib import Path
from types import SimpleNamespace
from uuid import UUID

import pytest

ROOT = Path(__file__).resolve().parents[2]
SPEC = spec_from_file_location(
    "acoustic_counts", ROOT / "deploy/nexa/acoustic_counts.py"
)
ac = module_from_spec(SPEC)
SPEC.loader.exec_module(ac)

NOW = 14.1
ID, NONCE, LIVE = (str(UUID(int=k)) for k in (1, 2, 3))
CANARY = "synthetic-marker-never-return"
WIRE = json.loads((ROOT / "tests-v2/voice_lab/acoustic_only_wire.json").read_bytes())


def row(k=1):
    return {
        a: b
        for a, b in deepcopy(WIRE["response"]["rows"][k - 1]).items()
        if a not in ("room_id", "at_ms")
    }


def view(signal, margin="four", state="done"):
    return dict(trial_state=state, trial_signal=signal, trial_margin=margin)


class Socket:
    def __init__(self):
        self.sent = []
        self.inbound = [
            dict(type="live_reset", payload=dict(id=ID, nonce=NONCE)),
            dict(type="rest_ready", connection_id=LIVE, channels=[ac.CHANNEL]),
        ]
        self.pong = True

    def recv(self, timeout):
        if not self.inbound:
            raise TimeoutError()
        return json.dumps(self.inbound.pop(0))

    def send(self, msg):
        self.sent.append(json.loads(msg))

    def ping(self):
        return SimpleNamespace(wait=lambda timeout: self.pong)


def envelope(request):
    event, ticket, nonce = (str(UUID(int=10 * request + i)) for i in range(3))
    return dict(event_id=event, receipt=dict(ticket=ticket, nonce=nonce))


class Local:
    def __init__(self, *extra):
        self.status = dict(
            revision=CANARY,
            enabled=True,
            private_mode=True,
            persistence_failed=False,
            voice_evaluation_only=False,
            max_hours=24,
            saved_requests=2 + len(extra),
            saved_segments=0,
        )
        self.ws = Socket()
        self.rows = [*extra, row(), row(2)]
        self.counter = 0
        self.requests = []
        self.alter = lambda x: None

    def api(self, query=None, connection=None):
        if query is None:
            self.counter += 1
            return dict(self.status)
        assert connection == LIVE
        assert query.keys() == {"room_id", "revision", "before", "view", *ac.FLAGS}
        assert query["view"] == "private_review" and query["revision"] == CANARY
        assert all(query[k] is True for k in ac.FLAGS)
        room = query["room_id"]
        assert room in ac.ROOMS
        self.requests.append((room, query["before"]))
        rows = (
            [r for r in self.rows if r["index"] < (query["before"] or ac.UPPER)]
            if room == "living"
            else []
        )
        snap = None
        if rows:
            batch = deepcopy(rows[:24])
            batch[-1]["older"] = len(rows) > 24
            snap = dict(
                channel=ac.CHANNEL,
                rows=batch,
                next_cursor=None,
                observed_at=NOW,
                expires_at=NOW + 90,
                **envelope(len(self.requests)),
            )
        reply = dict(
            connection_id=LIVE, channel=ac.CHANNEL, snapshot=snap, next_cursor=None
        )
        if snap:
            self.alter(reply)
        return reply

    def read(self, **params):
        opts = dict(clock=lambda: NOW, monotonic=lambda: 20.0)
        return ac.collect(self.api, self.ws, **(opts | params))


def test_scans_two_identical_inventories_and_emits_only_summary():
    lab = Local()
    counts = lab.read()
    assert len(lab.requests) == 8 and len(lab.ws.sent) == 4 and lab.counter == 3
    assert all(
        set(v) == {"follow_up", "recovered"} if k == "living" else not v
        for k, v in counts.items()
    )
    a, b = (counts["living"][k] for k in ("follow_up", "recovered"))
    assert a["clips"] == a["contrast_unclassified"] == b["clips"] == 1
    assert a["rounding_unclassified"] == b["rounding_unclassified"] == 1
    assert a["peak_margin_four"] == b["peak_margin_below_four"] == 1
    assert (
        b["neutral_signal_brief"]
        == a["peak_state_unavailable"]
        == a["hp100_signal_none"]
        == 1
    )
    assert b["other_neutral_compared"] == a["hp100_compared"] == 0
    assert a["peak_compared"] == 1 and not a["peak_gain_sustained"]
    assert lab.ws.sent[2:] == [
        dict(type="live_ack", receipts=[envelope(n)["receipt"]]) for n in (2, 6)
    ]
    assert all(
        type(n) is int
        for room in counts.values()
        for group in room.values()
        for n in group.values()
    )
    output = json.dumps(counts)
    for value in [
        CANARY,
        envelope(2)["event_id"],
        *envelope(6)["receipt"].values(),
        ID,
        LIVE,
        NONCE,
        "at_ms",
        "expires_at",
        "index",
        "older",
        "86400",
    ]:
        assert value not in output


@pytest.mark.parametrize(
    "contrast,valid",
    [
        ("missing", {"missing"}),
        ("unclassified", {"unclassified"}),
        ("zero", {"zero"}),
        ("equal", {"indeterminate", "clipped"}),
        ("live", {"live", "indeterminate", "clipped"}),
        ("other", {"other", "indeterminate", "clipped"}),
    ],
)
def test_rounding_cannot_reverse_the_contrast_or_fill_in_missing_observations(
    contrast, valid
):
    for bound in (*ac.CONTRAST, "indeterminate", "clipped", True, None, {}, CANARY):
        first = row() | dict(channel_contrast=contrast, rounding_contrast=bound)
        if contrast == "missing":
            first["trial_coverage"] = [view("none", "unknown", "absent")] * 4
        lab = Local()
        lab.rows[0] = first
        if type(bound) is str and bound in valid:
            result = lab.read()["living"][first["kind"]]
            assert result["rounding_" + bound] == 1
        else:
            with pytest.raises(ac.Changed):
                lab.read()


def test_a_different_but_valid_bound_on_the_same_crop_invalidates_counts():
    lab = Local()
    lab.rows[0].update(channel_contrast="other", rounding_contrast="other")

    def revise(reply):
        if len(lab.requests) > 4 and reply["snapshot"] is not None:
            reply["snapshot"]["rows"][0]["rounding_contrast"] = "indeterminate"

    lab.alter = revise
    with pytest.raises(ac.Changed):
        lab.read()


def test_multiple_pages_preserve_all_crops_without_treating_a_gap_as_silence():
    extra = [
        row()
        | dict(
            index=i,
            kind="command",
            channel_contrast="other",
            rounding_contrast="other" if i % 2 else "indeterminate",
        )
        for i in range(51, 2, -1)
    ]
    for i, x in enumerate(extra):
        x["trial_coverage"][1] = view("sustained", "rail")
        x["pair_available"] = i % 2 == 0
    last = extra[-1]
    last["trial_coverage"][1] = view("none", "unknown")
    last["pair_available"] = False
    lab = Local(*extra)
    group = lab.read()["living"]["command"]
    assert group["clips"] == 49 and group["other_neutral_compared"] == 48
    assert group["rounding_other"] == 25 and group["rounding_indeterminate"] == 24
    assert (
        group["other_neutral_gain_sustained"]
        == group["other_neutral_margin_rail"]
        == 48
    )
    assert group["both_levels_without_pair"] == group["paired"] == 24
    assert group["other_neutral_done_without_replay"] == 1
    assert [i for room, i in lab.requests if room == "living"] == [0, 28, 4] * 2
    assert len(lab.ws.sent) == 8


@pytest.mark.parametrize("field", ["event_id", "ticket", "nonce", "snapshot"])
@pytest.mark.parametrize("same_pass", [False, True])
def test_repeated_delivery_is_not_independent_confirmation(field, same_pass, capsys):
    lab = Local(*(row() | dict(index=i) for i in range(25 if same_pass else 2, 2, -1)))
    first = None

    def repeat(reply):
        nonlocal first
        page = reply["snapshot"]
        if first is None:
            first = deepcopy(page)
            return
        if field == "snapshot":
            reply["snapshot"] = first
        elif field == "event_id":
            page[field] = first[field]
        else:
            page["receipt"][field] = first["receipt"][field]

    lab.alter = repeat
    with pytest.raises(ac.Changed) as error:
        lab.read()
    assert not error.value.args and capsys.readouterr() == ("", "")
    assert lab.counter == (1 if same_pass else 2)
    assert len(lab.ws.sent) == 3


def test_two_empty_snapshots_and_a_single_unclassified_ambient_clip():
    lab = Local()
    lab.status.update(saved_requests=0)
    lab.rows.clear()
    assert lab.read() == dict.fromkeys(ac.ROOMS, {})
    lab = Local()
    lab.status.update(saved_requests=1, saved_segments=1)
    lab.rows[0]["kind"] = "conversation"
    assert lab.read()["living"]["conversation"]["clips"] == 1


@pytest.mark.parametrize(
    "key,bad",
    [
        ("revision", ""),
        ("private_mode", False),
        ("max_hours", 24.0),
        ("max_hours", 25),
        ("enabled", 1),
        ("enabled", False),
        ("persistence_failed", True),
        ("voice_evaluation_only", True),
        ("saved_requests", True),
        ("saved_requests", 8193),
        ("saved_requests", 3),
        ("saved_segments", 1),
    ],
)
def test_missing_grant_or_unaccounted_for_entries(key, bad):
    lab = Local()
    lab.status[key] = bad
    with pytest.raises(ac.Changed):
        lab.read()


@pytest.mark.parametrize(
    "issue",
    [
        "text",
        "extra",
        "state",
        "level",
        "rail",
        "pending",
        "wrong_kind",
        "unknown_channel",
        "sparse",
        "pair",
        "equal",
        "order",
        "too_old",
        "future",
        "page",
        "cursor",
        "wrong_revision",
        "wrong_id",
        "replacement",
        "different",
        "removed",
        "receipt",
        "wrong_lease",
        "expired",
        "newer",
        "hold",
        "altered_pair",
        "misplaced",
        "kind",
        "session",
        "active_missing",
        "missing_card",
        "time",
    ],
)
def test_damaged_or_changed_second_page_never_returns_partial_counts(issue, capsys):
    lab = Local()

    def damage(reply):
        if lab.counter < 2:
            return
        page = reply["snapshot"]
        r = page["rows"][-1]
        t = r["trial_coverage"]
        if issue == "text":
            r["text"] = CANARY
        if issue == "extra":
            t[-1][CANARY] = True
        if issue == "state":
            t[-1]["trial_state"] = CANARY
        if issue == "level":
            t[-1]["trial_margin"] = "four"
        if issue == "rail":
            t[0]["trial_margin"] = "unknown"
        if issue == "pending":
            t[0]["trial_state"] = "pending"
        if issue == "wrong_kind":
            t[1] = view("quiet")
        if issue == "unknown_channel":
            r["channel_contrast"] = "unknown"
        if issue == "sparse":
            t.pop()
        if issue == "pair":
            r["pair_available"] = True
        if issue == "equal":
            r["index"] = 2
        if issue == "order":
            r["index"] = 3
        if issue == "too_old":
            r["expires_at"] = 14
        if issue == "future":
            r["expires_at"] = 86415
        if issue == "page":
            page["rows"] *= 13
        if issue == "cursor":
            r["older"] = True
        if issue == "wrong_revision":
            lab.status["revision"] = "rotated"
        if issue == "wrong_id":
            r["index"] = True
        if issue == "replacement":
            page["rows"][0]["index"] = 25
        if issue == "different":
            r["channel_contrast"] = "live"
            r["rounding_contrast"] = "live"
        if issue == "removed":
            lab.status["enabled"] = False
        if issue == "receipt":
            page["receipt"]["ticket"] = CANARY
        if issue == "wrong_lease":
            reply["connection_id"] = ID
        if issue == "expired":
            page["expires_at"] = NOW
        if issue == "newer":
            page["observed_at"] = NOW + 1
        if issue == "hold":
            page["expires_at"] = NOW + 301
        if issue == "altered_pair":
            r["pair_available"] = 1
        if issue == "misplaced":
            page["extra"] = CANARY
        if issue == "kind":
            r["kind"] = CANARY
        if issue == "session":
            r["kind"] = "conversation"
        if issue == "active_missing":
            t[0] = view("none", "unknown", "absent")
        if issue == "missing_card":
            r["channel_contrast"] = "missing"
            r["rounding_contrast"] = "missing"
        if issue == "time":
            page["expires_at"] = True

    lab.alter = damage
    with pytest.raises(ac.Changed) as failure:
        lab.read()
    assert not failure.value.args and capsys.readouterr() == ("", "")


def test_reset_lost_pong_and_clock_drift_cancel_even_after_receipts():
    lab = Local()
    lab.ws.inbound.append(dict(type="live_reset"))
    with pytest.raises(ac.Changed):
        lab.read()
    assert lab.ws.sent[-1]["type"] == "live_ack"
    lab = Local()
    lab.ws.pong = False
    with pytest.raises(ac.Changed):
        lab.read()
    for elapsed in (30, 1.01, -1):
        iterator = iter((0, elapsed))
        with pytest.raises(ac.Changed):
            Local().read(monotonic=iterator.__next__)
