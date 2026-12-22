"""AC9, PX3 and AC305. Entirely fake in-memory transport and synthetic acoustic rows."""

from collections import Counter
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
    def __init__(self, *extra, origins=False):
        self.flags = (*ac.FLAGS, "command_origin") if origins else ac.FLAGS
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
        if origins:
            for r in self.rows:
                r.setdefault("command_origin", "not_command")
        self.by_room = None
        self.counter = 0
        self.requests = []
        self.alter = lambda x: None

    def api(self, query=None, connection=None):
        if query is None:
            self.counter += 1
            return dict(self.status)
        assert connection == LIVE
        assert tuple(query) == ("view", "room_id", "before", "revision", *self.flags)
        assert query["view"] == "private_review" and query["revision"] == CANARY
        assert all(query[k] is True for k in self.flags)
        room = query["room_id"]
        assert room in ac.ROOMS
        self.requests.append((room, query["before"]))
        # A single-room test can replace the whole list before scanning.
        inventory = self.by_room if self.by_room is not None else {"living": self.rows}
        rows = [
            r
            for r in inventory.get(room, ())
            if r["index"] < (query["before"] or ac.UPPER)
        ]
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


def command(index, origin):
    return row() | dict(index=index, kind="command", command_origin=origin)


def test_px3_projects_each_command_once_and_preserves_all_ac9_denominators():
    assert ac.FLAGS == (
        "ambient_signals",
        "signal_windows",
        "paired_windows",
        "rate_replay",
        "quality_reasons",
        "channel_timing",
        "trial_voice",
        "turn_signals",
        "voice_bounds",
        "signal_bands",
        "acoustic_only",
    )
    origins = ("direct", "ambiguous", "cut", "secondary")
    entries = [command(k, origins[k % 4]) for k in range(28, 4, -1)]
    for r in entries:
        if r["command_origin"] in ("direct", "ambiguous"):
            r["trial_coverage"][1] = view("sustained", "rail")
            r["pair_available"] = r["index"] % 8 < 4
    entries += [
        row() | dict(index=4, kind="conversation"),
        row()
        | dict(
            index=3,
            kind="incomplete",
            channel_contrast="missing",
            rounding_contrast="missing",
        ),
    ]
    legacy = Local(
        *[{k: v for k, v in r.items() if k != "command_origin"} for r in entries]
    )
    lab = Local(*entries, origins=True)
    for source in (legacy, lab):
        source.status.update(saved_requests=27, saved_segments=1)
    old = legacy.read()
    new = lab.read(command_origin=True)
    assert lab.requests == legacy.requests
    assert [i for room, i in lab.requests if room == "living"] == [0, 5] * 2
    assert len(lab.ws.sent) == 6 and lab.counter == 3
    assert all(not new[room] for room in ac.ROOMS if room != "living")
    groups = new["living"]
    merged = Counter()
    for origin in origins:
        group = groups["command_" + origin]
        assert group["clips"] == 6
        if origin in ("direct", "ambiguous"):
            assert group["other_neutral_compared"] == 6
            assert group["paired"] == group["both_levels_without_pair"] == 3
        else:
            assert group["other_neutral_state_absent"] == 6
        merged.update(group)
    assert dict(merged) == dict(old["living"]["command"])
    rest = {"follow_up", "recovered", "conversation", "incomplete"}
    assert set(groups) == rest | {"command_" + name for name in origins}
    for name in rest:
        assert groups[name] == old["living"][name]
    assert CANARY not in json.dumps(new)


def test_px3_is_opt_in_and_only_returns_origins_seen_in_the_room():
    legacy = row() | dict(index=3, kind="command")
    assert Local(legacy).read() == Local(legacy).read(command_origin=False)
    origins = {
        "escritorio": "cut",
        "living": "secondary",
        "cocina": "ambiguous",
        "hall": "direct",
    }
    lab = Local(
        *(command(k, tag) for k, tag in enumerate(origins.values(), 3)), origins=True
    )
    lab.by_room = {room: [lab.rows[i]] for i, room in enumerate(origins)}
    lab.by_room["living"].extend(lab.rows[-2:])
    counts = lab.read(command_origin=True)
    for room, tag in origins.items():
        expected = {"command_" + tag}
        if room == "living":
            expected.update(("recovered", "follow_up"))
        assert set(counts[room]) == expected


@pytest.mark.parametrize("option", [0, 1, None, "true", [], {}])
def test_px3_non_boolean_option_never_opens_a_scan(option):
    lab = Local()
    with pytest.raises(ac.Changed):
        lab.read(command_origin=option)
    assert not lab.counter and not lab.requests and not lab.ws.sent


@pytest.mark.parametrize("requested", [False, True])
@pytest.mark.parametrize("mixed", [False, True])
def test_px3_rejects_the_wrong_projection_or_mixed_rows(requested, mixed):
    lab = Local(origins=requested)
    for r in lab.rows[-1:] if mixed else lab.rows:
        if requested:
            del r["command_origin"]
        else:
            r["command_origin"] = "not_command"
    with pytest.raises(ac.Changed):
        lab.read(command_origin=requested)
    assert len(lab.requests) == 2 and len(lab.ws.sent) == 2


@pytest.mark.parametrize(
    "kind,bad",
    [
        ("command", "not_command"),
        ("command", CANARY),
        ("command", None),
        ("command", 1),
        ("command", ["direct"]),
        ("command", {"text": CANARY}),
        ("follow_up", "direct"),
        ("recovered", "ambiguous"),
        ("conversation", "cut"),
        ("incomplete", "secondary"),
    ],
)
def test_px3_closed_origin_by_kind(kind, bad, capsys):
    lab = Local(command(3, bad), origins=True)
    lab.rows[0]["kind"] = kind
    if kind == "conversation":
        lab.status.update(saved_segments=1, saved_requests=2)
    if kind == "incomplete":
        lab.rows[0].update(channel_contrast="missing", rounding_contrast="missing")
    with pytest.raises(ac.Changed) as failure:
        lab.read(command_origin=True)
    assert len(lab.requests) == 2 and len(lab.ws.sent) == 2
    assert not failure.value.args and capsys.readouterr() == ("", "")


@pytest.mark.parametrize("origin", ["cut", "secondary"])
@pytest.mark.parametrize(
    "state,paired",
    [
        ("pending", False),
        ("unavailable", False),
        ("done", False),
        ("done", True),
        ("absent", True),
    ],
)
def test_px3_forbids_even_an_unfinished_other_view_or_a_pair(origin, state, paired):
    r = command(3, origin)
    r["trial_coverage"][1] = (
        view("quiet") if state == "done" else view("none", "unknown", state)
    )
    r["pair_available"] = paired
    lab = Local(r, origins=True)
    with pytest.raises(ac.Changed):
        lab.read(command_origin=True)
    assert len(lab.requests) == 2 and len(lab.ws.sent) == 2


def test_px3_swapping_origins_alone_breaks_confirmation_even_at_equal_totals():
    lab = Local(command(4, "ambiguous"), command(3, "direct"), origins=True)

    def swap(reply):
        if lab.counter == 2:
            a, b = reply["snapshot"]["rows"][:2]
            a["command_origin"], b["command_origin"] = (
                b["command_origin"],
                a["command_origin"],
            )

    lab.alter = swap
    with pytest.raises(ac.Changed):
        lab.read(command_origin=True)
    assert lab.counter == 3 and len(lab.requests) == 8 and len(lab.ws.sent) == 4


@pytest.mark.parametrize(
    "issue", ["expiry", "pause", "grant", "rotation", "evaluation", "coverage", "text"]
)
def test_px3_second_scan_cannot_bypass_existing_guards(issue, capsys):
    lab = Local(command(3, "secondary"), origins=True)

    def damage(reply):
        if lab.counter == 2:
            r = reply["snapshot"]["rows"][0]
            if issue == "expiry":
                r["expires_at"] = 14
            elif issue == "pause":
                lab.status["enabled"] = False
            elif issue == "grant":
                lab.status["private_mode"] = False
            elif issue == "evaluation":
                lab.status["voice_evaluation_only"] = True
            elif issue == "rotation":
                lab.status["revision"] = "replacement"
            elif issue == "coverage":
                r["trial_coverage"].pop()
            elif issue == "text":
                r["text"] = CANARY

    lab.alter = damage
    with pytest.raises(ac.Changed) as failure:
        lab.read(command_origin=True)
    if issue in ("expiry", "coverage", "text"):
        # Invalid page rejected before sending a second receipt.
        assert lab.counter == 2 and len(lab.requests) == 6 and len(lab.ws.sent) == 3
    else:
        # Permission checked again even with all receipts acknowledged.
        assert lab.counter == 3 and len(lab.requests) == 8 and len(lab.ws.sent) == 4
    assert not failure.value.args and capsys.readouterr() == ("", "")


def _stereo(index, a, b, *, pair=False, bound="unclassified", origin=None):
    item = row() | dict(index=index, kind="command", pair_available=pair)
    item["channel_contrast"] = (
        "live" if bound in ("clipped", "indeterminate") else bound
    )
    item["rounding_contrast"] = bound
    item["trial_coverage"][:2] = [a, b]
    if origin is not None:
        item["command_origin"] = origin
    return item


def _joint_counts(group):
    return {k: v for k, v in group.items() if k.startswith("joint_")}


@pytest.mark.parametrize("bad", [None, 0, 1, "true", [], {}])
def test_joint_option_is_local_and_strictly_boolean(bad):
    lab = Local()
    with pytest.raises(ac.Changed) as error:
        lab.read(joint_channels=bad)
    assert type(error.value.__context__) is ac.Changed
    assert not lab.counter and not lab.requests and not lab.ws.sent


@pytest.mark.parametrize("origins,reads", [(False, False), (True, False), (True, True)])
def test_joint_preserves_previous_counts_wire_and_acknowledgements(
    origins, reads, capsys, monkeypatch
):
    # Keep even the normally fresh live_hello client ID fixed across the fakes.
    monkeypatch.setattr(
        ac, "uuid", SimpleNamespace(UUID=UUID, uuid4=lambda: UUID(int=80))
    )

    def scan(**kwargs):
        lab = Local(
            _stereo(
                3,
                view("quiet"),
                view("sustained", "rail", "unavailable"),
                pair=True,
                bound="clipped",
                origin="direct" if origins else None,
            ),
            origins=origins,
        )
        if reads:
            lab.flags += ("read_coverage",)
            for item in lab.rows:
                item["read_coverage"] = dict(second="done", third="unavailable")
        result = lab.read(command_origin=origins, read_coverage=reads, **kwargs)
        return result, lab.requests, lab.ws.sent, lab.counter

    default = scan()
    assert scan(joint_channels=False) == default
    result, *wire = scan(joint_channels=True)
    assert wire == list(default[1:])
    assert not any(
        k.startswith("joint_") for g in default[0]["living"].values() for k in g
    )
    assert not any(
        value in json.dumps(result)
        for value in (ID, LIVE, NONCE, CANARY, "index", "expires_at")
    )
    group = result["living"]["command_direct" if origins else "command"]
    assert _joint_counts(group) == {
        "joint_cell_paired_clipped_a_four_b_rail_vad_b_only": 1,
        "joint_rail_b_only": 1,
        "joint_weak_a_b_only": 1,
        "joint_weak_a_quiet_b_sustained": 1,
    }
    for key in _joint_counts(group):
        del group[key]
    assert json.dumps(result) == json.dumps(default[0])
    assert capsys.readouterr() == ("", "")


def test_joint_sparse_matrices_count_each_crop_once_across_pages():
    margins = ("rail", "below_two", "below_four", "four")
    voices = [
        ("sustained", "sustained", "both"),
        ("sustained", "quiet", "a_only"),
        ("brief", "sustained", "b_only"),
        ("quiet", "sustained", "b_only"),
        ("sustained", "brief", "a_only"),
        ("quiet", "brief", "neither"),
        ("levels", "sustained", "incomplete"),
        ("sustained", "levels", "incomplete"),
        ("levels", "levels", "incomplete"),
    ]
    entries = []
    expected = Counter()
    for pair, tag in [(False, "unpaired"), (True, "paired")]:
        for ma in margins:
            for mb in margins:
                for sa, sb, voice in voices:
                    entries.append(
                        _stereo(len(entries) + 3, view(sa, ma), view(sb, mb), pair=pair)
                    )
                    expected[
                        f"joint_cell_{tag}_unclassified_a_{ma}_b_{mb}_vad_{voice}"
                    ] += 1
    lab = Local(*reversed(entries))
    group = lab.read(joint_channels=True)["living"]["command"]
    assert group["both_levels"] == sum(expected.values()) == 288
    assert group["paired"] == group["both_levels_without_pair"] == 144
    assert group["other_neutral_compared"] == 192
    assert (
        group["other_neutral_gain_sustained"]
        == group["other_neutral_loss_sustained"]
        == 64
    )
    expected.update(
        joint_rail_a_only=54,
        joint_rail_b_only=54,
        joint_weak_a_b_only=16,
        joint_weak_b_a_only=16,
        joint_weak_a_brief_b_sustained=8,
        joint_weak_a_quiet_b_sustained=8,
        joint_weak_b_brief_a_sustained=8,
        joint_weak_b_quiet_a_sustained=8,
    )
    assert _joint_counts(group) == dict(expected)
    assert all(type(n) is int and n > 0 for n in _joint_counts(group).values())


def test_joint_room_origin_and_rounding_are_independent_of_pair_availability():
    bounds = ("unclassified", "zero", "clipped", "indeterminate", "live", "other")
    lab = Local(origins=True)
    lab.by_room = {"living": lab.rows}
    for i, bound in enumerate(bounds, 3):
        rows = lab.by_room.setdefault("hall" if i < 6 else "cocina", [])
        rows.insert(
            0,
            _stereo(
                i,
                view("sustained"),
                view("brief", "below_two"),
                bound=bound,
                origin="ambiguous" if i % 2 else "direct",
            ),
        )
    lab.status["saved_requests"] += len(bounds)
    summary = lab.read(joint_channels=True, command_origin=True)
    assert summary["escritorio"] == {}
    assert all(not _joint_counts(g) for g in summary["living"].values())
    for room, origin, labels in (
        ("hall", "ambiguous", ("unclassified", "clipped")),
        ("hall", "direct", ("zero",)),
        ("cocina", "ambiguous", ("live",)),
        ("cocina", "direct", ("indeterminate", "other")),
    ):
        assert _joint_counts(summary[room]["command_" + origin]) == {
            f"joint_cell_unpaired_{label}_a_four_b_below_two_vad_a_only": 1
            for label in labels
        }


def test_joint_missing_levels_never_count_as_silence_or_complete_vad():
    entries = []
    for missing in (view("none", "unknown", "pending"), view("detector", "unknown")):
        for a, b in ((missing, view("sustained")), (view("sustained"), missing)):
            entries.append(_stereo(len(entries) + 3, a, b))
    entries.append(_stereo(7, view("sustained"), view("none", "unknown", "absent")))
    group = Local(*reversed(entries)).read(joint_channels=True)["living"]["command"]
    assert group["clips"] == 5
    assert not group["both_levels"] and not _joint_counts(group)


@pytest.mark.parametrize(
    "issue", ["pair", "margin", "signal", "rounding", "text", "flag", "expired", "swap"]
)
def test_joint_discards_invalid_or_changed_second_inventory(issue, capsys):
    lab = Local(
        _stereo(4, view("quiet"), view("sustained", "below_two"), bound="live"),
        _stereo(3, view("sustained", "below_two"), view("quiet"), bound="other"),
    )

    def damage(reply):
        if lab.counter != 2:
            return
        a, b = reply["snapshot"]["rows"][:2]
        if issue == "pair":
            a["pair_available"] = 1
        elif issue == "margin":
            a["trial_coverage"][0]["trial_margin"] = CANARY
        elif issue == "signal":
            a["trial_coverage"][1]["trial_signal"] = CANARY
        elif issue == "rounding":
            a["rounding_contrast"] = "other"
        elif issue == "text":
            a["trial_coverage"][0]["text"] = CANARY
        elif issue == "flag":
            a["joint_channels"] = True
        elif issue == "expired":
            a["expires_at"] = 14
        else:
            a["trial_coverage"], b["trial_coverage"] = (
                b["trial_coverage"],
                a["trial_coverage"],
            )

    lab.alter = damage
    with pytest.raises(ac.Changed) as error:
        lab.read(joint_channels=True)
    assert type(error.value.__context__) is ac.Changed
    assert not error.value.args and capsys.readouterr() == ("", "")
    assert len(lab.ws.sent) == (4 if issue == "swap" else 3)


def test_joint_excludes_noncommands_cut_and_secondary_from_every_bucket():
    items = [
        command(6, "cut"),
        command(5, "secondary"),
        row() | dict(index=4, kind="conversation"),
        row()
        | dict(
            index=3,
            kind="incomplete",
            channel_contrast="missing",
            rounding_contrast="missing",
        ),
    ]
    lab = Local(*items, origins=True)
    lab.status.update(saved_requests=5, saved_segments=1)
    groups = lab.read(command_origin=True, joint_channels=True)["living"]
    assert set(groups) == {
        "command_cut",
        "command_secondary",
        "conversation",
        "incomplete",
        "follow_up",
        "recovered",
    }
    for group in groups.values():
        assert group["clips"] == 1
        assert "both_levels" not in group
        assert not _joint_counts(group)


def test_joint_weakness_and_voice_must_coincide_on_the_same_crop_without_pw1():
    def local(weak, strong):
        return Local(
            _stereo(4, view("quiet", "four"), view(weak, "below_two")),
            _stereo(3, view("quiet", "below_four"), view(strong, "below_two")),
        )

    yes, no = ("sustained", "brief"), ("brief", "sustained")
    assert local(*yes).read() == local(*no).read()
    hit = local(*yes).read(joint_channels=True)["living"]["command"]
    miss = local(*no).read(joint_channels=True)["living"]["command"]
    assert hit["both_levels_without_pair"] == miss["both_levels_without_pair"] == 2
    assert hit["joint_weak_a_b_only"] == hit["joint_weak_a_quiet_b_sustained"] == 1
    assert not any(k.startswith("joint_weak_") for k in miss)


@pytest.mark.parametrize(
    "kind,origin",
    [
        ("command", "cut"),
        ("command", "secondary"),
        *(
            (kind, origin)
            for kind in ("conversation", "incomplete", "follow_up", "recovered")
            for origin in (None, "not_command")
        ),
    ],
)
@pytest.mark.parametrize("pair", [False, True])
def test_joint_rejects_forbidden_second_channel_instead_of_skipping_it(
    kind, origin, pair
):
    item = _stereo(
        3,
        view("quiet"),
        view("sustained", "below_four"),
        pair=pair,
        origin=origin,
        bound="missing" if kind == "incomplete" else "unclassified",
    )
    item["kind"] = kind
    origins = origin is not None
    lab = Local(item, origins=origins)
    if kind == "conversation":
        lab.status.update(saved_requests=2, saved_segments=1)
    with pytest.raises(ac.Changed) as error:
        lab.read(command_origin=origins, joint_channels=True)
    assert type(error.value.__context__) is ac.Changed
    # A rejected page must never be acknowledged, even without a PW1 result.
    assert lab.counter == 1 and len(lab.requests) == 2
    assert [m["type"] for m in lab.ws.sent] == ["live_hello", "live_reset_ack"]


def test_joint_valid_rounding_changes_invalidate_the_tape_even_at_equal_counts():
    def inventory(first, second):
        return Local(
            _stereo(4, view("brief"), view("sustained"), bound=first),
            _stereo(3, view("brief"), view("sustained"), bound=second),
        )

    # Both arrangements pass independently and have the same aggregate cells.
    stable = inventory("live", "indeterminate").read(joint_channels=True)
    assert stable == inventory("indeterminate", "live").read(joint_channels=True)
    counts = stable["living"]["command"]
    assert counts["contrast_live"] == counts["both_levels"] == 2
    assert counts["rounding_live"] == counts["rounding_indeterminate"] == 1

    lab = inventory("live", "indeterminate")

    def swap_bounds(reply):
        if lab.counter == 2:
            a, b = reply["snapshot"]["rows"][:2]
            a["rounding_contrast"], b["rounding_contrast"] = (
                b["rounding_contrast"],
                a["rounding_contrast"],
            )

    lab.alter = swap_bounds
    with pytest.raises(ac.Changed) as error:
        lab.read(joint_channels=True)
    assert type(error.value.__context__) is ac.Changed
    # Both pages passed validation and were acknowledged before comparison.
    assert lab.counter == 3 and len(lab.requests) == 8
    assert lab.ws.sent[2:] == [
        dict(type="live_ack", receipts=[envelope(n)["receipt"]]) for n in (2, 6)
    ]
