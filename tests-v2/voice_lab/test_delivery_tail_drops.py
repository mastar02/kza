"""FT122-V. Counted drops on the sealed-in-memory FT68 fixture."""

from copy import deepcopy

import pytest

import delivery_tail_drops as drops
from experiment import Invalid
from hybrid_run import encode
import test_delivery_tail_probe as ft68

campaign = ft68.campaign
archive = ft68.archive
sealed = ft68.sealed
distinct_waves = ft68.distinct_waves
recorded = ft68.recorded
bank = ft68.bank
panel = ft68.panel


def _record(panel, key, states=(1,)):
    row = ft68._record(panel, key, states=states)
    row["audio"]["ft122"] = [[], [], [], []]
    return row


def _add(row, index, stage, *causes):
    audio = row["audio"]
    audio["rooms"][index]["dropped"] += len(causes)
    audio["ft122"][index].extend(dict(stage=stage, cause=c) for c in causes)


def test_whole_panel_unmodified_ft68_map_in_reverse_and_no_raw_content(panel, capsys):
    keys = ft68._keys(panel)[::-1]
    base = [ft68._record(panel, key) for key in keys]
    expected = ft68.probe.verify(*panel, keys, base)
    rows = [_record(panel, k) for k in keys]
    before = encode(rows)
    verified, diag = drops.verify(panel, keys, rows)
    assert len(verified) == len(diag) == 312
    assert list(verified) == list(diag) == keys
    assert verified == expected and encode(rows) == before
    for key, entry in diag.items():
        assert list(entry["rooms"]) == ["escritorio", "living", "cocina", "hall"]
        assert entry["first_primary"] is (verified[key]["kind"] == 1)
        assert entry["first_secondary"] is (verified[key]["kind"] == 5)
        assert not entry["no_delivery"] and not entry["multiple"]
        assert all(room["drops"] == [] for room in entry["rooms"].values())
    payload = encode(diag)
    command = rows[0]["commands"][0]
    for value in (command["id"], command["pcm_sha256"], panel[0][keys[0]]["text"]):
        assert value.encode() not in payload
    assert capsys.readouterr() == ("", "")


def test_absence_multidelivery_and_meter_disagreement_use_first_received(panel):
    keys = ft68._keys(panel)[:4]
    absent, switched, multi, missing = rows = [
        _record(panel, k, states)
        for k, states in zip(keys, ((), (None,), (1, 2), (1,)), strict=True)
    ]
    _add(absent, 0, "secondary_verification", "worker_timeout")
    _add(absent, 1, "provisional", "primary_active", "primary_active")
    _add(absent, 1, "arbitration", "claim_expired")
    _add(absent, 2, "capture", "discontinuity")
    _add(absent, 3, "standby", "reserve_expired")
    meters = absent["audio"]["rooms"]
    meters[0].update(detected=1, selected=1, selected_unpublished=1)
    meters[0]["lag_us"] = list(range(12, 0, -1))
    meters[0]["wake_us"][-1] = 1337
    meters[2].update(inferred=0, wake_us=[], frames_complete=False)
    switched["commands"][0]["kind"] = 1
    multi["commands"][0]["kind"] = 5
    multi["commands"][1]["kind"] = 1
    missing["commands"].clear()
    before = deepcopy(rows)
    verified, diag = drops.verify(panel, keys, rows)
    assert rows == before and list(diag) == keys
    assert [
        (v["first_primary"], v["first_secondary"], v["no_delivery"], v["multiple"])
        for v in diag.values()
    ] == [
        (False, False, True, False),
        (True, False, False, False),
        (False, True, False, True),
        (False, False, True, False),
    ]
    a, b, c, d = verified.values()
    assert a["dropped"] and a["not_published"] and not a["eligible"]
    assert b["kind"] == 5 and b["kind_changed"] and b["probe"] == "error"
    assert c["probe"] == "multiple" and d["publication_mismatch"]
    rooms = diag[keys[0]]["rooms"]
    assert rooms["escritorio"] == dict(
        dropped=1,
        drops=[dict(stage="secondary_verification", cause="worker_timeout")],
        lag_us=dict(n=12, p95=12, max=12),
        wake_us=dict(n=12, p95=1337, max=1337),
    )
    assert rooms["cocina"]["wake_us"] == dict(n=0, p95=None, max=None)
    for i, room in enumerate(rooms.values()):
        assert room["drops"] == before[0]["audio"]["ft122"][i]
        assert room["dropped"] == len(room["drops"])
    absent["audio"]["ft122"][0][0]["cause"] = "altered"
    assert rooms["escritorio"]["drops"][0]["cause"] == "worker_timeout"


def test_nearest_rank_not_max_or_interpolated():
    for n, expected in ((19, 19), (20, 19), (21, 20), (100, 95)):
        assert drops._timing(list(range(n, 0, -1))) == dict(n=n, p95=expected, max=n)
    assert drops._timing([0]) == dict(n=1, p95=0, max=0)


def test_closed_non_lab_vocabulary_and_incompatible_pairs():
    queues = "queue_full queue_closed"
    valid = {
        "capture": "discontinuity",
        "provisional": (
            "primary_active reserve_active playback_active echo_tail playback_state_error "
            "secondary_score_unavailable secondary_score_invalid interruption_active "
            "missing_frame_stamp follow_up_active primary_threshold_met primary_score_invalid "
            "missing_quiet_proof quiet_proof_invalid"
        ),
        "secondary_enqueue": queues,
        "recovery_enqueue": queues,
        "standby": "reserve_expired",
        "arbitration": "claim_expired",
        "secondary_verification": (
            "next_turn queue_closed verifier_disabled empty_text model_error missing_quiet_proof "
            "permit_closed permit_timeout worker_timeout worker_join_error model_lock_error"
        ),
        "secondary_publication": "quiet_proof_invalid playback_active playback_state_error",
        "publication": "capture_epoch_closed no_subscribers",
    }
    allowed = {(s, c) for s, text in valid.items() for c in text.split()}
    assert len(allowed) == 37
    assert {(s, c) for s, cs in drops._CAUSES.items() for c in cs} == allowed
    causes = {c for _, c in allowed} | {
        "no_verified_text",
        "unavailable_or_timeout",
        "lab_literal_veto",
        "lab_secondary_yield",
        "lab_permit_expired",
    }
    for stage in (*valid, "foreign"):
        for cause in causes:
            pair = [dict(stage=stage, cause=cause)]
            if (stage, cause) in allowed:
                assert drops._drops(pair, 1) == pair
            else:
                with pytest.raises(Invalid, match="^ft122_drop_pair$"):
                    drops._drops(pair, 1)


@pytest.mark.parametrize("bad", [None, False, 0, 1.0, [], {}, b"stage", "not_a_cause"])
@pytest.mark.parametrize("field", ["stage", "cause"])
def test_exact_strings_only(field, bad):
    event = dict(stage="capture", cause="discontinuity")
    event[field] = bad
    with pytest.raises(Invalid, match="^ft122_drop_pair$"):
        drops._drops([event], 1)


@pytest.mark.parametrize(
    "event",
    [
        None,
        [],
        {},
        {"stage": "capture"},
        dict(stage="capture", cause="discontinuity", text="private"),
    ],
)
def test_no_free_fields(event):
    with pytest.raises(Invalid, match="^ft122_drop_fields$"):
        drops._drops([event], 1)


@pytest.mark.parametrize(
    "groups", [None, {}, [], [[], [], []], [[], [], [], [], []], ([], [], [], [])]
)
def test_exactly_four_lists_required(panel, groups):
    key = ft68._keys(panel)[0]
    row = _record(panel, key)
    row["audio"]["ft122"] = groups
    with pytest.raises(Invalid, match="^ft122_rooms$"):
        drops.verify(panel, [key], [row])


def test_no_implicit_defaults_for_non_extended_rows_or_schedule(panel):
    key = ft68._keys(panel)[0]
    row = ft68._record(panel, key)
    with pytest.raises(Invalid, match="^ft122_rooms$"):
        drops.verify(panel, [key], [row])
    for bad in (None, {}, dict(audio=[])):
        with pytest.raises(Invalid, match="^ft122_record$"):
            drops.verify(panel, [key], [bad])
    for keys, records in (([key], ()), ([], []), ([key], []), ((key,), [row])):
        with pytest.raises(Invalid, match="^ft122_inputs$"):
            drops.verify(panel, keys, records)


@pytest.mark.parametrize(
    ("fault", "code"),
    [
        ("crossed", "ft122_room_count"),
        ("omitted", "ft122_room_count"),
        ("tuple", "ft122_room_count"),
        ("invalid_pair", "ft122_drop_pair"),
        ("foreign_field", "fj1_fields"),
        ("room_order", "fj_rooms"),
        ("bool_counter", "fj_counts"),
        ("bool_clock", "fj_counts"),
        ("clock_count", "fj_counts"),
        ("clock_overrun", "ft68v_meter"),
        ("wrong_position", "ft68v_record"),
    ],
)
def test_malformed_extension_and_inherited_invariants(panel, fault, code):
    keys = ft68._keys(panel)[:2]
    rows = [_record(panel, k) for k in keys]
    _add(rows[0], 2, "publication", "capture_epoch_closed")
    audio = rows[0]["audio"]
    groups, meters = audio["ft122"], audio["rooms"]
    if fault == "crossed":
        groups[1], groups[2] = groups[2], groups[1]
    elif fault == "omitted":
        groups[2].clear()
    elif fault == "tuple":
        groups[3] = ()
    elif fault == "invalid_pair":
        groups[2][0]["stage"] = "provisional"
    elif fault == "foreign_field":
        audio["extra"] = "private"
    elif fault == "room_order":
        meters.reverse()
    elif fault == "bool_counter":
        meters[2]["dropped"] = True
    elif fault == "bool_clock":
        meters[2]["wake_us"][0] = True
    elif fault == "clock_count":
        meters[2]["lag_us"].pop()
    elif fault == "clock_overrun":
        meters[2]["lag_us"][0] = rows[0]["elapsed_us"] + 1
    else:
        rows.reverse()
    before = deepcopy(rows)
    with pytest.raises(Invalid, match=f"^{code}$"):
        drops.verify(panel, keys, rows)
    assert rows == before
