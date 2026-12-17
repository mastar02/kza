"""VT3 synthetic counters and timestamps. No audio, device or model."""

import json
from copy import deepcopy

import pytest

from experiment import Invalid
from verifier_rooms import summarize

MARKER = "contenido ficticio"
FRAME = 1280
END_US = 240_000


def room(j):
    count = int(j == 0)
    return dict(
        frames=4,
        recoveries=0,
        detected=count,
        selected=count,
        published=count,
        dropped=0,
        lag_us=[100 * j, 0, 500, 80000],
        wake_us=[j + 1] * 4,
    )


@pytest.fixture
def sample():
    events = [
        dict(
            id=f"blind-0-{700+i//4}-{i%4}",
            sha256=f"{i+100:064x}",
            frames=4,
            detected=int(i < 129),
            selected=int(i < 129),
            clips=[],
        )
        for i in range(640)
    ]
    for i, e in enumerate(events[:129]):
        e["clips"].append(
            dict(
                kind=5,
                start=FRAME,
                end=3 * FRAME,
                shadow=f"{MARKER} {i}",
                shadow_ms=100,
            )
        )
    rows = {}
    for order in ("forward", "reverse"):
        reverse = order == "reverse"
        for threads, worker in ((1, 1000), (2, 850), (4, 500)):
            batch = []
            for e in events[:129]:
                c = dict(
                    e["clips"][0],
                    room=0,
                    shadow_ms=worker,
                    received_us=END_US + 1200 * worker,
                )
                batch.append(
                    dict(
                        id=e["id"],
                        sha256=e["sha256"],
                        threads=threads,
                        reverse=reverse,
                        rooms=[room(j) for j in range(4)],
                        clips=[c],
                    )
                )
            rows[order, threads] = batch[::-1] if reverse else batch
    return events, rows


def encode(rows):
    return {
        k: b"".join((json.dumps(r, ensure_ascii=False) + "\n").encode() for r in data)
        for k, data in rows.items()
    }


def lose(row):
    row["clips"].clear()
    row["rooms"][0].update(published=0, dropped=1)


def test_complete_populations_and_exclusive_measurements_per_order_and_room(
    sample, capsys
):
    events, rows = sample
    original = deepcopy(events)
    data = encode(rows)
    report = summarize(events, data)
    assert original == events and data == encode(rows)
    assert report["blocked_by"] == {"2": [], "4": []}
    assert report["synthetic_only"] is True
    for flag in (
        "independent_validation",
        "physical_actions_measured",
        "production_authorized_by_report",
    ):
        assert report[flag] is False
    for order in ("forward", "reverse"):
        for key, worker in (("1", 1000), ("2", 850), ("4", 500)):
            for group, n in (("all", 129), ("sf2_losses", 4), ("other", 125)):
                item = report["cells"][order][key][group]
                assert item["n"] == item["exact"] == n
                assert item["missing"] == item["extra_publications"] == 0
                for duration, value in (
                    ("shadow_ms", worker),
                    ("delivery_us", worker * 1200),
                ):
                    clock = item[duration]
                    assert clock["n"] == n
                    assert (
                        clock["p50"]
                        == clock["p95"]
                        == clock["p99"]
                        == clock["max"]
                        == value
                    )
                    paired = item["vs_one"][duration]
                    assert paired["faster"] == (n if key != "1" else 0)
                    assert paired["equal"] + paired["faster"] == n
                for j in range(4):
                    r = item["rooms"][str(j)]
                    assert r["frames"] == r["lag_us"]["n"] == r["wake_us"]["n"] == 4 * n
                    assert r["lag_us"]["gt_80ms"] == 0
                    assert r["lag_us"]["p50"] == 100 * j
                    assert r["lag_us"]["p95"] == 80_000
                    assert r["wake_us"]["p99"] == j + 1
                    assert r["published"] == (n if j == 0 else 0)
    printable = json.dumps(report, ensure_ascii=False)
    assert all(
        s not in printable for s in ("blind-", MARKER, events[0]["sha256"], '"shadow":')
    )
    assert capsys.readouterr() == ("", "")


def test_pairs_align_by_the_same_wave_in_reverse_not_by_sorted_latency(sample):
    events, rows = sample
    rows["reverse", 4][-21]["rooms"][2]["lag_us"][:2] = [0, 200]
    for n in (1, 4):
        before, after = rows["reverse", n][-21], rows["reverse", n][-23]
        for r in rows["reverse", n]:
            r["clips"][0].update(shadow_ms=500, received_us=END_US + 700000)
        (before if n == 1 else after)["clips"][0].update(
            shadow_ms=600, received_us=END_US + 900000
        )
    out = summarize(events, encode(rows))
    group = out["cells"]["reverse"]["4"]["sf2_losses"]
    slot = group["rooms"]["2"]["lag_us"]["vs_one"]
    assert (slot["faster"], slot["equal"], slot["slower"]) == (1, 14, 1)
    assert slot["delta"]["p95"] == 200
    assert group["vs_one"]["matched"] == 4
    for k, delta in (("shadow_ms", 100), ("delivery_us", 200000)):
        pairs = group["vs_one"][k]
        assert (pairs["faster"], pairs["equal"], pairs["slower"]) == (1, 2, 1)
        assert pairs["delta"]["p95"] == delta
        assert out["cells"]["reverse"]["4"]["other"]["vs_one"][k]["equal"] == 125
    assert out["blocked_by"]["4"] == [
        "reverse_shadow_ms_p95_insufficient_gain",
        "reverse_delivery_us_p95_insufficient_gain",
    ]


def test_losses_are_not_zero_latency_and_incomplete_baseline_cannot_pass(sample):
    events, rows = sample
    for i in (20, 22, 40, 46):
        lose(rows["forward", 2][i])
    lose(rows["forward", 1][20])
    out = summarize(events, encode(rows))
    lost = out["cells"]["forward"]["2"]["sf2_losses"]
    assert lost["exact"] == 0 and lost["missing"] == lost["desk_absent"] == 4
    for k in ("shadow_ms", "delivery_us"):
        assert lost[k]["n"] == 0 and lost[k]["p95"] is None
        assert lost["vs_one"][k]["delta"]["p99"] is None
    pairs = lost["vs_one"]
    assert (pairs["lost"], pairs["recovered"], pairs["neither"]) == (3, 0, 1)
    assert out["cells"]["forward"]["4"]["all"]["vs_one"]["recovered"] == 1
    assert out["blocked_by"]["2"] == [
        "forward_missing",
        "forward_dropped",
        "forward_incomplete_pairs",
    ]
    assert out["blocked_by"]["4"] == ["forward_incomplete_pairs"]


def test_duplicate_and_changed_geometry_kind_or_text_do_not_restore_coverage(sample):
    events, rows = sample
    a, b, c, d = rows["forward", 2][:4]
    a["clips"].append(dict(a["clips"][0], received_us=END_US + 1300000))
    a["rooms"][0].update(detected=2, selected=2, published=2)
    b["clips"][0]["start"] = 0
    c["clips"][0].update(kind=1, shadow="", shadow_ms=0)
    d["clips"][0]["shadow"] += " "
    out = summarize(events, encode(rows))
    call = out["cells"]["forward"]["2"]["all"]
    assert call["missing"] == 3
    assert call["extra_publications"] == 1
    assert call["exact"] == call["shadow_ms"]["n"] == 125
    assert call["vs_one"]["lost"] == 4
    assert out["blocked_by"]["2"] == [
        "forward_missing",
        "forward_extra_publications",
        "forward_kind_changed",
        "forward_geometry_changed",
        "forward_text_changed",
        "forward_detected_changed",
        "forward_selected_changed",
        "forward_incomplete_pairs",
    ]


@pytest.mark.parametrize("kind", [None, 1, 5])
def test_noise_detection_is_not_a_desk_call_even_if_it_has_the_same_clip(sample, kind):
    events, rows = sample
    case = rows["reverse", 4][0]
    extra = case["rooms"][3]
    extra.update(detected=1)
    if kind is not None:
        c = case["clips"].pop()
        c.update(room=3, kind=kind)
        if kind == 1:
            c.update(shadow="", shadow_ms=0)
        lose(case)
        case["clips"].append(c)
        extra.update(published=1, selected=1)
    out = summarize(events, encode(rows))
    item = out["cells"]["reverse"]["4"]["all"]
    assert item["rooms"]["3"]["detected"] == item["noise_activations"] == 1
    assert (
        item["missing"]
        == item["desk_absent"]
        == item["extra_publications"]
        == int(kind is not None)
    )
    assert "reverse_noise_activations" in out["blocked_by"]["4"]


@pytest.mark.parametrize(
    "field,slow,value,reason",
    [
        ("shadow_ms", 7, 851, "shadow_ms_p95_insufficient_gain"),
        ("received_us", 7, END_US + 1020001, "delivery_us_p95_insufficient_gain"),
        ("received_us", 2, END_US + 1200001, "delivery_us_p99_regression"),
        ("received_us", 2, END_US + 1200000, None),
        ("shadow_ms", 6, 851, None),
        ("received_us", 1, END_US + 849999, "shadow_gt_delivery"),
    ],
)
def test_each_gain_and_p99_compared_with_integer_precision(
    sample, field, slow, value, reason
):
    events, rows = sample
    for row in rows["reverse", 2][:slow]:
        row["clips"][0][field] = value
    out = summarize(events, encode(rows))
    assert out["blocked_by"] == {
        "2": [] if reason is None else ["reverse_" + reason],
        "4": [],
    }


def test_single_overruns_recovery_or_drop_in_any_room_survive_percentiles(sample):
    events, rows = sample
    room_list = rows["forward", 4][46]["rooms"]
    room_list[0]["dropped"] = 1
    room_list[1]["lag_us"][-1] = 80001
    room_list[2]["wake_us"][2] = 80001
    room_list[3]["recoveries"] = 1
    out = summarize(events, encode(rows))
    assert out["blocked_by"]["4"] == [
        "forward_dropped",
        "forward_recoveries",
        "forward_lag_us_overrun",
        "forward_wake_us_overrun",
    ]
    run = out["cells"]["forward"]["4"]
    for i, k in (("1", "lag_us"), ("2", "wake_us")):
        assert run["all"]["rooms"][i][k]["gt_80ms"] == 1
        assert run["all"]["rooms"][i][k]["p99"] <= 80000
        assert run["sf2_losses"]["rooms"][i][k]["gt_80ms"] == 1
        assert run["other"]["rooms"][i][k]["gt_80ms"] == 0


def test_no_cross_wave_compensation_for_a_selection_without_a_publication(sample):
    events, rows = sample
    rows["reverse", 2][0]["rooms"][0].update(detected=2, selected=2)
    rows["reverse", 2][1]["rooms"][0].update(dropped=1)
    out = summarize(events, encode(rows))
    run = out["cells"]["reverse"]["2"]["all"]
    assert run["exact"] == 129
    r = run["rooms"]["0"]
    assert r["selected"] == r["published"] + r["dropped"]
    assert r["unaccounted"] == 1
    assert out["blocked_by"]["2"] == [
        "reverse_detected_changed",
        "reverse_selected_changed",
        "reverse_dropped",
        "reverse_unaccounted",
    ]


def test_no_relative_gain_from_zero_without_fabricating_a_duration(sample):
    events, rows = sample
    for threads in (1, 2, 4):
        for row in rows["forward", threads]:
            row["clips"][0].update(received_us=END_US, shadow_ms=0)
    out = summarize(events, encode(rows))
    for key in ("2", "4"):
        assert out["cells"]["forward"][key]["all"]["delivery_us"]["p95"] == 0
        assert out["blocked_by"][key] == [
            "forward_shadow_ms_p95_insufficient_gain",
            "forward_delivery_us_p95_insufficient_gain",
        ]


@pytest.mark.parametrize(
    "scope,mutation",
    [
        ("row", dict(id=MARKER)),
        ("row", dict(sha256="a" * 64)),
        ("row", dict(threads=True)),
        ("row", dict(reverse=0)),
        ("row", dict(rooms=[])),
        ("row", dict(extra=1)),
        ("room", dict(frames=5)),
        ("room", dict(published=0)),
        ("room", dict(detected=0)),
        ("room", dict(selected=False)),
        ("room", dict(recoveries=-1)),
        ("room", dict(dropped=True)),
        ("room", dict(wake_us=[1] * 3)),
        ("room", dict(lag_us=[1] * 5)),
        ("room", dict(wake_us=[1, 0.0, 0, 0])),
        ("room", dict(lag_us=[-1] * 4)),
        ("room", dict(extra=MARKER)),
        ("clip", dict(room=False)),
        ("clip", dict(room=4)),
        ("clip", dict(kind=4)),
        ("clip", dict(kind=True)),
        ("clip", dict(kind=1, shadow="")),
        ("clip", dict(kind=1, shadow_ms=0)),
        ("clip", dict(start=1)),
        ("clip", dict(end=3 * FRAME - 1)),
        ("clip", dict(start=3 * FRAME)),
        ("clip", dict(end=5 * FRAME)),
        ("clip", dict(shadow_ms=2**32)),
        ("clip", dict(shadow_ms=True)),
        ("clip", dict(shadow="  ")),
        ("clip", dict(received_us=END_US - 1)),
        ("clip", dict(received_us=False)),
        ("clip", dict(received_us=2**64)),
        ("clip", dict(extra=MARKER)),
    ],
)
def test_closed_types_capabilities_geometry_and_clock(sample, scope, mutation):
    events, rows = sample
    row = rows["forward", 1][0]
    {"row": row, "room": row["rooms"][0], "clip": row["clips"][0]}[scope].update(
        mutation
    )
    with pytest.raises(Invalid, match="^verifier_rooms$"):
        summarize(events, encode(rows))


@pytest.mark.parametrize(
    "fault",
    [
        "grid",
        "bool",
        "missing",
        "double",
        "swap",
        "wrong_direction",
        "duplicate_key",
        "truncated",
        "malformed",
        "surrogate",
        "bytearray",
        "origin",
        "not_unique",
        "primary_too",
    ],
)
def test_population_order_and_jsonl_are_mandatory(sample, fault):
    events, rows = sample
    key = ("reverse", 4)
    batch = rows[key]
    if fault == "missing":
        batch.pop()
    elif fault == "double":
        batch.append(batch[-1])
    elif fault == "swap":
        batch[:2] = reversed(batch[:2])
    elif fault == "wrong_direction":
        batch.reverse()
    elif fault == "origin":
        events[0]["clips"][0]["end"] -= 1
    elif fault == "not_unique":
        events[0]["clips"].append(events[1]["clips"].pop())
    elif fault == "primary_too":
        events[0]["clips"].append(dict(kind=1))
    data = encode(rows)
    if fault == "grid":
        del data[key]
    elif fault == "bool":
        data["reverse", True] = data.pop(("reverse", 1))
    elif fault == "duplicate_key":
        data[key] = data[key].replace(b"{", b'{"threads":4,', 1)
    elif fault == "truncated":
        data[key] = data[key][:-1]
    elif fault == "malformed":
        data[key] = b"\xff" + data[key]
    elif fault == "surrogate":
        data[key] = data[key].replace(MARKER.encode(), b"\\ud800", 1)
    elif fault == "bytearray":
        data[key] = bytearray(data[key])
    with pytest.raises(Invalid, match="^verifier_rooms$"):
        summarize(events, data)
