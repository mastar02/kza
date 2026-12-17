"""VP3. Synthetic slots with no audio, inference, timestamps or user data."""

from copy import deepcopy
import json

import pytest

from experiment import Invalid
from verifier_cpu import summarize

MS = 1_000_000
SF2 = {"blind-0-705-0", "blind-0-705-2", "blind-0-710-0", "blind-0-711-2"}
CANARY = "señal-privada-de-prueba"


@pytest.fixture
def sample():
    events = [
        dict(id=f"blind-0-{item}-{profile}", clips=[])
        for item in range(700, 860)
        for profile in range(4)
    ]
    # The first wave has a normal publication, then two verifier calls.
    # A filtered enumeration, reversing just the waves, or keying by id fails.
    events[0]["clips"].append(dict(kind=1, start=0, end=25600, shadow="", shadow_ms=0))
    slots = []
    for i, event in enumerate([events[0], *events[:128]]):
        start = len(event["clips"]) * 25600
        text = f"{CANARY} {i}" if i else ""
        slots.append(
            dict(
                id=event["id"],
                clip=len(event["clips"]),
                start=start,
                end=start + 25600,
                text=text,
            )
        )
        event["clips"].append(
            dict(kind=5, start=start, end=start + 25600, shadow=text, shadow_ms=i)
        )
    rows = {}
    for order in ("forward", "reverse"):
        reverse = order == "reverse"
        for threads, ms in ((1, 1000), (2, 850), (4, 500)):
            rows[order, threads] = [
                dict(r, threads=threads, reverse=reverse, elapsed_ns=ms * MS)
                for r in (reversed(slots) if reverse else slots)
            ]
    return events, rows


def encode(rows):
    return b"".join((json.dumps(r, ensure_ascii=False) + "\n").encode() for r in rows)


def ledgers(rows):
    return {key: encode(data) for key, data in rows.items()}


def test_authentic_order_coordinates_nearest_rank_and_price_of_each_call(
    sample, capsys
):
    events, rows = sample
    before = deepcopy(events)
    data = ledgers(rows)
    out = summarize(events, data)
    assert events == before and data == ledgers(rows)
    assert out["blocked_by"] == {"2": [], "4": []}
    assert out["synthetic_only"] is True
    for flag in (
        "production_authorized_by_report",
        "independent_validation",
        "physical_actions_measured",
    ):
        assert out[flag] is False
    assert out["original"]["all"] == dict(
        n=129,
        p50_ns=64 * MS,
        p95_ns=122 * MS,
        p99_ns=127 * MS,
        max_ns=128 * MS,
        ge_900ms=0,
        ge_1500ms=0,
        ge_1800ms=0,
    )
    assert out["original"]["sf2_losses"]["p50_ns"] == 23 * MS
    for order in ("forward", "reverse"):
        for threads, ms, speed in (
            ("1", 1000, 1000),
            ("2", 850, 1176),
            ("4", 500, 2000),
        ):
            for group, n in (("all", 129), ("sf2_losses", 4), ("other", 125)):
                cell = out["cells"][order][threads][group]
                assert cell["n"] == n
                assert (
                    cell["p50_ns"]
                    == cell["p95_ns"]
                    == cell["p99_ns"]
                    == cell["max_ns"]
                    == ms * MS
                )
                assert (
                    cell["text_vs_original"]
                    == cell["text_vs_other_order"]
                    == cell["text_vs_one"]
                    == 0
                )
                paired = cell["vs_one"]
                assert paired["faster"] == (n if threads != "1" else 0)
                assert paired["equal"] + paired["faster"] == n
                assert paired["p50_speedup_milli"] == speed
    rendered = json.dumps(out, ensure_ascii=False)
    assert all(
        token not in rendered for token in ("blind-", CANARY, '"text":', '"id":')
    )
    assert capsys.readouterr() == ("", "")


def test_paired_times_do_not_match_sorted_ranks_or_use_the_other_pass(sample):
    events, rows = sample
    # Both timings are from one wave, at different original publication
    # indices. The distributions match but these two deltas are nonzero.
    for threads in (1, 4):
        for r in rows["reverse", threads]:
            r["elapsed_ns"] = 500 * MS
        first, second = rows["reverse", threads][-2:]
        (first if threads == 1 else second)["elapsed_ns"] = 1500 * MS
    out = summarize(events, ledgers(rows))
    rev = out["cells"]["reverse"]["4"]["other"]["vs_one"]
    assert (rev["faster"], rev["equal"], rev["slower"]) == (1, 123, 1)
    assert rev["p50_speedup_milli"] == 1000
    assert rev["new_ge_1500ms"] == rev["cleared_ge_1500ms"] == 1
    assert rev["max_slowdown_ns"] == 1000 * MS
    assert out["blocked_by"]["4"] == [
        "reverse_p50_ns_insufficient_gain",
        "reverse_p95_ns_insufficient_gain",
    ]


def test_equal_text_totals_do_not_hide_a_swapped_empty_reading(sample):
    events, rows = sample
    a, b = rows["reverse", 2][-2:]
    a["text"], b["text"] = b["text"], a["text"]
    out = summarize(events, ledgers(rows))
    cell = out["cells"]["reverse"]["2"]["other"]
    assert (
        cell["text_vs_original"]
        == cell["text_vs_other_order"]
        == cell["text_vs_one"]
        == 2
    )
    assert out["blocked_by"]["2"] == [
        "forward_text_vs_other_order",
        "reverse_text_vs_original",
        "reverse_text_vs_other_order",
        "reverse_text_vs_one",
    ]
    assert not out["blocked_by"]["4"]


def test_consistent_drift_from_original_and_from_one_are_distinct(sample):
    events, rows = sample
    for (order, n), records in rows.items():
        if n == 1 or n == 4:
            witness = next(r for r in records if r["id"] == "blind-0-710-0")
            witness["text"] += " "
    out = summarize(events, ledgers(rows))
    for order in ("forward", "reverse"):
        cells = out["cells"][order]
        assert cells["4"]["sf2_losses"]["text_vs_original"] == 1
        assert cells["4"]["sf2_losses"]["text_vs_one"] == 0
        assert cells["2"]["sf2_losses"]["text_vs_original"] == 0
        assert cells["2"]["sf2_losses"]["text_vs_one"] == 1
    for key, reason in (("2", "text_vs_one"), ("4", "text_vs_original")):
        assert out["blocked_by"][key] == [
            f"{o}_{reason}" for o in ("forward", "reverse")
        ]


@pytest.mark.parametrize(
    "slow,ns,expected",
    [
        (1, 1799 * MS, []),  # p99 of 125 ignores the single worst observation.
        (2, 1000 * MS, []),
        (2, 1000 * MS + 1, ["p99_ns_regression"]),
        (6, 850 * MS + 1, []),
        (7, 850 * MS + 1, ["p95_ns_insufficient_gain"]),
        (63, 850 * MS + 1, ["p50_ns_insufficient_gain", "p95_ns_insufficient_gain"]),
    ],
)
def test_gate_exact_to_one_ns_and_one_clip_in_reverse(sample, slow, ns, expected):
    events, rows = sample
    other = [r for r in rows["reverse", 2] if r["id"] not in SF2]
    for row in other[:slow]:
        row["elapsed_ns"] = ns
    out = summarize(events, ledgers(rows))
    assert out["blocked_by"] == {"2": ["reverse_" + e for e in expected], "4": []}


def test_exploratory_clips_do_not_set_percentiles_but_can_veto(sample):
    events, rows = sample
    selected = [r for r in rows["forward", 4] if r["id"] in SF2]
    for r, ns in zip(
        selected, [900 * MS - 1, 900 * MS, 1500 * MS, 1800 * MS], strict=True
    ):
        r["elapsed_ns"] = ns
    out = summarize(events, ledgers(rows))
    assert out["blocked_by"] == {"2": [], "4": ["forward_ge_1800ms"]}
    cell = out["cells"]["forward"]["4"]["sf2_losses"]
    assert (cell["ge_900ms"], cell["ge_1500ms"], cell["ge_1800ms"]) == (3, 2, 1)
    paired = cell["vs_one"]
    assert paired["slower"] == paired["faster"] == paired["slower_ge_100ms"] == 2
    assert paired["max_slowdown_ns"] == 800 * MS
    assert paired["new_ge_1800ms"] == paired["cleared_ge_900ms"] == 1
    assert paired["new_ge_1500ms"] == 2
    assert out["cells"]["forward"]["4"]["other"]["max_ns"] == 500 * MS


def reject(events, data):
    with pytest.raises(Invalid, match="^verifier_cpu$"):
        summarize(events, data)


@pytest.mark.parametrize(
    "edit",
    [
        dict(id="blind-0-701-0"),
        dict(clip=True),
        dict(clip=0),
        dict(start=25600.0),
        dict(start=0),
        dict(end=51201),
        dict(end=False),
        dict(reverse=0),
        dict(reverse=True),
        dict(threads=True),
        dict(threads=2),
        dict(text=None),
        dict(unexpected=CANARY),
        *(dict(elapsed_ns=v) for v in (0, -1, False, 1.5, 2**64)),
    ],
)
def test_typed_slot_identity_and_time_are_mandatory(sample, edit):
    events, rows = sample
    rows["forward", 1][0].update(edit)
    reject(events, ledgers(rows))


@pytest.mark.parametrize(
    "fault",
    [
        "swap",
        "missing",
        "extra",
        "field",
        "grid",
        "unknown",
        "bool",
        "float",
        "tuple",
        "bytearray",
        "newline",
        "duplicate",
        "surrogate",
        "utf8",
    ],
)
def test_bijective_grid_and_valid_jsonl(sample, fault):
    events, rows = sample
    tail = rows["reverse", 4]
    if fault == "swap":
        tail[-2:] = reversed(tail[-2:])
    elif fault == "missing":
        tail.pop()
    elif fault == "extra":
        tail.append(tail[-1])
    elif fault == "field":
        del tail[-1]["text"]
    data = ledgers(rows)
    key = ("forward", 1)
    if fault == "grid":
        data.pop(key)
    elif fault == "unknown":
        data["forward", 3] = data[key]
    elif fault in {"bool", "float", "tuple"}:
        replace = {
            "bool": ("forward", True),
            "float": ("forward", 1.0),
            "tuple": ("forward", 1, 0),
        }
        data[replace[fault]] = data.pop(key)
    elif fault == "bytearray":
        data[key] = bytearray(data[key])
    elif fault == "newline":
        data[key] = data[key][:-1]
    elif fault == "duplicate":
        data[key] = data[key].replace(b"{", b'{"clip":1,', 1)
    elif fault == "surrogate":
        data[key] = data[key].replace(b'""', b'"\\ud800"', 1)
    elif fault == "utf8":
        data[key] = b"\xff" + data[key]
    reject(events, data)


@pytest.mark.parametrize(
    "fault", ["empty_wave", "order", "kind", "time", "shadow", "span", "count", "loss"]
)
def test_inventory_cannot_silently_change_denominators(sample, fault):
    events, rows = sample
    clip = events[0]["clips"][1]
    if fault == "empty_wave":
        events.pop()
    elif fault == "order":
        events[-2:] = reversed(events[-2:])
    elif fault == "kind":
        clip["kind"] = 5.0
    elif fault == "time":
        clip["shadow_ms"] = False
    elif fault == "shadow":
        clip["shadow"] = None
    elif fault == "span":
        clip["end"] = clip["start"]
    elif fault == "count":
        events[0]["clips"].pop()
    else:
        # Preserve all 129 slots, including 4 tagged as losses, but duplicate
        # one tagged wave and leave another without its required observation.
        events[22]["clips"].extend(events[20]["clips"])
        events[20]["clips"].clear()
        for entries in rows.values():
            for r in entries:
                if r["id"] == "blind-0-705-0":
                    r.update(id="blind-0-705-2", clip=1)
            entries.sort(
                key=lambda r: (r["id"], r["clip"]), reverse=entries[0]["reverse"]
            )
    reject(events, ledgers(rows))
