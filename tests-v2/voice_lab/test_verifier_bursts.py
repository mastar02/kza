"""VT2. Small synthetic ledgers, without models or recordings."""

import json
from copy import deepcopy

import pytest

from experiment import Invalid
from verifier_bursts import summarize

MS = 1_000_000
CANARY = "sintético confidencial"


@pytest.fixture
def sample():
    events = [
        dict(id=f"blind-0-{i}-{p}", clips=[]) for i in range(700, 860) for p in range(4)
    ]
    # Two verifier calls in one wave, after an unrelated primary.
    events[0]["clips"].append(dict(kind=1, start=0, end=1280, shadow="", shadow_ms=0))
    calls = []
    for i, event in enumerate([events[0], *events[:128]]):
        clip = len(event["clips"])
        start = 1280 * clip
        text = f"{CANARY} {i}"
        event["clips"].append(
            dict(kind=5, start=start, end=start + 1280, shadow=text, shadow_ms=10)
        )
        calls.append(
            dict(
                id=event["id"],
                clip=clip,
                start=start,
                end=start + 1280,
                worker_ms=i,
                outcome="ok",
                text=text,
                filler=False,
            )
        )
    calls += [dict(r, filler=True) for r in calls[:3]]
    rows = {}
    for order in ("forward", "reverse"):
        reverse = order == "reverse"
        for threads, time in ((1, 1000), (2, 850), (4, 500)):
            rows[order, threads] = [
                dict(
                    r,
                    batch=i // 4,
                    slot=i % 4,
                    threads=threads,
                    reverse=reverse,
                    elapsed_ns=time * MS,
                )
                for i, r in enumerate(reversed(calls) if reverse else calls)
            ]
    return events, rows


def ledgers(rows):
    return {
        key: b"".join((json.dumps(r, ensure_ascii=False) + "\n").encode() for r in data)
        for key, data in rows.items()
    }


def timeout(row, outcome="permit_timeout"):
    row.update(outcome=outcome, worker_ms=None, text="", elapsed_ns=1801 * MS)


def test_direct_and_reverse_keep_original_and_physical_slot_populations(sample, capsys):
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
    for order in ("forward", "reverse"):
        for threads, ms in (("1", 1000), ("2", 850), ("4", 500)):
            run = out["cells"][order][threads]
            for group, n in (
                ("all", 129),
                ("sf2_losses", 4),
                ("other", 125),
                ("filler", 3),
            ):
                c = run[group]
                assert c["ok"] == c["n"] == n
                assert c["n_filler"] == (3 if group == "filler" else 0)
                assert (
                    c["p50_ns"] == c["p95_ns"] == c["p99_ns"] == c["max_ns"] == ms * MS
                )
                assert (
                    c["text_vs_original"]
                    == c["worker_timeout"]
                    == c["permit_timeout"]
                    == 0
                )
            assert run["all"]["worker_p95_ms"] == 122
            assert run["sf2_losses"]["worker_p95_ms"] == 47
            assert run["filler"]["worker_p95_ms"] == 2
            slots = run["by_slot"]
            assert [slots[str(i)]["n"] for i in range(4)] == [33] * 4
            assert [slots[str(i)]["n_filler"] for i in range(4)] == (
                [0, 1, 1, 1] if order == "forward" else [1, 1, 1, 0]
            )
    encoded = json.dumps(out, ensure_ascii=False)
    assert all(x not in encoded for x in (CANARY, "blind-", '"id":', '"text":'))
    assert capsys.readouterr() == ("", "")


def test_late_and_changed_filler_veto_without_distorting_first_129(sample):
    events, rows = sample
    a, b, c = rows["reverse", 2][:3]
    a["elapsed_ns"] = 1800 * MS
    b["text"] += " "
    timeout(c)
    timeout(rows["forward", 4][-1], "worker_timeout")
    out = summarize(events, ledgers(rows))
    assert out["blocked_by"] == {
        "2": [
            "reverse_permit_timeout",
            "reverse_text_vs_original",
            "reverse_ok_ge_1800ms",
        ],
        "4": ["forward_worker_timeout"],
    }
    run = out["cells"]["reverse"]["2"]
    assert run["all"]["max_ns"] == 850 * MS
    assert run["all"]["text_vs_original"] == 0
    assert run["filler"]["ge_1800ms"] == 2
    assert run["filler"]["ok_ge_1800ms"] == 1
    assert run["filler"]["ok"] == 2
    assert run["by_slot"]["0"]["ok_ge_1800ms"] == 1
    assert run["by_slot"]["1"]["text_vs_original"] == 1
    assert run["by_slot"]["2"]["permit_timeout"] == 1


def test_missing_worker_times_are_not_zero_and_timeouts_remain_in_quantiles(sample):
    events, rows = sample
    for i, r in enumerate(rows["forward", 4]):
        if i % 4 == 3:
            timeout(r)
        if i == 2:
            timeout(r, "worker_timeout")
    out = summarize(events, ledgers(rows))
    run = out["cells"]["forward"]["4"]
    slot = run["by_slot"]["3"]
    assert slot["worker_p95_ms"] is None
    assert slot["ok"] == slot["text_vs_original"] == slot["ok_ge_1800ms"] == 0
    assert slot["permit_timeout"] == 33
    assert run["all"]["ok"] == 96
    assert run["all"]["p50_ns"] == 500 * MS
    assert run["all"]["p95_ns"] == run["all"]["p99_ns"] == 1801 * MS
    assert out["blocked_by"]["4"] == [
        "forward_permit_timeout",
        "forward_worker_timeout",
        "forward_p95_ns_insufficient_gain",
        "forward_p99_ns_regression",
    ]


@pytest.mark.parametrize(
    "slow,ns,block",
    [
        (1, 1800 * MS - 1, []),
        (1, 1800 * MS, ["ok_ge_1800ms"]),
        (2, 1000 * MS, []),
        (2, 1000 * MS + 1, ["p99_ns_regression"]),
        (6, 850 * MS + 1, []),
        (7, 850 * MS + 1, ["p95_ns_insufficient_gain"]),
    ],
)
def test_vt2_limits_use_clips_not_groups_or_repeats(sample, slow, ns, block):
    events, rows = sample
    for row in rows["reverse", 2][3 : 3 + slow]:
        row["elapsed_ns"] = ns
    out = summarize(events, ledgers(rows))
    assert out["blocked_by"] == {"2": ["reverse_" + b for b in block], "4": []}


def test_four_losses_and_baseline_timeouts_enter_the_same_p95_gate(sample):
    events, rows = sample
    # Four SF2 cases and three others move rank 123. Measuring just 125
    # clips or only successful resolutions would instead block 2 threads.
    for i in (21, 22, 23, 41, 42, 43, 47):
        timeout(rows["forward", 1][i])
    for row in rows["forward", 2]:
        row["elapsed_ns"] = 1400 * MS
    out = summarize(events, ledgers(rows))
    one = out["cells"]["forward"]["1"]
    assert one["other"]["p95_ns"] == 1000 * MS
    assert one["sf2_losses"]["permit_timeout"] == 4
    assert one["all"]["p95_ns"] == 1801 * MS
    assert not out["blocked_by"]["2"]


def test_filler_cannot_shift_the_gate_and_zero_worker_ms_is_measured(sample):
    events, rows = sample
    # Including copies would miss the p95 gain and regress p99.
    for r in rows["forward", 2][-3:]:
        r.update(worker_ms=0, elapsed_ns=1799 * MS)
    for r in rows["forward", 2][:4]:
        r["elapsed_ns"] = 850 * MS + 1
    out = summarize(events, ledgers(rows))
    run = out["cells"]["forward"]["2"]
    assert run["all"]["p95_ns"] == 850 * MS
    assert run["all"]["p99_ns"] == 850 * MS + 1
    assert run["filler"]["worker_p95_ms"] == 0
    assert not out["blocked_by"]["2"]


def test_exact_success_text_checked_per_clip_even_if_swapped_within_wave(sample):
    events, rows = sample
    a, b = rows["forward", 2][:2]
    a["text"], b["text"] = b["text"], a["text"]
    out = summarize(events, ledgers(rows))
    assert out["cells"]["forward"]["2"]["all"]["text_vs_original"] == 2
    assert out["blocked_by"]["2"] == ["forward_text_vs_original"]


def rejected(events, data):
    with pytest.raises(Invalid, match="^verifier_bursts$"):
        summarize(events, data)


@pytest.mark.parametrize(
    "edit",
    [
        dict(id=CANARY),
        dict(start=0),
        dict(end=2560.0),
        dict(clip=True),
        dict(threads=True),
        dict(reverse=0),
        dict(filler=0),
        dict(filler=True),
        dict(slot=False),
        dict(slot=1),
        dict(batch=0.0),
        dict(batch=33),
        dict(extra=CANARY),
        dict(outcome="timeout"),
        dict(outcome="worker_timeout", worker_ms=None),
        dict(outcome="permit_timeout", text=""),
        *(dict(worker_ms=v) for v in (None, False, -1, 0.5, 1001)),
        dict(worker_ms=2**32, elapsed_ns=2**64 - 1),
        *(dict(text=v) for v in ("", " \t", 0, None)),
        *(dict(elapsed_ns=v) for v in (0, True, 1.5, -1, 2**64)),
    ],
)
def test_exact_clip_slot_worker_and_result_shapes(sample, edit):
    events, rows = sample
    rows["forward", 1][0].update(edit)
    rejected(events, ledgers(rows))


@pytest.mark.parametrize(
    "fault",
    [
        "inventory",
        "grid",
        "extra",
        "bool",
        "missing",
        "duplicate",
        "no_field",
        "swapped",
        "padding_first",
        "unreversed",
        "truncated",
        "duplicate_json",
        "not_bytes",
        "bad_utf8",
        "bad_unicode",
        "constant",
    ],
)
def test_wire_and_permutations_cannot_reassign_work(sample, fault):
    events, rows = sample
    key = ("reverse", 4)
    batch = rows[key]
    if fault == "inventory":
        events.pop()
    elif fault == "missing":
        batch.pop()
    elif fault == "duplicate":
        batch.append(batch[-1])
    elif fault == "no_field":
        del batch[-1]["outcome"]
    elif fault == "swapped":
        a, b = batch[:2]
        batch[0], batch[1] = dict(b, slot=0), dict(a, slot=1)
    elif fault == "padding_first":
        batch[3]["filler"] = True
    elif fault == "unreversed":
        batch[:] = [dict(r, reverse=True) for r in rows["forward", 4]]
    data = ledgers(rows)
    if fault == "grid":
        data.pop(key)
    elif fault == "extra":
        data["reverse", 3] = data[key]
    elif fault == "bool":
        data["reverse", True] = data.pop(("reverse", 1))
    elif fault == "truncated":
        data[key] = data[key][:-1]
    elif fault == "duplicate_json":
        data[key] = data[key].replace(b"{", b'{"filler":true,', 1)
    elif fault == "not_bytes":
        data[key] = bytearray(data[key])
    elif fault == "bad_utf8":
        data[key] = b"\xff" + data[key]
    elif fault == "bad_unicode":
        data[key] = data[key].replace(CANARY.encode(), b"\\ud800", 1)
    elif fault == "constant":
        data[key] = data[key].replace(b'"slot": 0', b'"slot": NaN', 1)
    rejected(events, data)
