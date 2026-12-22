"""WK314. Invented clocks, synthetic phrase table and integer ramps only."""

from collections import Counter
from dataclasses import replace
from hashlib import sha256
import io
import wave

import numpy as np
import pytest

import closing_ceiling as cc
from experiment import Invalid
import lost_pulses as lab
from test_bridge_admission import manifest


F = 1280


def _closed(r, outcome, start=9, close=55):
    submitted = None if outcome in ("cancelled", "occupied") else close + 24
    return replace(
        r,
        outcome=outcome,
        window=cc.Window(start, close, submitted),
        lag=(close - 54) * F,
        output_lag=None if submitted is None else (submitted - 54) * F,
    )


@pytest.fixture
def grid(tmp_path, monkeypatch):
    # Both split order and reference/variant separation matter. The clocks and
    # choice of which slots to publish are unrelated to any historical run.
    items, cases = [], {}
    ref = Counter(f01=6, f02=2, f03=6, f07=5, f08=6)
    for split, counts in (
        ("tune", (7, 9, 3, 34, 11)),
        ("guard", (0, 0, 45, 0, 120)),
        ("holdout", (9, 7, 12, 54, 49)),
    ):
        extra = dict(zip(("action", "query", "control"), counts[:3], strict=True))
        normal = dict(variant=counts[3], control=counts[4])
        cases[split] = {c["id"]: c for c in manifest(split)}
        for key, case in cases[split].items():
            kind = (
                "action"
                if case["action"]
                else "query"
                if case["request"]
                else "control"
            )
            label = lab.journey._annotation(case)
            group = label["cohort"]
            goal = label["goal"] if group == "reference" else None
            if goal:
                # Eight f10 and the remaining three f07 stay unpublished.
                origin = (
                    "new"
                    if ref[goal] > 0
                    else "unpublished"
                    if goal in ("f07", "f10")
                    else "ordinary"
                )
                ref[goal] -= 1
            elif extra[kind]:
                extra[kind] -= 1
                origin = "new"
            elif normal[group]:
                normal[group] -= 1
                origin = "ordinary"
            else:
                origin = "unpublished"
            row = cc.Sample(
                split,
                key,
                case["sha256"],
                kind,
                origin,
                goal,
                bool(goal and origin != "ordinary"),
                cc.Window(None, None, None),
                None,
                None,
                "no_start",
                (),
            )
            items.append(_closed(row, "timely") if origin == "new" else row)

    ordinary = next(
        i
        for i, r in enumerate(items)
        if r.cohort == "control" and r.origin == "ordinary"
    )
    free = [
        i
        for i, r in enumerate(items)
        if r.cohort == "control" and r.origin == "unpublished"
    ]
    items[ordinary] = _closed(items[ordinary], "occupied", start=1, close=60)
    items[free[0]] = _closed(items[free[0]], "cancelled", start=12, close=96)
    items[free[1]] = _closed(items[free[1]], "unpublished")
    items[free[2]] = replace(
        items[free[2]], window=cc.Window(96, None, None), outcome="no_close"
    )
    data = np.arange(96 * F, dtype="<i2")
    data[8 * F : 8 * F + 5] = [-32768, -1, 0, 1, 32767]
    raw = data.tobytes()
    monkeypatch.setattr(lab.capture, "bank", lambda p: (cases[p.name], {}))
    monkeypatch.setattr(lab.evidence, "pcm", lambda root, split, key, digest: raw)
    return tmp_path.resolve(), items, cases, raw


def test_all_closures_in_clock_order_no_padding_or_credit_for_cancelled(
    grid, monkeypatch
):
    root, items, cases, raw = grid
    original = items.copy()
    calls = []
    unique = lab.evidence.unique

    def check(*args):
        calls.append(args[1:])
        unique(*args)

    monkeypatch.setattr(lab.evidence, "unique", check)
    rows, pcm = lab.inventory(root, items)
    assert items == original and len(rows) == 1204
    assert calls == [(8 * F, 55 * F)] * 117
    assert sum(r["eligible"] for r in rows) == 25
    assert sum(r["eligible"] and r["goal"] == "f02" for r in rows) == 2
    assert Counter(r["origin"] for r in rows if r["cohort"] == "control") == dict(
        ordinary=180, new=60, unpublished=742
    )
    assert Counter(r["outcome"] for r in rows if r["clip"]) == dict(
        timely=117, occupied=1, cancelled=1, unpublished=1
    )
    source = np.frombuffer(raw, "<i2").astype("<f8") / 32768
    expected = {}
    spans = dict(
        timely=(8, 55), occupied=(0, 60), cancelled=(11, 96), unpublished=(8, 55)
    )
    for r, entry in zip(items, rows, strict=True):
        start = end = clip = None
        if r.outcome in spans:
            a, b = spans[r.outcome]
            start, end = a * F, b * F
            value = source[start:end].astype("<f4").tobytes()
            clip = sha256(value).hexdigest()
            expected[clip] = value
        assert entry == dict(
            key=r.key,
            split=r.split,
            cohort=r.cohort,
            origin=r.origin,
            goal=r.goal,
            missed=r.missed,
            eligible=r.eligible,
            outcome=r.outcome,
            reference=cases[r.split][r.key]["text"],
            wave=r.digest,
            start=start,
            end=end,
            clip=clip,
        )
    assert list(pcm) == list(expected) and len(pcm) == 3
    for key, x in pcm.items():
        assert x.dtype.str == "<f4" and x.ndim == 1 and x.flags.c_contiguous
        assert x.tobytes() == expected[key]
        with pytest.raises(ValueError):
            x.setflags(write=True)


@pytest.mark.parametrize(
    ("problem", "code"),
    [
        ("short", "wk314p_count"),
        ("duplicate", "wk300_population"),
        ("reversed", "wk314p_identity"),
        ("goal", "wk314p_identity"),
        ("wave", "wk314p_identity"),
        ("blank", "wk314p_identity"),
        ("issue", "wk314p_attribution"),
        ("cohort", "wk314p_identity"),
        ("off_grid", "wk314p_marks"),
        ("clock", "wk300_clock"),
        ("boolean", "wk300s_clock"),
        ("wait", "wk300s_timing"),
        ("start", "wk314p_alignment"),
        ("end", "wk314p_alignment"),
        ("lag", "wk314p_alignment"),
        ("partial", "wk314p_coverage"),
        ("control", "wk314p_coverage"),
        ("missing_row", "wk314p_input"),
    ],
)
def test_manifest_geometry_and_population_are_bound(grid, problem, code):
    root, items, cases, _ = grid
    r = items[0]
    case = cases[r.split][r.key]
    assert r.goal == "f01" and r.eligible
    if problem == "short":
        items.pop()
    elif problem == "duplicate":
        items[1] = r
    elif problem == "reversed":
        items[0], items[1] = items[1], r
    elif problem == "goal":
        items[0] = replace(r, goal="f03")
    elif problem == "wave":
        case["sha256"] = "a" * 64
    elif problem == "blank":
        case["text"] = " "
    elif problem == "issue":
        items[0] = replace(r, issues=("multiple",))
    elif problem == "cohort":
        i = next(
            i for i, x in enumerate(items) if x.goal is None and x.cohort == "action"
        )
        items[i] = replace(items[i], cohort="query")
    elif problem == "off_grid":
        case["samples"] += 1
    elif problem == "clock":
        items[0] = _closed(r, "timely", close=73)
    elif problem == "boolean":
        items[0] = _closed(r, "timely", start=True)
    elif problem == "wait":
        items[0] = replace(r, window=replace(r.window, submitted=78))
    elif problem == "start":
        case["onset"] = 8 * F - 1
    elif problem == "end":
        case["end"] += 1
    elif problem == "lag":
        items[0] = replace(r, lag=F + 1, output_lag=25 * F + 1)
    elif problem == "partial":
        items[0] = _closed(r, "missing_end", close=53)
    elif problem == "control":
        i = next(
            i
            for i, x in enumerate(items)
            if x.cohort == "control" and x.origin == "new"
        )
        items[i] = replace(items[i], cohort="action")
    elif problem == "missing_row":
        cases["holdout"].popitem()
    with pytest.raises(Invalid, match=code):
        lab.inventory(root, items)


@pytest.mark.parametrize(
    ("fault", "code"),
    [
        ("ambiguous", "wk300_ambiguous_pcm"),
        ("truncated", "wk314p_wave"),
        ("alias", "wk314p_pcm"),
        ("opaque", "wk314p_input"),
    ],
)
def test_wave_and_hash_substitution_fail_closed(grid, monkeypatch, fault, code):
    root, items, _, raw = grid

    def corrupt(*args):
        if fault == "opaque":
            raise ValueError("sensitive")
        return bytes(len(raw)) if fault == "ambiguous" else raw[2:]

    if fault == "alias":
        monkeypatch.setattr(lab, "sha", lambda data: "a" * 64)
    else:
        monkeypatch.setattr(lab.evidence, "pcm", corrupt)
    with pytest.raises(Invalid, match=code) as exc:
        lab.inventory(root, items)
    assert "sensitive" not in str(exc.value)


def test_partial_and_late_extras_are_preserved_without_inventing_eligibility(grid):
    root, items, cases, _ = grid
    indices = [i for i, r in enumerate(items) if r.origin == "new" and r.goal is None]
    variants = [
        ("missing_start", 11, 55),
        ("missing_end", 10, 53),
        ("timely", 10, 54),
        ("timely", 10, 72),
        ("late", 10, 72),
    ]
    indices = indices[: len(variants)]
    for i, (reason, start, end) in zip(indices, variants, strict=True):
        row = _closed(items[i], reason, start, end)
        if end == 72:
            # 1,600 ms after the end is timely. One more sample is late.
            lag = 20 * F + int(reason == "late")
            cases[row.split][row.key]["end"] = end * F - lag
            row = replace(row, lag=lag, output_lag=lag + 24 * F)
        items[i] = row
    rows, _ = lab.inventory(root, items)
    for i, (reason, start, end) in zip(indices, variants, strict=True):
        row = rows[i]
        assert (row["outcome"], row["start"], row["end"]) == (
            reason,
            (start - 1) * F,
            end * F,
        )
        assert row["clip"] and not row["eligible"]


def test_real_wave_pin_and_repeated_samples_without_publication(tmp_path):
    root = tmp_path.resolve()
    (root / "guard").mkdir()
    key = "guard-0-000-0"
    path = root / "guard" / (key + ".wav")
    pcm = (-235).to_bytes(2, "little", signed=True) * (60 * F)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setparams((1, 2, 16000, 0, "NONE", "NONE"))
        w.writeframes(pcm)
    path.write_bytes(buf.getvalue())
    r = cc.Sample(
        "guard",
        key,
        sha256(buf.getvalue()).hexdigest(),
        "control",
        "unpublished",
        None,
        False,
        cc.Window(9, 55, None),
        F,
        None,
        "cancelled",
        (),
    )
    bank = {}
    case = dict(samples=60 * F, end=54 * F)
    a, b, pin = lab._pulse(root, r, case, bank)
    assert (a, b) == (8 * F, 55 * F)
    assert np.all(bank[pin] == -235 / 32768)
    path.write_bytes(buf.getvalue()[:-2])
    with pytest.raises(Invalid, match="identity"):
        lab._pulse(root, r, case, bank)
