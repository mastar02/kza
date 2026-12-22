"""WK314-O. Invented S16 ramps and full synthetic slot identities, no ASR."""

from dataclasses import replace
import json

import numpy as np
import pytest

from experiment import Invalid
from fresh_bank import to_wave
from hybrid_run import sha
import lost_overlap as lab
import test_lost_pulses as pulses

grid = pulses.grid
F = 1280


def _wave(raw):
    return np.frombuffer(
        (np.frombuffer(raw, "<i2").astype("<f4") / 32768).tobytes(), "<f4"
    )


def _projection(grid):
    root, items, cases, raw = grid
    # Deliberately all ids have identical signals and per-span hashes.
    digest = sha(to_wave(raw))
    for rows in cases.values():
        for case in rows.values():
            case["sha256"] = digest
    items = [replace(row, digest=digest) for row in items]
    # This closed P12 interval coincides with a Silero interval left open at EOF.
    i = next(i for i, item in enumerate(items) if item.outcome == "cancelled")
    items[i] = pulses._closed(items[i], "cancelled", start=17, close=96)
    entries, pcm = pulses.lab.inventory(root, items)
    rows = {r["key"]: r for r in entries}
    x = _wave(raw)
    key = sha(x)
    slots, signals, layout = [], {}, []
    for split in ("tune", "holdout", "guard"):
        for k, case in cases[split].items():
            entry = rows[k]
            case = case | pulses.lab.journey._annotation(case)
            slots.append((case, x, case))
            row = dict(slot=len(layout), key=key, native=None, short=None, pause=None)
            a, b = entry["start"], entry["end"]
            if entry["origin"] == "new":
                if entry["goal"]:
                    row["native"] = lab.wt.fresh._put(
                        signals, x, (a, b, None), native=True
                    )
                    row["pause"] = lab.wt.fresh._put(signals, x, (a, b, True))
                elif entry["cohort"] != "control":
                    row["short"] = lab.wt.fresh._put(signals, x, (a, b, True))
                else:
                    row["native"] = lab.wt.fresh._put(
                        signals, x, (a + F, b + F, None), native=True
                    )
            elif entry["outcome"] == "occupied":
                row["native"] = lab.wt.fresh._put(signals, x, (a, b, None), native=True)
            elif entry["outcome"] == "cancelled":
                row["pause"] = lab.wt.fresh._put(signals, x, (a, b, False))
            elif entry["clip"] is None:
                # No WK300 closure. A catalog view cannot create one.
                row["pause"] = lab.wt.fresh._put(signals, x, (8 * F, 55 * F, True))
            layout.append(row)
    return (root, entries, pcm), (slots, signals, layout, {})


def test_complete_join_reorders_splits_and_never_pools_matching_bytes(
    grid, monkeypatch
):
    args, catalog = _projection(grid)
    calls = []

    def load(*args):
        calls.append(args)
        return catalog

    monkeypatch.setattr(lab.wt, "load", load)
    report = lab.report(*args)
    assert calls == [
        (
            args[0],
            "ba1",
            "9b34829479ed2dd578fb62b6e62a306b828ba837607fbce38ea1141997e32365",
        )
    ]
    assert args[1][348]["split"] == "guard" and catalog[0][348][0]["split"] == "holdout"
    assert len(args[2]) == 3
    assert report["cases"] == 1204 and report["without_close"] == 1084
    assert report["synthetic_only"] and not report["receipts_checked"]
    assert (
        not report["independent_validation"]
        and not report["production_authorized_by_report"]
    )
    groups = report["groups"]
    assert groups["all"] == dict(
        n=120, native=26, short=32, pause=26, union=59, uncovered=61
    )
    assert groups["new"] == dict(
        n=117, native=25, short=32, pause=25, union=57, uncovered=60
    )
    for name, n in (("references", 25), ("f02", 2)):
        assert groups[name] == dict(
            n=n, native=n, short=0, pause=n, union=n, uncovered=0
        )
    assert groups["variants"] == dict(
        n=32, native=0, short=32, pause=0, union=32, uncovered=0
    )
    assert groups["controls"] == dict(
        n=60, native=0, short=0, pause=0, union=0, uncovered=60
    )
    assert groups["remaining"] == dict(
        n=3, native=1, short=0, pause=1, union=2, uncovered=1
    )
    for state in ("cancelled", "occupied", "unpublished"):
        assert groups[state] == groups[state + "_controls"]
        assert groups[state]["n"] == 1
    assert (
        groups["cancelled"]["pause"]
        == groups["occupied"]["native"]
        == groups["unpublished"]["uncovered"]
        == 1
    )
    assert all(c["union"] + c["uncovered"] == c["n"] for c in groups.values())
    raw = json.dumps(report, allow_nan=False)
    for field in ("reference", "wave", "clip", "key"):
        assert args[1][0][field] not in raw


def test_same_signal_at_different_positions_is_not_a_match():
    x = _wave(bytes(2 * F * 96))
    signals = {}
    view = lab.wt.fresh._put(signals, x, (F, 25 * F, True))
    pulse = dict(start=0, end=24 * F, clip=view["key"])
    row = dict(native=None, short=view, pause=None)
    lab._views(x, row, signals, set())
    assert lab._matches(pulse, x, row, signals) == []


def test_native_half_frame_does_not_match_the_pulse():
    x = _wave(bytes(2 * F * 96))
    signals = {}
    end = 2 * F + 80000
    row = dict(
        native=lab.wt.fresh._put(signals, x, (F, end, None), native=True),
        short=None,
        pause=None,
    )
    lab._views(x, row, signals, set())
    pin = sha(x[F : end - 640])
    assert (
        lab._matches(
            dict(start=F, end=end - 640, clip=pin), x, row, {pin: x[F : end - 640]}
        )
        == []
    )


@pytest.mark.parametrize(
    "fault,code",
    [
        ("missing", "grid"),
        ("slot", "slot"),
        ("duplicate", "slot"),
        ("order", "order"),
        ("entry", "identity"),
        ("origin", "identity"),
        ("goal", "identity"),
        ("cohort", "identity"),
        ("wave", "identity"),
        ("text", "identity"),
        ("hash", "wave"),
        ("writable", "wave"),
        ("signed_zero", "samples"),
        ("outside", "samples"),
        ("view", "view"),
        ("lost_view", "view"),
        ("end", "pulse"),
        ("shift", "pulse"),
        ("absent", "absent"),
        ("changed_pcm", "pulse"),
        ("missing_pcm", "pulse"),
        ("extra_pcm", "inventory"),
        ("late_error", "identity"),
    ],
)
def test_reject_wrong_join_even_on_shared_waveforms(grid, monkeypatch, fault, code):
    args, catalog = _projection(grid)
    _, entries, pcm = args
    slots, signals, layout, _ = catalog
    monkeypatch.setattr(lab.wt, "load", lambda *_: catalog)
    entry = entries[0]
    case, x, marks = slots[0]
    row = layout[0]
    assert entry["origin"] == "new" and entry["goal"] == "f01"
    if fault == "missing":
        entries.pop()
    elif fault == "slot":
        layout[-1]["slot"] = 0
    elif fault == "duplicate":
        slots[-1] = slots[0]
    elif fault == "order":
        slots[348], slots[628] = slots[628], slots[348]
    elif fault == "entry":
        entries[0], entries[1] = entries[1], entries[0]
    elif fault == "origin":
        entry["origin"] = "ordinary"
    elif fault == "goal":
        entry["goal"] = "f02"
    elif fault == "cohort":
        entry["cohort"] = "query"
    elif fault == "wave":
        entry["wave"] = sha(x)
    elif fault == "text":
        entry["reference"] += "!"
    elif fault == "hash":
        row["key"] = entry["wave"]
    elif fault == "writable":
        slots[0] = (case, x.copy(), marks)
    elif fault in ("signed_zero", "outside"):
        # Same pulse bytes. Reseal the entire float waveform but not the WAV.
        y = x.copy()
        y[0] = -0.0 if fault == "signed_zero" else 0.5
        y.setflags(write=False)
        row["key"] = sha(y)
        slots[0] = (case, y, marks)
    elif fault == "view":
        row["native"]["key"] = "0" * 64
    elif fault == "lost_view":
        del signals[row["pause"]["key"]]
    elif fault == "end":
        entry["end"] -= 640
    elif fault == "shift":
        entry["start"] += F
        entry["end"] += F
    elif fault == "absent":
        entry.update(start=None, end=None, clip=None)
    elif fault == "changed_pcm":
        y = pcm[entry["clip"]].copy()
        y[2] = -0.0
        y.setflags(write=False)
        entry["clip"] = sha(y)
        pcm[entry["clip"]] = y
    elif fault == "missing_pcm":
        del pcm[entry["clip"]]
    elif fault == "extra_pcm":
        pcm[sha(x)] = x
    elif fault == "late_error":
        entries[-1]["eligible"] = 0
    with pytest.raises(Invalid, match=f"^wk314o_{code}$"):
        lab.report(*args)
