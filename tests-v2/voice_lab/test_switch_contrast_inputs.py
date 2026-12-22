"""Synthetic GR5 calendar with no PCM, devices, ASR models or saved readings."""

from collections import Counter
from dataclasses import replace

import pytest

import addressed_bank
from experiment import Invalid
import granite_inputs as gr
from hybrid_run import encode, sha
from switch_contrast_inputs import rows
from test_addressed_words import _case, _stream
from test_bridge_proof import S

ARMS = ("current", "observe", "veto")
FIELDS = set(
    "category item text target literal detected slot turbo complete cut".split()
)


@pytest.fixture(scope="module")
def synthetic():
    cases = {c["id"]: _case(c) for c in addressed_bank.grid()}
    keys = list(cases)
    runs, tables, slots = {}, {}, {}
    for arm, count in zip(ARMS, (260, 520, 4), strict=True):
        # Shared first reads, deliberately different padded rereads.
        choices = dict.fromkeys(keys[:count], ("", f"PADDED {arm}"))
        choices[keys[0]] = "Nexa", "PADDED"
        events, reads = _stream(cases, choices)
        events[keys[count]]["detected"] = 2
        for i, row in enumerate(reads):
            clip = events[row["id"]]["clips"][0]
            start = 8 * S
            if i == 2 and arm == "current":
                start = 36 * S
                row["reads"][0]["text"] = "otro recorte"
            if i == 3 and arm == "veto":
                row["leading_speech_cut"] = clip["leading_speech_cut"] = True
            # 276 intervals of 43 frames and 245 of 42, including the
            # shifted first publication of the third wave in current.
            row["samples"] = (43 if i < 275 else 42) * S
            clip.update(start=start, end=start + row["samples"])
        runs[arm], tables[arm], slots[arm] = events, reads, {}
    catalog = {}
    for key in keys:
        for arm in ARMS:
            if clips := runs[arm][key]["clips"]:
                span = key, clips[0]["start"], clips[0]["end"]
                slots[arm][key] = catalog.setdefault(span, len(catalog))
    assert len(catalog) == 521 and sum(b - a for _, a, b in catalog) == 22158 * S
    hashes = [sha(encode(span)) for span in catalog]
    pin = sha(encode([[*span, hashes[i]] for span, i in catalog.items()]))
    return gr.Bank((cases, runs, tables), [], hashes, slots, []), pin


@pytest.fixture
def bank(synthetic, monkeypatch):
    bank, pin = synthetic
    monkeypatch.setattr(gr, "INTERVALS", pin)
    return bank


def test_exact_projection_includes_every_case_once_per_arm(bank):
    cases, _, _ = bank.batch
    result = rows(bank)
    assert tuple(result) == ARMS and b"PADDED" not in encode(result)
    for arm, count in zip(ARMS, (260, 520, 4), strict=True):
        series = result[arm]
        assert len(series) == 1152
        assert Counter(r["category"] for r in series) == dict.fromkeys(
            addressed_bank.CATEGORIES, 192
        )
        assert sum(r["detected"] for r in series) == count + 1
        assert sum(r["literal"] is not None for r in series) == 64
        assert sum(r["target"] is not None for r in series) == 128
        assert series[count]["detected"] and not series[count + 1]["detected"]
        for r, (key, c) in zip(series, cases.items(), strict=True):
            assert r.keys() == FIELDS
            assert (r["item"], r["category"], r["text"]) == (
                c["item"],
                c["category"],
                c["text"],
            )
            goal = ("off",) * 4 + ("on", "on", "room_off", "room_on")
            expected = goal[c["item"]] if c["item"] < 8 else None
            assert r["target"] == expected
            assert r["literal"] == (expected if c["item"] in (0, 4, 6, 7) else None)
            assert all(type(r[f]) is bool for f in ("detected", "complete", "cut"))
            assert r["slot"] == bank.slots[arm].get(key)
            if r["slot"] is None:
                assert r["turbo"] is None and not r["cut"] and not r["complete"]
            else:
                assert type(r["turbo"]) is str and type(r["slot"]) is int


def test_first_read_and_coverage_follow_the_interval_but_cut_stays_per_arm(bank):
    a, b, c = rows(bank).values()
    assert a[0]["slot"] == 0 and a[0]["turbo"] == "Nexa"
    assert c[1]["slot"] == 1 and c[1]["turbo"] == ""
    assert (a[2]["slot"], a[2]["turbo"], a[2]["complete"]) == (2, "otro recorte", False)
    assert (b[2]["slot"], b[2]["turbo"], b[2]["complete"]) == (3, "", True)
    assert b[2] == c[2]
    assert a[3] == b[3] and not b[3]["cut"] and b[3]["complete"]
    assert c[3] == dict(b[3], cut=True)
    assert b[519]["slot"] == 520 and b[519]["complete"]


@pytest.mark.parametrize(
    "fault",
    [
        "wrong_bank",
        "missing_case",
        "item_bool",
        "reference_nul",
        "table_order",
        "arm_order",
        "missing_slot",
        "extra_slot",
        "wrong_order",
        "alias",
        "bool_slot",
        "first_conflict",
        "turbo_nul",
        "bad_cut",
        "detected_bool",
        "half_frame",
        "wrong_frame_total",
        "shift",
        "wrong_count",
        "keys_order",
        "duplicate_key",
        "wrong_pin",
    ],
)
def test_invalid_grid_is_opaque(bank, monkeypatch, fault):
    cases, runs, tables = bank.batch
    key = list(cases)[2]
    slots = bank.slots["current"]
    clip = runs["current"][key]["clips"][0]
    row = tables["current"][2]
    if fault == "wrong_bank":
        bank = None
    elif fault == "missing_case":
        bank = replace(bank, batch=(dict(list(cases.items())[1:]), runs, tables))
    elif fault == "item_bool":
        monkeypatch.setitem(next(iter(cases.values())), "item", False)
    elif fault == "reference_nul":
        monkeypatch.setitem(cases[key], "text", cases[key]["text"] + "\0")
    elif fault == "table_order":
        tables = tables | {"veto": list(reversed(tables["veto"]))}
        bank = replace(bank, batch=(cases, runs, tables))
    elif fault == "arm_order":
        bank = replace(bank, batch=(cases, dict(reversed(runs.items())), tables))
    elif fault == "missing_slot":
        bank = replace(
            bank, slots=bank.slots | {"current": dict(list(slots.items())[1:])}
        )
    elif fault == "extra_slot":
        monkeypatch.setitem(slots, list(cases)[-1], 520)
    elif fault == "wrong_order":
        bank = replace(
            bank, slots=bank.slots | {"current": dict(reversed(slots.items()))}
        )
    elif fault == "alias":
        monkeypatch.setitem(slots, key, bank.slots["observe"][key])
    elif fault == "bool_slot":
        monkeypatch.setitem(slots, next(iter(cases)), False)
    elif fault == "first_conflict":
        monkeypatch.setitem(tables["veto"][0]["reads"][0], "text", "CONFLICT")
    elif fault == "turbo_nul":
        monkeypatch.setitem(row["reads"][0], "text", "PRIVATE\0")
    elif fault == "bad_cut":
        for rec in (clip, row):
            monkeypatch.setitem(rec, "leading_speech_cut", 0)
    elif fault == "detected_bool":
        monkeypatch.setitem(runs["current"][key], "detected", True)
    elif fault in ("half_frame", "wrong_frame_total"):
        loss = S // 2 if fault == "half_frame" else S
        monkeypatch.setitem(clip, "end", clip["end"] - loss)
        monkeypatch.setitem(row, "samples", row["samples"] - loss)
    elif fault == "shift":
        for field in ("start", "end"):
            monkeypatch.setitem(clip, field, clip[field] + S)
    elif fault == "wrong_count":
        bank = replace(bank, keys=bank.keys[:-1])
    elif fault == "keys_order":
        bank = replace(bank, keys=list(reversed(bank.keys)))
    elif fault == "duplicate_key":
        bank = replace(bank, keys=bank.keys[:-1] + bank.keys[:1])
    elif fault == "wrong_pin":
        monkeypatch.setattr(gr, "INTERVALS", "0" * 64)
    # Even a matching fixture seal cannot waive frame geometry or uniqueness.
    if fault in ("half_frame", "wrong_frame_total", "duplicate_key"):
        schedule = [None] * 521
        for arm, positions in bank.slots.items():
            for case, index in positions.items():
                pub = runs[arm][case]["clips"][0]
                schedule[index] = [case, pub["start"], pub["end"], bank.keys[index]]
        monkeypatch.setattr(gr, "INTERVALS", sha(encode(schedule)))
    with pytest.raises(Invalid, match="^wk356_inputs$") as err:
        rows(bank)
    assert err.value.__cause__ is err.value.__context__ is None
