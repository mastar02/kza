"""WT277-A. Invented S16 ramps, no archived files or ASR sessions."""

from collections import OrderedDict
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from experiment import Invalid
from hybrid_run import encode, sha
import native_reviewers as lab
from test_boundary_trace import _manifest
from test_whisper_edges_inputs import _wave

F = 1280
CAT = lab.ct2_outcome.catalog
NAMES = ("rnnte", "ctces", "q17", "nano", "cohere")
PINS = {name: sha(name.encode()) for name in NAMES}
SECRET = "contenido de prueba único"
ROOT = Path("unused")


def _bank(monkeypatch, *, complete=False):
    # Same, shifted, FT59 only, WT102 only, neither, twice the same key,
    # then a repeated signal where different offsets have identical bytes.
    slots, layout, cases, ledger, pcm = [], [], {}, {}, {}
    old_keys = {}
    scorer = lab.ct2_outcome.transfer_score
    rows = [c for name in ("tune", "holdout", "guard") for c in _manifest(name)]
    if not complete:
        rows = rows[:8]
        monkeypatch.setitem(CAT.ft97.COUNTS, "ba1", len(rows))
        monkeypatch.setattr(scorer, "_cases", lambda *_: None)
    silent = np.frombuffer(bytes(4 * F), dtype="<f4")
    repeat = np.frombuffer(bytes(4 * F * 28), dtype="<f4")
    for i, case in enumerate(rows):
        if i < 7:
            wave = _wave(64 * (5 if i == 6 else i))
        else:
            wave = repeat if i < 314 else silent
        digest = sha(CAT.ft97.to_wave((wave * 32768).astype("<i2").tobytes()))
        case.update(
            scorer.fj._annotation(case),
            samples=wave.size,
            onset=0,
            end=wave.size,
            sha256=digest,
        )
        key = case["id"]
        cases[key] = case.copy()
        slots.append((case, wave, case))
        row = dict(slot=i, key=sha(wave), native=None, short=None, pause=None)
        layout.append(row)
        ledger[key] = None
        if i >= 314:
            continue
        if i not in (3, 4):
            digest = sha(wave[: 14 * F])
            old_keys[digest] = None
            ledger[key] = dict(
                begin=0,
                end=14 * F,
                key=digest,
                kind=1,
                complete=False,
                leading_cut=False,
                ambiguous=False,
            )
        if i not in (2, 4):
            start = {1: F, 7: 14 * F}.get(i, 0)
            row["native"] = CAT.fresh._put(
                pcm, wave, (start, start + 14 * F, None), native=True
            )
        if i in (1, 2):
            # The old bytes still exist in a non-native WT102 column.
            row["pause"] = CAT.fresh._put(pcm, wave, (0, 14 * F, True))

    if complete:
        info = scorer.fj._matrix(cases.values())[1]
        monkeypatch.setattr(scorer.journey, "MATRIX", info["matrix_sha256"])
    monkeypatch.setattr(lab.replay, "LEDGER", sha(encode(ledger)))
    source = {}
    for name in ("turbo", *NAMES):
        column = {
            k: dict(text=SECRET, status="ok", tokens=5 if name == "q17" else None)
            for k in old_keys
        }
        source[name] = (column, column if name == "turbo" else deepcopy(column))
    first = layout[0]["native"]["key"]
    source["q17"][0][first].update(status="truncated", tokens=64)
    source["q17"][1][first].update(text="", status="empty", tokens=1)
    source["nano"][1][first]["text"] += "!"

    def authenticated(root, pins):
        assert root == ROOT and tuple(pins) == NAMES
        if pins != PINS:
            raise Invalid("ft59r_pin")
        return cases, ledger, {}, source

    monkeypatch.setattr(lab.replay, "_load", authenticated)
    return SimpleNamespace(
        args=(ROOT, slots, pcm, layout, dict(reversed(PINS.items()))),
        cases=cases,
        ledger=ledger,
        source=source,
        first=first,
    )


@pytest.fixture
def bank(monkeypatch):
    return _bank(monkeypatch)


def test_ordered_native_only_and_disagreements_are_preserved(bank):
    _, _, _, layout, _ = bank.args
    before = encode([layout, bank.source, bank.ledger])
    readings, summary = lab.load(*bank.args)
    assert tuple(readings) == NAMES and summary["pins"] == PINS
    assert not summary["independent_validation"]
    assert summary["synthetic_only"] and not summary["production_authorized_by_report"]
    assert summary["ledger_sha256"] == lab.replay.LEDGER
    expected = dict(
        slots=8,
        ft59=6,
        native=6,
        both_missing=1,
        ft59_only=1,
        native_only=1,
        different_span=2,
        matched_positions=3,
        shared_key_exclusions=0,
        covered_positions=3,
        native_keys=5,
        covered_keys=2,
    )
    assert {k: summary[k] for k in expected} == expected
    keys = [layout[i]["native"]["key"] for i in (0, 1, 3, 5, 7)]
    for name in NAMES:
        for j, column in enumerate(readings[name]):
            assert list(column) == keys
            for i, key in enumerate(keys):
                if i in (0, 3):
                    original = bank.source[name][j][key]
                    assert column[key] == original and column[key] is not original
                else:
                    assert column[key] is None
        assert summary["reviewers"][name]["divergent"] == int(name in ("q17", "nano"))
    assert summary["reviewers"]["q17"]["forward"] == dict(
        ok=1, empty=0, truncated=1, missing=3
    )
    assert summary["reviewers"]["q17"]["reverse"] == dict(
        ok=1, empty=1, truncated=0, missing=3
    )
    assert encode([layout, bank.source, bank.ledger]) == before
    assert lab.load(*bank.args) == (readings, summary)
    saved = encode(summary)
    assert SECRET.encode() not in saved
    assert not any(k.encode() in saved for k in [*bank.cases, *keys])


def test_no_common_interval_still_reports_the_native_population(bank):
    _, _, pcm, layout, _ = bank.args
    for i in (0, 5, 6):
        pcm.pop(layout[i]["native"]["key"], None)
        layout[i]["native"] = None
    readings, summary = lab.load(*bank.args)
    assert summary["covered_keys"] == summary["matched_positions"] == 0
    assert summary["native_keys"] == 3
    for pair in readings.values():
        for column in pair:
            assert len(column) == 3 and all(v is None for v in column.values())


def test_full_ba1_repeated_key_blocks_even_matching_positions(monkeypatch):
    bank = _bank(monkeypatch, complete=True)
    readings, summary = lab.load(*bank.args)
    assert summary["slots"] == 1204 and summary["ft59"] == 312
    # The 306 extra positions match, but share slot 7's shifted silent key.
    assert summary["matched_positions"] == 309
    assert summary["shared_key_exclusions"] == 306
    assert summary["covered_positions"] == 3
    blocked = bank.args[3][8]["native"]["key"]
    assert all(c[blocked] is None for pair in readings.values() for c in pair)


def test_no_vote_borrowed_from_another_case(monkeypatch, bank):
    k = list(bank.ledger)[6]
    bank.ledger[k] = None
    monkeypatch.setattr(lab.replay, "LEDGER", sha(encode(bank.ledger)))
    readings, summary = lab.load(*bank.args)
    duplicate = bank.args[3][5]["native"]["key"]
    assert summary["shared_key_exclusions"] == 1
    assert summary["covered_positions"] == summary["covered_keys"] == 1
    assert all(c[duplicate] is None for pair in readings.values() for c in pair)


@pytest.mark.parametrize(
    ("fault", "reason"),
    [
        ("missing", "wt277a_pins"),
        ("extra", "wt277a_pins"),
        ("invalid", "ft59i_pins"),
        ("duplicate", "ft59i_pins"),
        ("swap", "ft59r_pin"),
    ],
)
def test_seals(bank, fault, reason):
    pins = bank.args[-1]
    if fault == "missing":
        del pins["nano"]
    elif fault == "extra":
        pins["turbo"] = "1" * 64
    elif fault == "duplicate":
        pins["nano"] = pins["q17"]
    elif fault == "invalid":
        pins["nano"] = "A" * 64
    else:
        pins["q17"], pins["nano"] = pins["nano"], pins["q17"]
    with pytest.raises(Invalid, match=reason):
        lab.load(*bank.args)


@pytest.mark.parametrize(
    ("fault", "reason"),
    [
        ("case", "wt277a_inventory"),
        ("case_order", "wt277a_inventory"),
        ("ledger", "wt277a_inventory"),
        ("historical", "wt277a_historical"),
        ("slot", "wt102s_position"),
        ("marks", "wt102s_binding"),
        ("wave", "wt102s_wave"),
        ("native", "wt102s_interval"),
        ("order", "wt102s_keys"),
        ("replace", "wt102_pcm"),
        ("shape", "wt102_pcm"),
        ("writeable", "wt102_pcm"),
        ("reader", "wt277a_reviewers"),
        ("list_pair", "wt277a_pair"),
        ("bad_column", "wt277a_order"),
        ("pass", "wt277a_pair"),
        ("reverse", "wt277a_order"),
        ("omitted", "wt277a_order"),
        ("truncation", "vd54i_limit"),
        ("empty", "vd54i_empty"),
    ],
)
def test_binding(monkeypatch, bank, fault, reason):
    _, slots, pcm, layout, _ = bank.args
    k = next(iter(bank.cases))
    x = pcm[bank.first]
    if fault == "case":
        bank.cases[k]["id"] = "other"
    elif fault == "case_order":
        bank.cases[k] = bank.cases.pop(k)
        bank.ledger[k] = bank.ledger.pop(k)
    elif fault == "ledger":
        bank.ledger[k]["leading_cut"] = True
    elif fault == "historical":
        bank.ledger[k]["begin"] = 1
        monkeypatch.setattr(lab.replay, "LEDGER", sha(encode(bank.ledger)))
    elif fault == "slot":
        layout[0]["slot"] = False
    elif fault == "marks":
        slots[0] = (*slots[0][:2], dict(slots[0][2], sha256="0" * 64))
    elif fault == "wave":
        slots[0] = (slots[0][0], slots[1][1], slots[0][2])
    elif fault == "native":
        layout[0]["native"]["key"] = layout[1]["native"]["key"]
    elif fault == "order":
        pcm[bank.first] = pcm.pop(bank.first)
    elif fault == "replace":
        pcm[bank.first] = pcm[layout[1]["native"]["key"]]
    elif fault == "shape":
        pcm[bank.first] = x.reshape(1, -1)
    elif fault == "writeable":
        pcm[bank.first] = x.copy()
    elif fault == "reader":
        del bank.source["nano"]
    elif fault == "list_pair":
        bank.source["nano"] = list(bank.source["nano"])
    elif fault == "bad_column":
        a, b = bank.source["nano"]
        bank.source["nano"] = (a, list(b))
    elif fault == "pass":
        bank.source["nano"] = bank.source["nano"][:1]
    elif fault == "reverse":
        column = bank.source["nano"][1]
        column[bank.first] = column.pop(bank.first)
    elif fault == "omitted":
        del bank.source["ctces"][0][bank.first]
    elif fault == "truncation":
        bank.source["q17"][0][bank.first]["tokens"] = 63
    else:
        bank.source["nano"][1][bank.first]["text"] = ""
    with pytest.raises(Invalid, match=reason):
        lab.load(*bank.args)


def test_turbo_is_part_of_the_envelope_but_never_a_reviewer(bank):
    expected = lab.load(*bank.args)
    # This is one verified original held fixed in both columns by FT59.
    a, b = bank.source["turbo"]
    assert a is b
    a[bank.first].update(text="", status="empty")
    assert lab.load(*bank.args) == expected
    del bank.source["turbo"]
    with pytest.raises(Invalid, match="wt277a_reviewers"):
        lab.load(*bank.args)


@pytest.mark.parametrize(
    ("pins", "code"),
    [
        (None, "wt277a_pins"),
        (list(PINS.items()), "wt277a_pins"),
        (OrderedDict(PINS), "wt277a_pins"),
        ({np.str_(k): v for k, v in PINS.items()}, "wt277a_pins"),
        (dict(PINS, nano=np.str_(PINS["nano"])), "ft59i_pins"),
    ],
)
def test_plain_pin_types_only(bank, pins, code):
    with pytest.raises(Invalid, match=code):
        lab.load(*bank.args[:-1], pins)


@pytest.mark.parametrize(
    ("begin", "end"),
    [
        (False, 14 * F),
        (0, True),
        (-1, 14 * F),
        (0, 38 * F + 1),
        (F, F),
        (2 * F, F),
    ],
)
def test_historical_bounds_even_with_the_matching_slice_digest(
    monkeypatch, bank, begin, end
):
    # Keep both hashes consistent even for a slice Python truncates silently.
    wave = bank.args[1][0][1]
    old = next(iter(bank.ledger.values()))
    old.update(begin=begin, end=end, key=sha(wave[int(begin) : int(end)]))
    monkeypatch.setattr(lab.replay, "LEDGER", sha(encode(bank.ledger)))
    with pytest.raises(Invalid, match="wt277a_historical"):
        lab.load(*bank.args)


@pytest.mark.parametrize(
    ("failure", "code"),
    [
        ("io", "wt277a_invalid"),
        ("wrapped_io", "ft59i_invalid"),
        ("malformed", "wt277a_invalid"),
    ],
)
def test_failure_detaches_reader_and_active_caller(monkeypatch, bank, failure, code):
    def unreadable(*args):
        raise OSError(SECRET)

    if failure == "malformed":
        bank.args[3][0]["native"] = [SECRET]
    else:
        # The historical public reader translates _load errors with from None.
        target = "_load" if failure == "wrapped_io" else "load"
        monkeypatch.setattr(lab.replay, target, unreadable)

    try:
        raise ValueError(SECRET)
    except ValueError:
        with pytest.raises(Invalid) as caught:
            lab.load(*bank.args)
    error = caught.value
    assert error.args == (code,)
    assert error.__context__ is error.__cause__ is None
    trace = error.__traceback__
    while trace:
        if trace.tb_frame.f_globals is vars(lab):
            assert not {
                "slots",
                "layout",
                "pcm",
                "source",
                "root",
                "pins",
            }.intersection(trace.tb_frame.f_locals)
        trace = trace.tb_next
