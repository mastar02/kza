"""FT77-P. Synthetic slot geometry, reversible ramps and scripted IPA evidence."""

from copy import deepcopy
import json
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest

import alternate_inputs as inputs
import alternate_phonetic as alt
import causal_inputs as cuts
import delivery_edges as edges
from experiment import Invalid
from hybrid_run import encode, sha

F = edges.F
YES = alt.margins.Evidence(0.7, 0.5, 0.2, (0.01,) * 5)
NO = alt.margins.Evidence(0.7, 0.1, 0.8, (0.01,) * 5)


def _bank():
    # Two complete tracks of 240 slots, including silent waves and holes.
    slots, events, scores = [], [], []
    for i, (n, hits) in enumerate(
        (
            (22, {6, 7}),  # exact lead and closure
            (60, {6, 7, 24, 25}),  # a later island
            (30, {5, 6}),  # one frame short up front
            (21, {6, 7}),  # one frame short of closure
            (80, range(6, 80)),
            (30, ()),
            (120, {*range(9, 83), 88, 89}),
            (30, {9, 10}),
            (30, {2, 3}),  # both lead variants clip at zero
        )
    ):
        codes = (np.arange(n * F, dtype="<i4") + i * 1031) % 65536 - 32768
        wave = np.frombuffer((codes.astype("<f4") / 32768).tobytes(), "<f4")
        slots.append((None, None, None, wave))
        events.append({"clips": []})
        scores.append([float(j in hits) for j in range(n)])
    gap = 240 - len(slots)
    slots.extend([(None,) * 4] * gap)
    scores.extend([None] * gap)
    events.extend([None] * gap)
    inv = SimpleNamespace(slots=slots * 2, arms=(events * 2,))
    originals, columns = cuts.views(inv, scores * 2)
    pcm, layout, *_ = inputs._geometry((inv, originals, columns), scores * 2)
    return pcm, layout


@pytest.fixture(scope="module")
def bank():
    pcm, layout = _bank()
    samples = alt.samples(pcm, layout)
    raw = {s.key: s.pcm for s in samples}

    def sound(slot, corner):
        return raw[layout[slot]["views"][corner]["key"]]

    def engine(paths, threads, result):
        assert paths is None and threads == 2
        result["runtime"] = dict(provider="CPUExecutionProvider", threads=threads)
        return lambda data: NO if data in negatives else YES

    negatives = {sound("7", k) for k in edges.NAMES}
    negatives.add(sound("0", "l6k4"))
    with patch.object(alt.phonetic.ipa, "Engine", engine):
        first = alt.phonetic.pass_once(samples, None, False)
        negatives.remove(sound("0", "l6k4"))
        negatives.add(sound("1", "l3k2"))
        second = alt.phonetic.pass_once(samples, None, True)
    return pcm, layout, [first, second]


def test_real_geometry_exact_units_and_ordered_first_ballots(bank, capsys):
    pcm, layout, runs = bank
    prior = encode([layout, runs])
    with patch.object(alt.phonetic.ipa, "Engine") as model:
        samples = alt.samples(pcm, layout)
        result = alt.tape(*bank)
        assert alt.tape(pcm, layout, json.loads(encode(runs))) == result
    model.assert_not_called()
    assert capsys.readouterr() == ("", "")
    assert encode([layout, runs]) == prior
    assert [s.key for s in samples] == list(pcm)
    assert list(pcm) == list(runs[0]["readings"]) == list(reversed(runs[1]["readings"]))
    for s in samples:
        assert type(s) is alt.ipa.Sample and type(s.pcm) is bytes
        wave = np.frombuffer(s.pcm, "<i2").astype("<f4") / 32768
        assert sha(wave) == s.key and wave.tobytes() == pcm[s.key].tobytes()
        assert all(sha(s.pcm) == run["readings"][s.key]["pcm"] for run in runs)
    assert list(result) == [str(i) for i in range(480)]
    assert list(result.values())[:240] == list(result.values())[240:]
    assert tuple(result["0"]) == ("l6k4", "l6k2", "l3k4", "l3k2")
    assert result["0"]["l6k4"] == (False, True)
    assert result["1"]["l3k2"] == (True, False)
    assert result["7"] == dict.fromkeys(edges.NAMES, (False, False))
    assert {k for k, row in result.items() if row} == {
        "0",
        "1",
        "7",
        "240",
        "241",
        "247",
    }
    assert [layout[str(i)]["state"] for i in range(2, 7)] == [
        "closed",
        "eof",
        "cap_eof",
        "absent",
        "cap",
    ]
    assert layout["1"]["n_intervals"] == layout["6"]["n_intervals"] == 2
    assert result["6"] is result["8"] is result["9"] is None


def test_later_islands_do_not_change_an_existing_first_vote(bank):
    pcm, layout, runs = bank
    before = alt.tape(*bank)
    changed = deepcopy(layout)
    for k in ("1", "241"):
        changed[k]["n_intervals"] = 1
    assert alt.tape(pcm, changed, runs) == before


@pytest.mark.parametrize(
    "fault",
    [
        "slot",
        "slot_order",
        "mirror",
        "native",
        "clock",
        "width",
        "extra",
        "missing",
        "pcm_order",
        "digest",
        "mutable",
        "crossed",
    ],
)
def test_incomplete_or_borrowed_corners_fail_before_any_pass(bank, fault):
    pcm, layout, _ = bank
    pcm, layout = pcm.copy(), deepcopy(layout)
    first = next(iter(pcm))
    if fault == "slot":
        del layout["479"]
    elif fault == "slot_order":
        layout = dict(reversed(layout.items()))
    elif fault == "mirror":
        layout["241"]["n_intervals"] = 1
    elif fault == "native":
        for k in ("0", "240"):
            layout[k].update(native_ambiguous=False, native_leading_cut=False)
    elif fault == "clock":
        layout["0"]["closed_at"] -= F
    elif fault == "width":
        pcm[first] = np.frombuffer(pcm[first][F:].tobytes(), "<f4")
    elif fault == "extra":
        pcm["a" * 64] = pcm[first]
    elif fault == "missing":
        del pcm[first]
    elif fault == "pcm_order":
        pcm = dict(reversed(pcm.items()))
    elif fault == "digest":
        pcm[first] = np.frombuffer(pcm[first][::-1].tobytes(), "<f4")
    elif fault == "mutable":
        pcm[first] = pcm[first].copy()
    else:
        # Keep the lengths, mirrored slots, all hashes and dedup order valid.
        for i in (0, 240):
            a, b = [layout[str(j)]["views"]["l3k2"] for j in (i, i + 1)]
            a["key"], b["key"] = b["key"], a["key"]
        pcm = {
            v["key"]: pcm[v["key"]]
            for row in layout.values()
            for v in row["views"].values()
            if v
        }
        with pytest.raises(Invalid, match="ft77p_corner"):
            alt.samples(pcm, layout)
        return
    with pytest.raises(Invalid):
        alt.samples(pcm, layout)


@pytest.mark.parametrize("bad", [-0.0, 1.0, 0.1, float("nan"), float("inf")])
def test_digest_cannot_bless_non_s16_pcm(bank, bad):
    pcm, layout, _ = bank
    rows = deepcopy(layout)
    old = rows["3"]["views"]["l6k4"]["key"]
    wave = pcm[old].copy()
    wave[-1] = bad
    wave = np.frombuffer(wave.tobytes(), "<f4")
    for k in ("3", "243"):
        rows[k]["views"]["l6k4"]["key"] = sha(wave)
    replaced = {
        sha(wave) if k == old else k: wave if k == old else v for k, v in pcm.items()
    }
    with pytest.raises(Invalid):
        alt.samples(replaced, rows)


@pytest.mark.parametrize(
    "fault",
    [
        "passes",
        "order",
        "provider",
        "threads",
        "direction",
        "sequence",
        "duration",
        "missing",
        "extra",
        "digest",
        "kept",
        "score",
        "load_ms",
        "rtf",
        "sum",
        "p99",
        "cpu",
        "count",
        "flat",
        "unknown",
    ],
)
def test_receipts_and_finite_times_bind_every_cut_including_uncertain_ones(bank, fault):
    pcm, layout, original = bank
    runs = deepcopy(original)
    a, b = runs
    k = layout["3"]["views"]["l6k4"]["key"]
    r = b["readings"][k]
    t = b["timing"]
    if fault == "passes":
        runs.pop()
    elif fault == "order":
        runs.reverse()
    elif fault in ("provider", "threads"):
        for run in runs:
            run["runtime"][fault] = "other" if fault == "provider" else 2.0
    elif fault == "direction":
        b["reverse"] = 1
    elif fault == "sequence":
        t["pcm16_sequence_sha256"] = a["timing"]["pcm16_sequence_sha256"]
    elif fault == "duration":
        t["audio_ms"] += 1
    elif fault == "missing":
        del b["readings"][k]
    elif fault == "extra":
        b["readings"]["f" * 64] = r
    elif fault == "digest":
        for run in runs:
            run["readings"][k]["pcm"] = k
    elif fault == "kept":
        r["kept"]["selected"] = not r["kept"]["selected"]
    elif fault == "score":
        r["score"]["rival"] = float("nan")
    elif fault == "load_ms":
        a["load_ms"] = float("inf")
    elif fault == "rtf":
        t["rtf"] = float("nan")
    elif fault == "sum":
        t["sum_inference_ms"] = -1
    elif fault == "p99":
        t["inference_ms"]["p99"] = float("inf")
    elif fault == "cpu":
        t["cpu_ms"]["p50"] = False
    elif fault == "count":
        t["cpu_ms"]["n"] -= 1
    elif fault == "flat":
        del t["rtf"]
    else:
        r["unbound"] = True
    with pytest.raises(Invalid):
        alt.tape(pcm, layout, runs)
