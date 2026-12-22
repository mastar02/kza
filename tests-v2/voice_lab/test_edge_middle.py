"""Invented LP200 inputs. No bank, inference, text or router required."""

import numpy as np
import pytest

import edge_bank as bank
from edge_middle import middle
from experiment import Invalid
from hybrid_run import encode, sha
import test_edge_inventory as native

F = 1280


def test_rebuild_from_lp200_without_reordering_or_filtering(monkeypatch, tmp_path):
    groups, pcm = dict.fromkeys(bank.BANKS, ()), {}
    for suite in ("vd54", "ba1"):
        monkeypatch.setitem(bank.replay.ft97.COUNTS, suite, 3)
        monkeypatch.setitem(bank.replay.frames._HOLES, suite, ())
        _, slots, left, right, _ = native._data(suite, 26)
        for i in (0, 1):
            # S2 of the second position equals S1 of the first. Both recur
            # across suites. The third position is unchanged in LP200.
            for arm, start in ((left, 5 + i), (right, 2 + i)):
                arm[i]["arms"][1]["clips"][0].update(start=start * F, end=23 * F)
        changes = dict(candidate_vs_current=[0, 1])
        monkeypatch.setattr(bank, "_inputs", lambda *a: (slots, left, right, changes))
        groups[suite] = bank._select(tmp_path, suite, pcm, {})
    grid = bank.fingerprint(groups, pcm)
    before = encode(grid)
    cache = pcm.copy()

    paired, signals, result = middle(groups, pcm, grid)
    assert tuple(paired) == tuple(groups)
    assert paired["vd86"] == ()
    assert paired is not groups and signals is not pcm and result is not grid
    assert result == bank.fingerprint(paired, signals) and result != grid
    assert result["distinct"] == 3 and result["samples"] == (19 + 20 + 18) * F
    expected = {}
    for suite, rows in paired.items():
        for (i, slot, tags, parts), old in zip(rows, groups[suite], strict=True):
            assert i == old[0] and slot is old[1] and tags is old[2]
            assert tuple(parts) == ("current", "candidate")
            assert parts is not old[3]
            for name, a in (("current", 4 + i), ("candidate", 3 + i)):
                raw = slot[1][a * F : 23 * F].tobytes()
                key = sha(raw)
                expected[key] = raw
                assert parts[name] == dict(
                    start=a * F, end=23 * F, key=key, closed=None
                )
                assert signals[key].tobytes() == raw
                assert not np.shares_memory(signals[key], slot[1])
    assert list(signals) == list(expected)
    for key, signal in signals.items():
        assert signal.dtype.str == "<f4" and signal.shape == (len(expected[key]) // 4,)
        assert not signal.flags.writeable and signal.base == expected[key]
    # A returned part is not an alias of the source metadata.
    paired["vd54"][0][3]["current"]["start"] = 0
    assert encode(bank.fingerprint(groups, pcm)) == encode(grid) == before
    assert tuple(cache) == tuple(pcm) and all(pcm[k] is x for k, x in cache.items())
    assert middle(groups, pcm, grid)[2] == result


def _input(start=5 * F, length=17 * F, extra=3 * F, end_drift=0):
    # Compute fresh keys independently, even for inconsistent but re-sealed spans.
    groups, pcm = dict.fromkeys(bank.BANKS, ()), {}
    wave = np.arange(96 * F, dtype="<i4").astype("<i2").astype("<f4") / 32768
    wave.flags.writeable = False
    case = dict(request=False, cohort="control", split="guard")
    marks = dict(samples=wave.size, onset=4 * F, end=15 * F, profile="near")
    slot = case, wave, marks
    tags = tuple(bank.replay.ft97._groups("ba1", 0, slot))

    def part(a, b):
        raw = wave[a:b].tobytes()
        key = sha(raw)
        pcm[key] = np.frombuffer(raw, dtype="<f4")
        return dict(start=a, end=b, key=key, closed=None)

    end = start + length
    parts = dict(
        current=part(start, end), candidate=part(start - extra, end + end_drift)
    )
    groups["ba1"] = ((0, slot, tags, parts),)
    return groups, pcm, bank.fingerprint(groups, pcm)


@pytest.mark.parametrize("start,width", [(3, 14), (5, 47), (5, 51), (12, 84)])
def test_each_legal_limit_keeps_the_exact_pcm_suffix(start, width):
    groups, pcm, grid = _input(start=start * F, length=width * F)
    paired, signals, _ = middle(groups, pcm, grid)
    old, long = pcm.values()
    for n, part in enumerate(paired["ba1"][0][3].values(), 1):
        x = signals[part["key"]]
        assert x.size == (width + n) * F
        assert x.tobytes() == long[(3 - n) * F :].tobytes()
        assert x[n * F :].tobytes() == old.tobytes()


@pytest.mark.parametrize(
    "change",
    [
        dict(end_drift=F),
        dict(extra=2 * F, end_drift=F),  # correct length, wrong boundaries
        dict(extra=2 * F),
        dict(extra=4 * F),
        dict(extra=0),
        dict(extra=-3 * F),
        dict(start=5 * F + 1),
        dict(length=17 * F + F // 2),
        *(dict(length=n * F) for n in (13, 48, 49, 50)),
    ],
)
def test_fingerprint_alone_does_not_prove_geometry(change):
    with pytest.raises(Invalid, match="^lp206_span$"):
        middle(*_input(**change))


@pytest.mark.parametrize(
    "fault,code",
    [
        ("grid", "lp206_grid"),
        ("bool", "lp206_grid"),
        ("marks", "lp206_grid"),
        ("suite_order", "lp200_suites"),
        ("rows", "lp206_input"),
        ("duplicate", "lp200_row"),
        ("tags", "lp200_row"),
        ("view_order", "lp200_row"),
        ("closed", "lp200_signal"),
        ("start", "lp200_signal"),
        ("alias", "lp200_signal"),
        ("pcm_order", "lp200_order"),
        ("missing", "lp206_input"),
        ("writable", "wt102_pcm"),
        ("bad_bytes", "wt102_pcm"),
        ("type", "lp206_slot"),
    ],
)
def test_bind_original_grid_sources_and_views(fault, code):
    groups, pcm, grid = _input()
    i, slot, tags, parts = groups["ba1"][0]
    key = parts["candidate"]["key"]
    if fault == "grid":
        grid["order"] = "0" * 64
    elif fault == "bool":
        grid["suites"]["ba1"]["changed"] = True
    elif fault == "marks":
        slot[2]["end"] += 1
    elif fault == "suite_order":
        groups = dict(reversed(groups.items()))
    elif fault == "rows":
        groups["ba1"] = list(groups["ba1"])
    elif fault == "duplicate":
        groups["ba1"] *= 2
    elif fault == "tags":
        groups["ba1"] = ((i, slot, tags[::-1], parts),)
    elif fault == "view_order":
        groups["ba1"] = ((i, slot, tags, dict(reversed(parts.items()))),)
    elif fault == "closed":
        parts["current"]["closed"] = False
    elif fault == "start":
        parts["current"]["start"] = float(parts["current"]["start"])
    elif fault == "alias":
        parts["current"]["key"] = key
    elif fault == "pcm_order":
        pcm = dict(reversed(pcm.items()))
    elif fault == "missing":
        del pcm[key]
    elif fault == "writable":
        pcm[key] = pcm[key].copy()
    elif fault == "bad_bytes":
        pcm[key] = np.frombuffer(pcm[key][::-1].tobytes(), dtype="<f4")
    elif fault == "type":
        changed = slot[0], slot[1].view("<i4"), slot[2]
        groups["ba1"] = ((i, changed, tags, parts),)
    with pytest.raises(Invalid, match=f"^{code}$"):
        middle(groups, pcm, grid)
