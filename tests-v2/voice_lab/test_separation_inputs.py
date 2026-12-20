"""SS120 uses generated BA1 annotations and short artificial PCM only."""

from copy import deepcopy
import numpy as np
import pytest

from experiment import Invalid
from hybrid_run import sha
import separation_inputs as lab
import test_separation_cross as fixture

ba1 = fixture.ba1


@pytest.fixture
def grid(ba1, monkeypatch):
    slots, native, waves, captured, _ = ba1
    slots = deepcopy(list(slots))
    signals = list(waves)
    cases = {x[0]["id"]: x[0] for x in slots}
    hits = deepcopy(list(captured.values()))
    monkeypatch.setattr(lab.inputs, "bank", lambda root: cases)

    def arm(root, kind, pin):
        assert pin == lab.ANCHORS[lab.ARMS.index(kind) - 1]
        rows = deepcopy(hits)
        if kind == "noisy":
            rows[3]["clips"].append(dict(rows[3]["clips"][0]))
        return slots, deepcopy(native), signals, rows

    monkeypatch.setattr(lab, "_arm", arm)
    monkeypatch.setattr(lab, "_stamps", lambda root: 1)
    monkeypatch.setattr(lab, "SIZES", (1, 3, 3, 3))
    return slots, cases, signals, hits


def test_first_only_and_fixed_case_order(grid, tmp_path):
    slots, original, waves, _ = grid
    _, cases, clips, extra, jobs, inventory = lab.load(tmp_path)
    assert len(cases) == inventory["all_positions"] == 1204
    assert inventory["anchors"] == list(lab.ANCHORS)
    assert inventory["deliveries"] == dict(zip(lab.ARMS, (1, 3, 3, 3), strict=True))
    assert inventory["multiple"] == dict(native=0, noisy=1, clean=0, enhance=0)
    assert extra["noisy"] == [slots[3][0]["id"]]
    assert [(k, a) for k, a, _ in jobs] == [
        (k, a) for k in original for a in lab.ARMS if k in clips[a]
    ]
    first = jobs[0]
    assert first[0] == slots[2][0]["id"] and first[1] == "native"
    assert sha(first[2]) == sha(waves[2][16 * 1280 : 64 * 1280])
    assert len(jobs) == 10 and all(
        not p.flags.writeable and type(p.base) is bytes and len(p.base) == p.nbytes
        for _, _, p in jobs
    )
    assert lab._inventory(cases, clips, extra, jobs) == inventory
    assert (
        lab._inventory(cases, clips, extra, jobs[::-1])["schedule_sha256"]
        != inventory["schedule_sha256"]
    )


@pytest.mark.parametrize(
    "mutation",
    [
        "position",
        "pcm",
        "alias",
        "wav",
        "boolean",
        "partial",
        "clipping",
        "start",
        "stop",
        "truncated",
        "wrong_size",
        "late",
    ],
)
def test_untouched_cases_and_cropped_signals_are_bound(
    grid, tmp_path, mutation, monkeypatch
):
    slots, cases, waves, hits = grid
    if mutation == "position":
        slots[0], slots[1] = slots[1], slots[0]
    if mutation == "pcm":
        waves[2] = np.zeros_like(waves[2])
    if mutation == "alias":
        hits[2]["id"] = hits[0]["id"]
    if mutation == "wav":
        hits[3]["sha256"] = "0" * 64
    if mutation == "boolean":
        hits[3]["clips"][0]["start"] = False
    if mutation == "partial":
        hits[3]["clips"][0]["end"] -= 1
    if mutation == "clipping":
        hits[3]["clips"][0]["rms"] = 0.61
    if mutation == "start":
        hits[3]["clips"][0]["start"] = -1280
    if mutation == "stop":
        hits[3]["clips"][0]["end"] = 65 * 1280
    if mutation == "truncated":
        hits.pop()
    if mutation == "wrong_size":
        monkeypatch.setattr(lab, "SIZES", (1, 2, 3, 3))
    if mutation == "late":
        stamps = iter((1, 2))
        monkeypatch.setattr(lab, "_stamps", lambda p: next(stamps))
    with pytest.raises(Invalid):
        lab.load(tmp_path)
