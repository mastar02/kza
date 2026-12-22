"""AR413. Exercise untrusted rows independently from Rust and ORT."""

from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import pytest

import array_clock_parse as lab
from experiment import Invalid
from hybrid_run import sha


@pytest.fixture
def data():
    return receipt_data()


def receipt_data():
    # Cross at 47 and dispatch at 48. The first complete objection is later.
    n = 53
    p = lab.PERIOD
    mixes = [np.full(n * 1280, i / 8, dtype="<f4") for i in range(4)]
    hashes = [sha(pcm.tobytes()) for pcm in mixes]
    start = 1280 * 22
    samples = 1280 * 27
    peers = [sha(x[start : start + samples].tobytes()) for x in mixes]
    event = dict(
        room="cocina",
        start=start,
        samples=samples,
        peers=peers,
        sha256=peers[2],
        solo=True,
        ambiguous=False,
        clipped=False,
        recovered=False,
    )
    counts = {room: dict.fromkeys(lab._COUNTS, 0) for room in lab.ROOMS}
    counts["cocina"].update(detected=1, selected=1, published=1)
    plan = lab.calendar(8)[1]
    history = dict(
        hashes=hashes,
        index=936,
        observed=dict(
            counts=deepcopy(counts), publications=[dict(**event, receipt={})]
        ),
    )
    proof = dict(
        mixes=mixes,
        levels=[[i] * n for i in range(4)],
        tracks=[[], [], [47], []],
        masks=[[0] * n for _ in range(4)],
    )
    proof["masks"][2][50] = 7
    tracks = [dict(vad=[2] * n, primary=[3] * n) for _ in range(4)]
    frames = [
        [
            dict(
                seq=i + 1,
                epoch=2,
                queued=(i + 1) * p + r,
                observed=(i + 1) * p + 5 + r,
                dispatch=(i + 1) * p + 9 if i == 48 and r == 2 else None,
                speaking=False,
                rms=r,
                vad=2,
                primary=3,
                mask=proof["masks"][r][i],
            )
            for r in range(4)
        ]
        for i in range(n)
    ]
    observed = dict(
        frames=frames, counts=counts, stall=[48 * p, 48 * p + 4], publications=[event]
    )
    row = dict(**plan, hashes=hashes, observed=observed)
    return SimpleNamespace(
        row=row,
        o=observed,
        event=event,
        frames=frames,
        args=[row, plan, history, proof, tracks],
    )


def test_calendar_balances_both_comparators_and_reverses_every_clock():
    expected = (8, 10, 12, 200, 472, 474, 476, 912, 936, 938, 940, 1216)
    for slot, index in enumerate(expected):
        arms = lab.calendar(slot)
        assert [t["index"] for t in arms] == [index] * 6
        assert [t["delay"] for t in arms if t["observe"]] == [0, 40, 240, 640, 800]
        assert arms[slot % 2]["observe"] is False
        assert [dict(t, run=2) for t in reversed(arms)] == lab.calendar(23 - slot)
    for bad in (-1, 24, True):
        with pytest.raises(Invalid, match="ar413_group"):
            lab.calendar(bad)


def test_dispatch_early_and_lagging_peer_never_clamp_a_negative_margin(data):
    data.frames[3][0]["queued"] += 4
    data.frames[3][3]["queued"] += 5
    data.frames[50][1]["observed"] += 40
    row, meta = lab.parse(*data.args)
    assert row["historical"] == row["publications"]
    assert row["witnesses"] == [
        None,
        None,
        dict(w=47, mask=7, margin_ns=9 - 2 * lab.PERIOD - 46, skew_ns=7),
        None,
    ]
    assert meta["frames"] == 4 * 53
    assert meta["dispatches"] == [0, 0, 1, 0]
    assert meta["max_lag_ns"][1] == 45
    assert meta["queued_during"] == [1, 1, 1, 1]
    assert not meta["count_change"]


@pytest.mark.parametrize("ends", [[], [44], [48, 50], [51]])
def test_missing_ambiguous_premature_or_supported_dispatch(data, ends):
    data.frames[48][2]["dispatch"] = None
    for i in ends:
        data.frames[i][2]["dispatch"] = data.frames[i][2]["observed"]
    row, meta = lab.parse(*data.args)
    assert meta["dispatches"][2] == len(ends)
    assert row["witnesses"][2]["margin_ns"] == (
        lab.PERIOD - 1 if ends == [51] else None
    )


@pytest.mark.parametrize(
    "field",
    [
        "queued",
        "observed",
        "seq",
        "epoch",
        "speaking",
        "rms",
        "vad",
        "primary",
        "mask",
        "dispatch",
        "extra",
    ],
)
@pytest.mark.parametrize("number", [0, 47, 52])
def test_every_room_and_boundary_checked_even_after_witness(data, field, number):
    data.frames[number][1][field] = False if field != "speaking" else 0
    with pytest.raises(Invalid, match="ar413_(frame|time)"):
        lab.parse(*data.args)


@pytest.mark.parametrize("field", ["rms", "vad", "primary", "mask"])
def test_signal_drift_is_not_a_new_clock(data, field):
    data.frames[51][3][field] += 1
    with pytest.raises(Invalid, match="ar413_signal"):
        lab.parse(*data.args)


@pytest.mark.parametrize(
    "case,code",
    [
        ("late", "time"),
        ("short", "frame_count"),
        ("extra", "frame_count"),
        ("partial", "frame_roles"),
        ("open", "conservation"),
        ("orphan", "conservation"),
        ("role", "pcm"),
        ("historical", "history"),
        ("interval", "interval"),
        ("mix", "pcm"),
        ("mislabel", "pair"),
        ("stall", "stall"),
        ("band", "injection"),
        ("leak", "event"),
    ],
)
def test_reject_incomplete_or_misaligned_runs(data, case, code):
    if case == "late":
        data.frames[40][1]["queued"] -= 2
    if case == "short":
        data.frames.pop()
    if case == "extra":
        data.frames.append(data.frames[0])
    if case == "partial":
        data.frames[42].pop()
    if case == "open":
        data.o["counts"]["hall"]["detected"] = 1
    if case == "orphan":
        data.o["counts"]["cocina"]["selected"] = 0
    if case == "role":
        data.event["room"] = "living"
    if case == "historical":
        old = data.args[2]["observed"]
        old["publications"].clear()
        old["counts"]["cocina"].update(detected=0, published=0, selected=0)
    if case == "interval":
        data.event["start"] += 640
    if case == "mix":
        data.event["peers"][0] = data.event["sha256"]
    if case == "mislabel":
        data.row["run"] = True
    if case == "stall":
        data.o["stall"].reverse()
    if case == "band":
        data.o["stall"][1] += 100
    if case == "leak":
        data.event["text"] = "synthetic"
    with pytest.raises(Invalid, match=f"ar413_{code}"):
        lab.parse(*data.args)


def test_plain_trial_still_checks_the_pcm_and_forbids_telemetry(data):
    data.args[1]["observe"] = data.row["observe"] = False
    with pytest.raises(Invalid, match="ar413_plain"):
        lab.parse(*data.args)
    data.frames.clear()
    row, meta = lab.parse(*data.args)
    assert not row["witnesses"] and meta["frames"] == 0
    data.event["sha256"] = "0" * 64
    with pytest.raises(Invalid, match="ar413_pcm"):
        lab.parse(*data.args)


@pytest.mark.parametrize("amount,flag", [(0, True), (1, False)])
def test_published_recovery_must_be_covered_by_a_selected_recovery(data, amount, flag):
    c = data.o["counts"]["cocina"]
    c["recovered"] = amount
    data.event.update(recovered=flag, ambiguous=flag, solo=False)
    with pytest.raises(Invalid, match="ar413_conservation"):
        lab.parse(*data.args)
    if not flag:
        # A recovered selection could also have been dropped after selection.
        c.update(detected=2, selected=2, dropped=1)
        assert not lab.parse(*data.args)[0]["publications"][0]["recovered"]


def test_even_without_publication_the_whole_waveform_must_match(data):
    row, planned, old, proof, tracks = data.args
    for o in (data.o, old["observed"]):
        o["publications"].clear()
        o["counts"]["cocina"].update(detected=0, published=0, selected=0)
    row["index"] = planned["index"] = old["index"] = 200
    assert not lab.parse(*data.args)[0]["publications"]
    proof["mixes"][0][-1] = 0.75
    with pytest.raises(Invalid, match="ar413_mix"):
        lab.parse(*data.args)
