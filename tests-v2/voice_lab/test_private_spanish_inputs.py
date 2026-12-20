"""Synthetic arrays in memory. No model, audio files, capture logs or RPC."""

from collections import Counter
from copy import deepcopy
from dataclasses import FrozenInstanceError, replace

import numpy as np
import pytest

from experiment import Invalid
from hybrid_run import encode, sha
import private_spanish_inputs as inputs
from voice_design_adapter import label
from voice_design_intervals import Inventory
from voice_design_matrix import cases
from voice_design_pass import matrix


@pytest.fixture(scope="module")
def source():
    # Independent placement of 113 + 85 first deliveries, 87 + 59 in range.
    slots, pcm, events = [], {}, []
    core = dict(whole=[], a=[], b=[])
    counts = Counter()
    catalog = cases()
    for i in range(240):
        c = catalog[i // 2].copy()
        p = ("near", "far")[i % 2]
        if i // 2 in (45, 72):
            slots.append(
                (
                    c,
                    "forward",
                    p,
                    None,
                    dict(profile=p, status="truncated", native_status="truncated"),
                )
            )
            events.append(None)
            for column in core.values():
                column.append(None)
            continue
        cell = 2 * (i // 80) + i % 2
        if c["request"]:
            pos = counts[cell]
            counts[cell] += 1
            published, eligible = 19 - (cell == 5), 14 + i % 2
        else:
            # Put quotes, payments, prohibitions and withdrawals first.
            pos = (i % 80 // 2 - 24) % 20
            if c["voice"] == "v1" and pos > 8:  # Truncated script 72.
                pos -= 1
            published, eligible = 14 + (cell == 5), 10 - (cell == 0)
        n = 14 * 1280 if pos < eligible else 51 * 1280
        n = {82: 5120, 163: 64000}.get(i, n)
        lo, hi = 2560, 2560 + n
        x = np.full(hi + 1280, (i + 1) / 32768, dtype="<f4")
        x[lo], x[hi - 1] = -1, 32767 / 32768
        x.flags.writeable = False
        key = sha(x)
        pcm[key] = x
        marks = dict(
            profile=p,
            status="ok",
            native_status="ok",
            samples=x.size,
            sha256=sha(b"wav" + x.tobytes()),
        )
        slots.append((c, "forward", p, x, marks))
        clips = []
        crop = None
        if pos < published:
            clips = [dict(start=lo, end=hi, shadow=object()), dict(start=0, end=5120)]
            crop = sha(x[lo:hi])
            pcm[crop] = x[lo:hi]
        events.append(dict(id=label(i), sha256=marks["sha256"], clips=clips))
        core["a"].append(crop)
        core["whole"].append(key)
        core["b"].append(None)
    for column in core.values():
        column.extend(column.copy())
    slots += [(c.copy(), "reverse", p, x, m.copy()) for c, _, p, x, m in slots]
    events += [
        dict(deepcopy(e), id=label(i + 240)) if e else None
        for i, e in enumerate(events)
    ]
    proof = dict(
        synthetic_only=True, repeats_match=True, views_sha256=sha(encode(core))
    )
    inv = Inventory(slots, (events, [None] * 480), pcm, core, proof)
    return inv, *matrix(inv, True)


@pytest.fixture
def bank(source):
    inv, pcm, views = source
    slots = [(c.copy(), order, p, x, m.copy()) for c, order, p, x, m in inv.slots]
    return (
        replace(
            inv,
            slots=slots,
            arms=deepcopy(inv.arms),
            pcm=dict(inv.pcm),
            views=deepcopy(inv.views),
            proof=dict(inv.proof),
        ),
        dict(pcm),
        deepcopy(views),
    )


def test_two_per_voice_condition_and_side_with_all_literal_light_requests(bank):
    inv, pcm, views = bank
    rows = inputs.select(*bank)
    assert type(rows) is tuple and len(rows) == len({s.key for s in rows}) == 24
    assert [s.slot for s in rows] == sorted({s.slot for s in rows})
    assert all(0 <= s.slot < 240 for s in rows)
    assert {82, 83, 162, 163} <= {s.slot for s in rows}
    assert {s.samples for s in rows} == {5120, 14 * 1280, 64000}
    cells = Counter()
    for sample in rows:
        case, order, profile, x, _ = inv.slots[sample.slot]
        assert order == "forward" and sample.group == case["family"]
        assert sample.request is case["request"]
        cells[case["voice"], profile, sample.request] += 1
        assert type(sample.audio) is bytes and "audio=" not in repr(sample)
        assert sample.key == sha(sample.audio) == views["a"][sample.slot]
        assert (
            sample.audio
            == pcm[sample.key].tobytes()
            == x[2560 : 2560 + sample.samples].tobytes()
        )
    assert len(cells) == 12 and set(cells.values()) == {2}
    assert Counter(s.group for s in rows) == {
        "local": 6,
        "setting": 2,
        "room": 4,
        "payment": 4,
        "prohibition": 4,
        "quoted": 2,
        "withdrawal": 2,
    }
    with pytest.raises(FrozenInstanceError):
        rows[0].audio = b""


def test_no_transcription_or_later_clip_can_move_the_agenda(bank):
    inv, pcm, views = bank
    before = inputs.select(*bank)
    for row in inv.arms[0]:
        if row and row["clips"]:
            row["clips"][0].update(
                shadow="synthetic-marker", score=0.0, leading_speech_cut=True
            )
            row["clips"].pop()
    assert inputs.select(inv, dict(reversed(list(pcm.items()))), views) == before


@pytest.mark.parametrize(
    "bad",
    [
        "order",
        "label",
        "profile",
        "request",
        "missing",
        "stale",
        "mutable",
        "hash",
        "original",
        "extra",
        "clip",
        "kind_of_bound",
        "replica",
        "alias",
        "origin",
        "hole",
        "unbound",
        "repeats",
        "inventory",
        "unknown",
    ],
)
def test_no_silent_slot_substitution(bank, bad):
    inv, pcm, views = bank
    k = views["a"][82]
    if bad == "order":
        inv.slots.reverse()
    if bad == "label":
        inv.slots[82][0]["goal"] = "f01"
    if bad == "profile":
        inv.slots[322][4]["profile"] = "far"
    if bad == "request":
        inv.slots[82][0]["request"] = 1
    if bad == "missing":
        del pcm[k]
    if bad == "stale":
        views["a"][82] = views["whole"][82]
    if bad == "mutable":
        pcm[k] = pcm[k].copy()
    if bad == "hash":
        pcm[k] = pcm[views["a"][83]]
    if bad == "original":
        inv.pcm[k] = inv.pcm[views["a"][83]]
    if bad == "extra":
        pcm["9" * 64] = pcm[k]
    if bad == "clip":
        inv.arms[0][82]["clips"].reverse()
    if bad == "kind_of_bound":
        inv.arms[0][82]["clips"][0]["start"] = 2560.0
    if bad == "replica":
        inv.arms[0][322]["clips"] = []
    if bad == "alias":
        inv.arms[0][322]["id"] = label(82)
    if bad == "origin":
        inv.arms[0][82]["sha256"] = "0" * 64
    if bad == "hole":
        inv.arms[0][90] = inv.arms[0][0]
    if bad == "unbound":
        inv.proof["views_sha256"] = "0" * 64
    if bad == "repeats":
        inv.proof["repeats_match"] = False
    if bad == "inventory":
        views["pre"].pop()
    if bad == "unknown":
        views["unknown"] = views["a"]
    with pytest.raises(Invalid):
        inputs.select(*bank)


@pytest.mark.parametrize(
    "bad", [-0.0, 1.0, -1.001, float("nan"), float("inf"), 0.5 / 32768]
)
def test_even_a_hash_consistent_non_s16_clip_is_invalid(bank, bad):
    inv, pcm, views = bank
    i = 82
    case, order, profile, wave, marks = inv.slots[i]
    x = wave.copy()
    x[2560] = bad
    x.flags.writeable = False
    inv.slots[i] = case, order, profile, x, marks
    for name, data in (("whole", x), ("a", x[2560:7680])):
        views[name][i] = sha(data)
        pcm[sha(data)] = data
    with pytest.raises(Invalid, match="rt55i_s16"):
        inputs._crop(inv, pcm, views, i)


@pytest.mark.parametrize(
    "other,reason", [(114, "stratum"), (150, "coverage"), (84, "replicas")]
)
def test_eligible_literal_cannot_be_replaced_by_a_longer_clip_or_a_control(
    bank, other, reason
):
    inv, pcm, views = bank
    # Exchange identities and refresh the view seal. Alter just one replica,
    # shift availability between sides, or lose a literal with counts intact.
    swaps = [(322, other + 240)]
    if reason != "replicas":
        assert pcm[views["a"][other]].size > 64000
        swaps.append((82, other))
    for a, b in swaps:
        for col in views.values():
            col[a], col[b] = col[b], col[a]
        slots = inv.slots
        slots[a], slots[b] = slots[a][:3] + slots[b][3:], slots[b][:3] + slots[a][3:]
        events = inv.arms[0]
        events[a], events[b] = (
            dict(events[b], id=label(a)),
            dict(events[a], id=label(b)),
        )
    inv.views.update({key: views[key].copy() for key in inv.views})
    inv.proof["views_sha256"] = sha(encode(inv.views))
    with pytest.raises(Invalid, match=f"rt55i_{reason}"):
        inputs.select(*bank)
