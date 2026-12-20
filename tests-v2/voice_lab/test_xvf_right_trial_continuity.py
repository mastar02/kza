"""HF115: Optional snapshots never supply audio or substitute for fresh consent."""

from contextlib import contextmanager
from functools import partial
from types import SimpleNamespace

import pytest

from test_xvf_right_trial import Board, probe_doubles
import xvf_right_trial as trial


@pytest.mark.parametrize(
    "bad",
    [
        "missing_first",
        "too_many",
        "budget",
        "monotonic",
        "monotonic_reverse",
        "uptime",
        "decreasing",
        "changed",
        "mutable_alias",
        "infinite",
        "at_return",
    ],
)
def test_abandon_a_missing_interval_without_two_matching_witnesses(bad):
    gap = trial._Continuity()
    sample = {"measured_frames": 750, "unit": 0}
    if bad != "missing_first":
        gap.record(sample, 50000, 101)
    if bad in ("too_many", "budget"):
        for i in range(1 if bad == "too_many" else 3):
            for n in range(10):
                gap.record(None, 51000 + 12000 * i + 1000 * n, 102 + 12 * i + n)
            if bad == "budget":
                gap.record(sample, 62000 + 12000 * i, 113 + 12 * i)
        assert gap.total == (10 if bad == "too_many" else 30)
        with pytest.raises(ValueError):
            gap.record(
                None,
                61000 if bad == "too_many" else 87000,
                112 if bad == "too_many" else 138,
            )
        return
    changed = sample if bad == "mutable_alias" else sample.copy()
    with pytest.raises(ValueError):
        gap.record(
            None,
            62001 if bad == "uptime" else 49999 if bad == "decreasing" else 51000,
            {
                "monotonic": 113.01,
                "monotonic_reverse": 100,
                "infinite": float("inf"),
            }.get(bad, 102),
        )
        if bad in ("changed", "mutable_alias"):
            changed["unit"] = 1
        gap.record(changed, 62001 if bad == "at_return" else 62000, 113)


@pytest.mark.parametrize("profile", ["reference", "auto", "fast"])
@pytest.mark.parametrize(
    "scenario",
    [
        "one",
        "three",
        "disabled",
        "changed",
        "opening",
        "boundary",
        "too_long",
        "skip_block",
        "mute",
        "withdrawal",
        "aging",
        "frozen",
        "clip",
        "failed",
        "other_missing",
        "eof",
    ],
)
def test_never_infer_a_missing_boundary(monkeypatch, profile, scenario):
    watch, audio, rows = probe_doubles(monkeypatch)
    watch._RAW_PAIRS = ("unit",)
    dev = Board()
    clock = [0]
    edges = []

    @contextmanager
    def devices(rooms, room):
        assert room == "escritorio"
        yield dev

    def tick(seconds):
        clock[0] += seconds
        t = clock[0]
        audio.uptime += int(seconds * 1000)
        for p in audio.ports.values():
            p["frames"] += 12
        block = int(t // 60)
        if scenario == "skip_block" and t >= 180:
            block += 1
        rows["escritorio"] = {"measured_frames": 750, "block": block, "zeros": 0}
        if scenario == "boundary" and t == 120:
            rows["escritorio"] = None
        if scenario == "eof" and t >= 240:
            rows["escritorio"] = None
        if scenario == "three" and t in (3, 77):
            rows["escritorio"] = None
        if scenario == "too_long" and 150 <= t <= 161:
            rows["escritorio"] = None
        if scenario == "changed" and t == 155:
            rows["escritorio"]["zeros"] = 1
        if t == 154:
            rows["escritorio"] = None
            if scenario == "mute":
                dev.registers["GPI_READ_VALUES"] = (0, 1, 1)
            if scenario == "aging":
                audio.ports["living"]["age_ms"] = 2000
            if scenario == "frozen":
                audio.ports["escritorio"]["frames"] -= 12
            if scenario == "clip":
                audio.ports["escritorio"]["signal_faults"]["clipping"] = 1
            if scenario == "failed":
                audio.ports["hall"]["failed"] = 1
            if scenario == "other_missing":
                rows.pop("hall")

    def delta(w, a, b, raw):
        assert raw
        if b["block"] != a["block"] + 1:
            raise ValueError
        edges.append(clock[0])
        return dict(measured_frames=750, paired_frames=750, raw_unit=b["block"])

    tick(0)
    calls = [0]
    old = watch.coverage_snapshot

    def snapshot(*args, **kwargs):
        calls[0] += 1
        if scenario == "opening" and calls[0] == 5:
            return {**rows, "escritorio": None}
        return old(*args, **kwargs)

    watch.coverage_snapshot = snapshot

    def permitted():
        return not (scenario == "withdrawal" and clock[0] == 154)

    monkeypatch.setattr(trial, "device", devices)
    monkeypatch.setattr(
        trial, "time", SimpleNamespace(monotonic=lambda: clock[0], sleep=lambda t: None)
    )
    monkeypatch.setattr(
        trial, "_observe", partial(trial._observe, now=lambda: clock[0], wait=tick)
    )
    monkeypatch.setattr(trial.monitor, "delta", delta)
    run = partial(
        trial.measure,
        watch,
        audio,
        [],
        "escritorio",
        profile,
        2,
        permitted,
        bracketed=scenario != "disabled",
    )
    if scenario in ("one", "three"):
        out = run()
        assert out["schema"] == "xvf-right-hf110-v5"
        assert out["target_bracketed_polls"] == (3 if scenario == "three" else 1)
        assert out["other_room_unavailable_polls"] == 0
        assert out["counts"] == dict(
            measured_frames=1500, paired_frames=1500, raw_unit=7
        )
        assert edges == [60, 120, 180, 240]
    else:
        with pytest.raises(ValueError):
            run()
    assert dev.route == trial._REF
    assert dev.writes == (
        []
        if profile == "reference"
        else [bytes(trial._PROFILES[profile]), bytes(trial._REF)]
    )


@pytest.mark.parametrize(
    "option,count", [(1, 2), (None, 2), (0, 10), (True, 10), (True, 20)]
)
def test_observation_must_be_bounded_and_explicit(option, count):
    with pytest.raises(ValueError):
        trial.measure(None, None, None, "living", "fast", count, None, bracketed=option)
