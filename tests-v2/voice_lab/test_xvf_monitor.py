"""HF13. Artificial protobufs, an in-memory local channel and a virtual clock."""

from collections import Counter
from contextlib import contextmanager, nullcontext
from functools import cache
from io import BytesIO
import json
from pathlib import Path
import runpy
import sys
from types import SimpleNamespace

import pytest

import xvf_monitor as lab

# Reuse the synthetic encoders and the actual deployed watch parser. Neither
# script is run as __main__. No USB or gRPC package is needed.
wire = SimpleNamespace(
    **runpy.run_path(
        str(Path(__file__).resolve().parents[1] / "smoke/test_watch_audio.py")
    )
)
watch = wire.watch
SECRET = "private-sentinel"
RAW = (100, 26, 10, 20, 10, 0, 1400, 900, 300, 1800, 900, 500, 330, 204, 130, 270)


def _values(counts):
    return b"".join(wire.field(tag, n) for tag, n in enumerate(counts, 1) if n)


@cache
def _payload(m, raw, *, sustained=None, early=None, soft=None, physical=None):
    """Scale realistic, nonzero HF9 and HF12 cumulative measurements."""

    def times(*values):
        return tuple(v * m for v in values)

    floor = _values(times(750, 126, 26, 1, 20, 4, 1))
    groups = [
        sustained or times(2, 1, 0),
        early or times(3, 1, 0),
        times(500, 300, 100),
    ]
    if raw:
        groups.extend([soft or times(20, 14, 2), physical or times(*RAW)])
    for tag, values in enumerate(groups, 8):
        floor += wire.field(tag, _values(values))
    return wire.coverage(750 * m) + wire.field(12, floor)


def _block(m, raw, **kw):
    return watch.coverage_block(_payload(m, raw, **kw), soft=not raw, raw_pairs=raw)


class Rig:
    BASE_FIELDS = (
        "windows",
        "samples",
        "paired_frames",
        "measured_frames",
        "low_frames",
    )
    RAW_FIELDS = ("raw_peer_varying",)

    def __init__(self, raw=True):
        self.raw = raw
        self.now = 0.0
        self.first = 1
        self.period = 60
        self.polls = Counter()
        self.denied = None
        self.entered = self.closed = self.summaries = 0
        self.times = []
        self.fault = None

    def wait(self, seconds):
        assert seconds >= 0
        self.now += seconds

    def at(self):
        return (
            1
            if self.now < self.first
            else 2 + int((self.now - self.first) // self.period)
        )

    def fetch(self):
        return _block(self.at(), self.raw)

    def read(self):
        self.times.append(self.now)
        if self.fault == "usb" and len(self.times) == 29:
            raise OSError(SECRET)
        return (SECRET, len(self.times))

    @contextmanager
    def connect(self):
        self.entered += 1
        try:
            yield self.read
        finally:
            self.closed += 1
        if self.fault == "close":
            raise RuntimeError(SECRET)

    def summarize(self, windows, *, raw):
        self.summaries += 1
        assert raw is self.raw and self.closed == 1
        for i, (delta, samples) in enumerate(windows):
            assert delta == _block(1, raw)
            assert samples == [(SECRET, 28 * i + j) for j in range(1, 29)]
        if self.fault == "contrast":
            raise ValueError(SECRET)
        result = dict(windows=len(windows), samples=sum(len(s) for _, s in windows))
        for key in self.BASE_FIELDS[2:] + (self.RAW_FIELDS if raw else ()):
            result[key] = sum(d[key] for d, _ in windows)
        return result

    def unary_unary(self, path):
        if path == "/nexa.v1.AudioService/GetHealth":
            return self.health
        assert path == "/nexa.v1.AudioService/GetMicrophones"
        return self.coverage

    def health(self, request, *, timeout, wait_for_ready):
        assert request == b"" and timeout == 1 and not wait_for_ready
        return wire.health(b"nexa-audiod", ms=1000 + int(self.now * 1000))

    def coverage(self, request, *, timeout, wait_for_ready, metadata):
        assert request == b"" and timeout == 2 and not wait_for_ready
        assert metadata == (("x-nexa-probe-coverage", "hf12" if self.raw else "hf9"),)
        self.polls[self.now] += 1
        denied = self.denied == (self.now, self.polls[self.now])
        block = wire.field(18, _payload(self.at(), self.raw))
        return b"".join(
            wire.mic(name, more=b"" if denied and name == b"hall" else block)
            for name in watch.ROOMS
        )

    def run(self, count=2):
        return lab.measure(
            watch,
            self,
            self.fetch,
            self.connect,
            raw=self.raw,
            count=count,
            now=lambda: self.now,
            wait=self.wait,
        )


def _cli(rig, monkeypatch):
    def channel(path, *, options):
        assert path == f"unix:///run/user/{lab.os.getuid()}/nexa/audio.sock"
        assert ("grpc.default_authority", "localhost") in options
        return nullcontext(rig)

    def path(name):
        if name == "/etc/nexa/rooms.toml":
            return SimpleNamespace(
                open=lambda mode: BytesIO(b'test="private-sentinel"')
            )
        assert name == "/run/user"
        return Path(name)

    def desk(config):
        assert config == {"test": SECRET}
        return rig.connect()

    run = lab.measure

    def measured(*args, **kwargs):
        return run(*args, **kwargs, now=lambda: rig.now, wait=rig.wait)

    for name, module in (
        ("grpc", SimpleNamespace(insecure_channel=channel)),
        ("watch_audio", watch),
        ("xvf_contrast", rig),
        ("xvf_beam", SimpleNamespace(desk=desk)),
    ):
        monkeypatch.setitem(sys.modules, name, module)
    monkeypatch.setattr(lab, "Path", path)
    monkeypatch.setattr(lab, "measure", measured)
    return lab.main(["hf12" if rig.raw else "hf9", "2"])


@pytest.mark.parametrize("raw", [False, True])
def test_only_two_complete_minutes_project_after_the_last_grant_check(
    raw, monkeypatch, capsys
):
    rig = Rig(raw)
    assert _cli(rig, monkeypatch) == 0
    out, err = capsys.readouterr()
    expected = dict(
        windows=2, samples=56, paired_frames=1500, measured_frames=1500, low_frames=252
    )
    if raw:
        expected.update(raw_peer_varying=3600)
    assert json.loads(out) == dict(
        schema="nexa-xvf-interval-counts-v1",
        mode="hf12" if raw else "hf9",
        counters=expected,
        speech_identified=False,
        device_fault_confirmed=False,
        production_authorized_by_report=False,
    )
    assert not err and "private" not in out and out.count("\n") == 1
    assert rig.entered == rig.closed == rig.summaries == 1
    assert rig.times == [start + 2 * i for start in (1, 61) for i in range(1, 29)]
    assert rig.now == 121 and rig.polls[121] == 2
    assert all(rig.polls[t] == 2 for t in rig.times)


@pytest.mark.parametrize(
    "when,opened,read,summed",
    [
        ((0, 1), 0, 0, 0),
        ((1, 2), 0, 0, 0),
        ((3, 1), 1, 0, 0),
        ((3, 2), 1, 1, 0),
        ((63, 1), 1, 28, 0),
        ((117, 2), 1, 56, 0),
        ((121, 2), 1, 56, 1),
    ],
)
def test_grant_missing_in_one_room_discards_everything_without_retry(
    when, opened, read, summed, monkeypatch, capsys
):
    rig = Rig()
    rig.denied = when
    assert _cli(rig, monkeypatch) == 1
    assert rig.now == when[0] and rig.polls[rig.now] == when[1]
    assert rig.entered == rig.closed == opened
    assert len(rig.times) == read and rig.summaries == summed
    assert capsys.readouterr() == ("", "")


@pytest.mark.parametrize(
    "fault,n,summed", [("usb", 29, 0), ("close", 56, 0), ("contrast", 56, 1)]
)
def test_late_private_errors_leave_no_output_or_open_device(
    fault, n, summed, monkeypatch, capsys
):
    rig = Rig(False)
    rig.fault = fault
    assert _cli(rig, monkeypatch) == 1
    assert (
        rig.entered == rig.closed == 1
        and len(rig.times) == n
        and rig.summaries == summed
    )
    assert capsys.readouterr() == ("", "")


@pytest.mark.parametrize("period", [58, 64])
def test_time_envelope_is_inclusive_and_resets_for_the_next_block(period):
    rig = Rig()
    rig.period = period
    assert rig.run()["counters"]["windows"] == 2
    assert rig.now == 1 + period * 2
    assert rig.times[28] == 1 + period + 2


@pytest.mark.parametrize(
    "first,period,opened,n",
    [(65, 60, 0, 0), (1, 57, 1, 28), (1, 65, 1, 28), (1, 3, 1, 1)],
)
def test_stale_early_and_mid_read_boundaries_are_not_repaired(first, period, opened, n):
    rig = Rig()
    rig.first, rig.period = first, period
    with pytest.raises(ValueError, match="^hf13_invalid$"):
        rig.run()
    assert (
        rig.entered == rig.closed == opened
        and len(rig.times) == n
        and not rig.summaries
    )


@pytest.mark.parametrize(
    "post,latency,allowed",
    [(False, 0.79, True), (False, 0.8, False), (True, 1.69, True), (True, 1.7, False)],
)
def test_access_deadline_is_exclusive_at_either_side(post, latency, allowed):
    rig = Rig()
    fetch = rig.fetch

    def delayed():
        if rig.now == 3 and bool(rig.times) == post:
            rig.wait(latency)
        return fetch()

    rig.fetch = delayed
    if allowed:
        assert rig.run()["counters"]["samples"] == 56
    else:
        with pytest.raises(ValueError, match="^hf13_invalid$"):
            rig.run()
        assert len(rig.times) == int(post)
        assert rig.closed == 1 and rig.summaries == 0


@pytest.mark.parametrize(
    "fault",
    [
        "offline",
        "reset",
        "reboot",
        "capture_xruns",
        "ring_overruns",
        "watchdog_reboots",
    ],
)
def test_health_discontinuity_stops_before_the_next_private_fetch(fault):
    rig = Rig()
    if fault == "offline":
        health = wire.health(b"nexa-audiod", ms=3000, state=2)
    elif fault in ("reset", "reboot"):
        health = wire.health(b"nexa-audiod", ms=0 if fault == "reset" else 1999)
    else:
        health = wire.health(
            b"nexa-audiod", ms=3000, omit=fault, extra=f"; {fault}=99".encode()
        )
    normal = rig.health
    rig.health = lambda *a, **kw: normal(*a, **kw) if rig.now < 2 else health
    fetch = lab.probes(watch, rig, True)
    assert fetch() == _block(1, True)
    rig.now = 1
    assert fetch() == _block(2, True)
    rig.now = 2
    with pytest.raises(ValueError, match="^hf13_invalid$"):
        fetch()
    assert not rig.polls[2]


@pytest.mark.parametrize(
    "field,value",
    [
        ("windows", 3),
        ("samples", 55),
        ("paired_frames", 1499),
        ("measured_frames", 1501),
        ("low_frames", True),
        ("low_frames", 0.0),
        ("low_frames", -1),
        ("low_frames", 6001),
        ("raw_peer_varying", 0),
        ("private", SECRET),
    ],
)
def test_invalid_summary_after_complete_measurement_emits_nothing(
    field, value, monkeypatch, capsys
):
    rig = Rig(False)
    summary = rig.summarize

    def malformed(*args, **kwargs):
        return summary(*args, **kwargs) | {field: value}

    rig.summarize = malformed
    assert _cli(rig, monkeypatch) == 1
    assert rig.summaries == rig.closed == 1 and len(rig.times) == 56
    assert capsys.readouterr() == ("", "")


@pytest.mark.parametrize("field,value", [(5, 300), (6, 4100)])
def test_raw_interval_must_be_feasible_even_when_both_snapshots_are_valid(field, value):
    # 300 mismatches can fit two minutes, not this delta. Similarly 4100
    # varying subblocks would leave 2700 for just 650 nonzero frames.
    altered = [v * 2 for v in RAW]
    altered[field] = value
    left = _block(1, True)
    right = _block(2, True, physical=tuple(altered))
    assert all(right[k] >= n for k, n in left.items())
    assert lab.delta(watch, left, _block(2, True), True) == left
    with pytest.raises(ValueError):
        lab.delta(watch, left, right, True)


@pytest.mark.parametrize(
    "field,value",
    [
        ("measured_frames", 2250),
        ("paired_frames", 1499),
        ("runs", 0),
        ("peer_raised", 22),
        ("soft_peer_raised", 350),
        ("soft_frames", 1125),
        ("early_assessed", True),
        ("speech_like", 1 << 64),
    ],
)
def test_interval_and_counter_contract_rejects_changed_shape_or_ranges(field, value):
    left = _block(1, False)
    right = _block(2, False)
    assert lab.delta(watch, left, right, False) == left
    with pytest.raises(ValueError, match="^hf13_invalid$"):
        lab.delta(watch, left, right | {field: value}, False)


@pytest.mark.parametrize(
    "prefix,kwargs",
    [
        ("", dict(sustained=(4, 4, 1))),
        ("early_", dict(early=(6, 5, 1))),
        ("soft_", dict(soft=(40, 35, 3))),
    ],
)
def test_one_pending_assessment_can_finish_after_the_snapshot(prefix, kwargs):
    # coverage/peer.rs updates assessed and speech_like together. The
    # opportunity can already have been counted in a prior closed snapshot.
    result = lab.delta(watch, _block(1, True), _block(2, True, **kwargs), True)
    assert result[prefix + "assessed"] == 1 + result[prefix + "opportunities"]
    assert result[prefix + "speech_like"] == 1


@pytest.mark.parametrize(
    "raw,count", [(1, 2), (False, 2.0), (True, True), (True, 1), (False, 21)]
)
def test_invalid_budget_never_starts_a_measurement(raw, count):
    def forbidden(*args):
        pytest.fail("invalid budget must precede all access")

    with pytest.raises(ValueError, match="^hf13_invalid$"):
        lab.measure(
            watch,
            None,
            forbidden,
            forbidden,
            now=forbidden,
            wait=forbidden,
            raw=raw,
            count=count,
        )


def test_maximum_budget_uses_full_minutes_and_a_single_reader():
    rig = Rig()
    counters = rig.run(20)["counters"]
    assert counters["measured_frames"] == 15000
    assert counters["samples"] == len(rig.times) == 560
    assert rig.now == 1201 and rig.entered == rig.closed == rig.summaries == 1


@pytest.mark.parametrize(
    "raw,band,prefix,valid",
    [
        (False, "sustained", "", (4, 1, 0)),
        (False, "early", "early_", (6, 1, 0)),
        (True, "sustained", "", (4, 1, 0)),
        (True, "early", "early_", (6, 1, 0)),
        (True, "soft", "soft_", (40, 14, 2)),
    ],
)
def test_new_positive_without_an_assessment_is_not_a_valid_delta(
    raw, band, prefix, valid
):
    # Rust increments assessed and speech_like under one lock, even if the
    # opportunity belongs to an earlier block. Both endpoints pass watch.
    left = _block(1, raw)
    right = _block(2, raw, **{band: valid})
    good = lab.delta(watch, left, right, raw)
    assert good[prefix + "speech_like"] == good[prefix + "assessed"] == 0
    impossible = (*valid[:2], valid[2] + 1)
    bad = _block(2, raw, **{band: impossible})
    assert bad == right | {prefix + "speech_like": left[prefix + "speech_like"] + 1}
    with pytest.raises(ValueError):
        lab.delta(watch, left, bad, raw)
