"""Only invented status reports and clocks. No ALSA handle or device access."""

from importlib.util import module_from_spec, spec_from_file_location
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

SPEC = spec_from_file_location(
    "clock_probe",
    Path(__file__).resolve().parents[2] / "deploy/nexa/watch_capture_clocks.py",
)
w = module_from_spec(SPEC)
SPEC.loader.exec_module(w)
BASE = 2_000_000_000_000_000
D = w.Device("living", Path("mock"), "private-port", 12345, BASE)


def raw(hw, **differences):
    fields = dict(
        state="RUNNING",
        owner_pid=D.owner,
        trigger_time="2000000.000000000",
        tstamp="0.000000000",
        hw_ptr=hw,
        appl_ptr=hw - 80,
        avail=80,
        delay=96,
    )
    values = {**fields, **differences}
    return "-----\n" + "".join(f"{k:16} : {v}\n" for k, v in values.items())


def test_params_and_strict_fields():
    hw = dict(
        access="RW_INTERLEAVED",
        format="S16_LE",
        channels="2",
        rate="16000 (16000/1)",
        period_size="320",
        buffer_size="5120",
    )
    sw = dict(tstamp_mode="NONE")
    w.validate_params(hw, sw)
    for key in hw:
        with pytest.raises(w.Invalid):
            w.validate_params({**hw, key: "other"}, sw)
    with pytest.raises(w.Invalid):
        w.validate_params(hw, dict(tstamp_mode="1"))
    for fields in ("k: 2\nk: 3", "unknown", ": 3", "k:"):
        with pytest.raises(w.Invalid):
            w.fields(fields)


@pytest.mark.parametrize(
    "bad",
    [
        dict(owner_pid=2),
        dict(trigger_time="2000000.000000010"),
        dict(state="XRUN"),
        dict(delay=-1),
        dict(delay=6000),
        dict(avail=81),
        dict(avail="１２"),
        dict(appl_ptr=-1),
        dict(tstamp="1.000000000"),
        dict(trigger_time="2000000.0"),
        dict(trigger_time="2000000.00000000x"),
        dict(appl_ptr=0, avail=16000),
    ],
)
def test_malformed_or_changed_report_is_not_a_slope(bad):
    with pytest.raises(w.Invalid):
        w.sample(D, BASE, BASE + 100, raw(16000, **bad), None)


def test_observation_bounds_and_regressions():
    t = BASE + w.SECOND
    a = w.sample(D, t - 10, t + 20, raw(16000), None)
    assert (a.read_ns, a.residual) == (30, -5)
    for left, right, hw in (
        (t, t, 16100),
        (t + 10, t + 15, 15999),
        (t + 100, t + 90, 17000),
        (t + 20, t + 20 + 10000001, 18000),
    ):
        with pytest.raises(w.Invalid):
            w.sample(D, left, right, raw(hw), a)
    with pytest.raises(w.Invalid, match="reversed"):
        w.sample(D, t + 500, t + 600, raw(16001, appl_ptr=15919, avail=82), a)


def test_drift_and_pair_sign_are_independent_of_the_offset():
    xs = [BASE + i * w.STEP_NS for i in range(6001)]
    data = {}
    for j, room in enumerate(w.ROOMS):
        ppm = (20, 0, -25, 12)[j]
        data[room] = [
            w.Point(
                x + 300 * j,
                300,
                3200 * i,
                3200 * i,
                0,
                16,
                158000000 + j * 4000000 + 200 * i * ppm,
            )
            for i, x in enumerate(xs)
        ]
    d = w.summary(data)
    for label, expected in zip(w.ROOMS, (20, 0, -25, 12), strict=True):
        row = d["rooms"][label]
        assert row["rate_ppm"] == expected
        assert row["projected_7s_us"] == expected * 7
        assert row["absolute_error_ns"]["max"] == 0
    assert len(d["pairs"]) == 6
    assert d["pairs"]["escritorio-living"]["rate_ppm"] == 20
    assert d["pairs"]["cocina-hall"]["rate_ppm"] == -37
    assert d["pairs"]["living-hall"]["max_spacing_ns"] == 600
    assert d["pairs"]["escritorio-cocina"]["change_ns"] == 45009000
    data["hall"].pop()
    with pytest.raises(w.Invalid, match="series"):
        w.summary(data)


def test_fixed_window_and_percentiles():
    assert w.q(range(1, 101)) == dict(p50=50, p95=95, p99=99, max=100)
    for k in (150, 6000):
        assert w.offset(0, k) == 0 and w.offset(k, k) == k * w.STEP_NS
        assert all(
            abs(w.offset(i, k) - w.STEP_NS * i) < 17_000_000 for i in range(1, k)
        )
    with pytest.raises(w.Invalid):
        w.fit([0] * 150, [0] * 150)
    with pytest.raises(w.Invalid):
        w.fit(list(range(150)), [0] * 149)


def setup_observation(monkeypatch, fail=None):
    now = BASE + w.SECOND
    order = []

    class PathDouble:
        def __init__(self, room):
            self.room = room

        def read_text(self):
            nonlocal now
            count = (now - BASE) // w.SAMPLE_NS
            now += 3_000_000 if fail == "round" else 1000
            order.append(self.room)
            return raw(count)

    def sleep(v):
        nonlocal now
        now += round(v * w.SECOND) + (100_000_000 if fail == "late" else 0)

    devices = tuple(D._replace(room=room, status=PathDouble(room)) for room in w.ROOMS)
    ends = iter([(88, devices), (89 if fail == "changed" else 88, devices)])
    monkeypatch.setattr(w, "resolve", lambda: next(ends))
    monkeypatch.setattr(
        w, "time", SimpleNamespace(sleep=sleep, monotonic_ns=lambda: now)
    )
    return order


def test_observe_outputs_only_aggregates(monkeypatch, capsys):
    order = setup_observation(monkeypatch)
    assert w.main(["30"]) == 0
    report = capsys.readouterr()
    assert report.err == ""
    assert not any(
        tag in report.out
        for tag in [
            "private-port",
            "mock",
            "owner",
            "appl_ptr",
            "trigger_time",
            "hw_ptr",
        ]
    )
    s = json.loads(report.out)
    assert s["rounds"] == 151 and s["seconds"] == 30
    assert s["production_authorized_by_report"] is False
    assert s["round_ns"]["max"] == 4000 and s["start_lateness_ns"]["max"] == 0
    assert len(order) == 604 and order[::4][:8] == list(w.ROOMS) * 2
    assert set(s["rooms"]) == set(w.ROOMS) and len(s["pairs"]) == 6


@pytest.mark.parametrize("why", ["changed", "late", "round"])
def test_no_partial_observation(why, monkeypatch, capsys):
    setup_observation(monkeypatch, why)
    assert w.main(["30"]) == 1
    result = capsys.readouterr()
    assert result.out == "" and result.err == f"PR9 {why}\n"


def test_cli_errors_are_discrete(monkeypatch, capsys):
    def bad():
        raise KeyError("private")

    monkeypatch.setattr(w, "resolve", bad)
    for args in ([], ["0"], ["31"], ["30", "1200"], ["30"]):
        assert w.main(args) == 1
        result = capsys.readouterr()
        assert not result.out
        assert result.err in ("PR9 incomplete\n", "PR9 arguments\n")
