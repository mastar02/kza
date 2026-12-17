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


HW = dict(
    access="RW_INTERLEAVED",
    format="S16_LE",
    channels="2",
    rate="16000 (16000/1)",
    period_size="320",
    buffer_size="5120",
)


def test_params_and_strict_fields():
    hw = HW.copy()
    sw = dict(tstamp_mode="NONE")
    w.validate_params(hw, sw)
    for key in hw:
        with pytest.raises(w.Invalid):
            w.validate_params({**hw, key: "other"}, sw)
        with pytest.raises(w.Invalid, match="^format$"):
            w.validate_params({k: v for k, v in hw.items() if k != key}, sw)
    with pytest.raises(w.Invalid):
        w.validate_params(hw, dict(tstamp_mode="1"))
    with pytest.raises(w.Invalid, match="^format$"):
        w.validate_params(hw, {})
    for fields in ("k: 2\nk: 3", "unknown", ": 3", "k:"):
        with pytest.raises(w.Invalid):
            w.fields(fields)


@pytest.mark.parametrize(
    "key,code",
    [
        *((k, "capture") for k in ("owner_pid", "tstamp", "trigger_time", "state")),
        *((k, "levels") for k in ("hw_ptr", "appl_ptr", "avail", "delay")),
    ],
)
def test_truncated_status_is_rejected_by_sample(key, code):
    lines = [s for s in raw(16000).splitlines() if not s.startswith(key)]
    with pytest.raises(w.Invalid, match=f"^{code}$"):
        w.sample(D, BASE, BASE, "\n".join(lines), None)


@pytest.fixture
def topology(tmp_path, monkeypatch):
    def fake_path(name):
        assert name in (
            "/etc/nexa/rooms.toml",
            "/sys/class/sound",
            "/proc/asound",
            "/proc",
        )
        return tmp_path / name[1:]

    service = SimpleNamespace(pid=4321)

    def main_pid(command, **options):
        assert command == [
            "systemctl",
            "--user",
            "show",
            "-p",
            "MainPID",
            "--value",
            "nexa-audiod.service",
        ]
        assert options == dict(text=True, timeout=3, stderr=w.subprocess.DEVNULL)
        return f"{service.pid}\n"

    monkeypatch.setattr(w, "Path", fake_path)
    monkeypatch.setattr(w.subprocess, "check_output", main_pid)
    rooms = fake_path("/etc/nexa/rooms.toml")
    rooms.parent.mkdir(parents=True)
    rooms.write_text(
        "".join(
            f'[[rooms]]\nroom_id="{room}"\nmic_usb_port="usb-{i}"\n'
            for i, room in reversed(list(enumerate(w.ROOMS)))
        )
    )
    sound = fake_path("/sys/class/sound")
    tasks = fake_path("/proc") / str(service.pid) / "task"

    def install(index, port, owner):
        card = f"card{index}"
        path = sound / card
        path.mkdir(parents=True)
        device = tmp_path / "usb" / port / f"{port}:1.0"
        device.mkdir(parents=True, exist_ok=True)
        (path / "device").symlink_to(device, target_is_directory=True)
        d = fake_path("/proc/asound") / card
        sub = d / "pcm0c/sub0"
        sub.mkdir(parents=True)
        (d / "stream0").write_text("synthetic XVF3800\n")
        (sub / "hw_params").write_text("".join(f"{k}: {v}\n" for k, v in HW.items()))
        (sub / "sw_params").write_text("tstamp_mode: NONE\n")
        (sub / "status").write_text(raw(16000, owner_pid=owner))
        (tasks / str(owner)).mkdir(parents=True, exist_ok=True)
        return d

    cards = [install(i, f"usb-{i}", D.owner + i) for i in range(4)]
    return SimpleNamespace(
        service=service,
        rooms=rooms,
        sound=sound,
        tasks=tasks,
        install=install,
        cards=cards,
    )


def test_resolve_skips_only_unrelated_cards_and_orders_by_room(topology):
    t = topology
    (t.sound / "card5").mkdir()
    (t.sound / "card6").mkdir()
    (t.sound / "card6/device").symlink_to(t.sound / "gone")
    other = t.install(7, "unrelated", 22)
    (other / "stream0").unlink()
    # A directory whose suffix isn't numeric must not shadow a valid card.
    (t.sound / "card2extra").symlink_to(t.sound / "card2", target_is_directory=True)
    pid, devices = w.resolve()
    assert pid == t.service.pid
    assert devices == tuple(
        w.Device(room, t.cards[i] / "pcm0c/sub0/status", f"usb-{i}", D.owner + i, BASE)
        for i, room in enumerate(w.ROOMS)
    )
    (t.sound / "card2/device").unlink()
    with pytest.raises(w.Invalid, match="^topology$"):
        w.resolve()


@pytest.mark.parametrize(
    "code", ["rooms", "service", "model", "owner", "duplicate", "topology"]
)
def test_resolve_requires_every_binding(topology, code):
    t = topology
    assert len(w.resolve()[1]) == 4
    if code == "rooms":
        t.rooms.write_text(t.rooms.read_text().replace("usb-0", "usb-1"))
    elif code == "service":
        t.service.pid = 0
    elif code == "model":
        (t.cards[1] / "stream0").write_text("other\n")
    elif code == "owner":
        (t.tasks / str(D.owner)).rmdir()
    elif code == "duplicate":
        t.install(7, "usb-2", 22)
    else:
        (t.cards[1] / "pcm0c/sub0/status").write_text(raw(16000))
    with pytest.raises(w.Invalid, match=f"^{code}$"):
        w.resolve()


def test_missing_file_on_a_selected_card_is_not_skipped(topology, capsys):
    (topology.cards[1] / "stream0").unlink()
    assert w.main(["30"]) == 1
    output = capsys.readouterr()
    assert not output.out and output.err == "PR9 incomplete\n"


def test_unknown_card_with_unreadable_parent_cannot_be_assumed_absent(
    topology, monkeypatch, capsys
):
    blocked = topology.sound / "card5/device"
    blocked.parent.mkdir()
    original = Path.resolve

    def resolve(path, *args, **kwargs):
        if path == blocked:
            raise PermissionError("/private/canary")
        return original(path, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(Path, "resolve", resolve)
        # Do not enter the timed loop if the error was silently swallowed.
        with pytest.raises(PermissionError):
            w.resolve()
        assert w.main(["30"]) == 1
    output = capsys.readouterr()
    assert not output.out and output.err == "PR9 incomplete\n"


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
    with pytest.raises(w.Invalid, match="^short$"):
        w.q([])
    for k in (150, 6000):
        assert w.offset(0, k) == 0 and w.offset(k, k) == k * w.STEP_NS
        assert all(
            abs(w.offset(i, k) - w.STEP_NS * i) < 17_000_000 for i in range(1, k)
        )
    with pytest.raises(w.Invalid):
        w.fit([0] * 150, [0] * 150)
    with pytest.raises(w.Invalid):
        w.fit(list(range(150)), [0] * 149)


def setup_observation(monkeypatch, fail=None, reading=None, *, read_ns=1000):
    now = BASE + w.SECOND
    order = []

    class PathDouble:
        def __init__(self, room):
            self.room = room

        def read_text(self):
            nonlocal now
            count = (now - BASE) // w.SAMPLE_NS
            now += 3_000_000 if fail == "round" else read_ns
            order.append(self.room)
            index = (len(order) - 1) // 4
            return raw(count) if reading is None else reading(self.room, index, count)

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


def scalars(value):
    if isinstance(value, dict):
        for item in value.values():
            yield from scalars(item)
    elif isinstance(value, list):
        for item in value:
            yield from scalars(item)
    else:
        yield value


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
    assert set(s) == set(
        "schema rounds seconds nominal_hz trigger_spread_ns start_lateness_ns "
        "round_ns production_authorized_by_report rooms pairs counter_anomaly".split()
    )
    curve = set(
        "span_ns rate_ppm projected_7s_us first_ns last_ns change_ns absolute_error_ns".split()
    )
    room_fields = curve | set(
        "hw_delta app_delta read_ns delay_frames available_frames nonadvancing "
        "app_nonadvancing delay_below_available counter_alerts hw_jump_steps "
        "app_jump_steps pointer_rereads max_reread_skew_frames".split()
    )
    for pair in s["pairs"].values():
        assert set(pair) == curve | {"max_spacing_ns", "counter_anomaly"}
    for room in s["rooms"].values():
        assert set(room) == room_fields
    for row in (s, *s["rooms"].values(), *s["pairs"].values()):
        for key, values in row.items():
            if key in {"rooms", "pairs"} or not isinstance(values, dict):
                continue
            assert set(values) == {"p50", "p95", "p99", "max"}
            assert all(type(value) is int for value in values.values())
    assert {D.owner, str(D.owner), BASE, str(BASE), "2000000.000000000"}.isdisjoint(
        scalars(s)
    )
    assert s["schema"] == "nexa-alsa-counters-v3"
    for row in s["rooms"].values():
        assert row["pointer_rereads"] == row["max_reread_skew_frames"] == 0
    assert s["counter_anomaly"] is False
    assert s["rounds"] == 151 and s["seconds"] == 30
    assert s["production_authorized_by_report"] is False
    assert s["round_ns"]["max"] == 4000 and s["start_lateness_ns"]["max"] == 0
    assert len(order) == 604 and order[::4][:8] == list(w.ROOMS) * 2
    assert set(s["rooms"]) == set(w.ROOMS) and len(s["pairs"]) == 6


def test_long_cli_uses_real_sample_quantization_for_drift_and_pairs(
    monkeypatch, capsys
):
    def drift(room, index, count):
        # One extra/missing sample per 3200 nominal, plus phase and read jitter.
        gain = {"escritorio": 1, "cocina": -1}.get(room, 0)
        return raw(count + gain * index)

    order = setup_observation(monkeypatch, reading=drift)
    assert w.main(["1200"]) == 0
    result = capsys.readouterr()
    assert not result.err
    s = json.loads(result.out)
    assert s["rounds"] == 6001 and len(order) == 24004
    assert s["counter_anomaly"] is False
    for room, gain in zip(w.ROOMS, (1, 0, -1, 0), strict=True):
        row = s["rooms"][room]
        assert row["rate_ppm"] == pytest.approx(gain * 312.5, abs=0.1)
        assert row["app_delta"] == row["hw_delta"] == (3200 + gain) * 6000
        assert row["nonadvancing"] == row["app_nonadvancing"] == 0
        assert not row["counter_alerts"]
    assert s["pairs"]["escritorio-cocina"]["rate_ppm"] == pytest.approx(625, abs=0.1)
    assert s["pairs"]["cocina-hall"]["rate_ppm"] == pytest.approx(-312.5, abs=0.1)


@pytest.mark.parametrize("issue", ["stalled", "slow", "fast"])
def test_anomaly_is_retained_and_marks_only_affected_pairs(monkeypatch, capsys, issue):
    def reading(room, index, count):
        if room == "living":
            count = {"stalled": 16000, "slow": count // 2, "fast": count * 2}[issue]
        return raw(count)

    setup_observation(monkeypatch, reading=reading)
    assert w.main(["30"]) == 2
    result = capsys.readouterr()
    assert result.err == "PR9 counter_anomaly\n"
    s = json.loads(result.out)
    assert s["rounds"] == 151 and s["counter_anomaly"] is True
    assert s["production_authorized_by_report"] is False
    assert len(s["rooms"]) == 4 and len(s["pairs"]) == 6
    for room, row in s["rooms"].items():
        expected = [f"app_{issue}", f"hw_{issue}"] if room == "living" else []
        assert row["counter_alerts"] == expected
    for pair, row in s["pairs"].items():
        assert row["counter_anomaly"] is ("living" in pair.split("-"))
    if issue == "stalled":
        row = s["rooms"]["living"]
        assert row["nonadvancing"] == row["app_nonadvancing"] == 150
        assert row["hw_delta"] == row["app_delta"] == 0
        assert row["rate_ppm"] == -1_000_000
        assert row["absolute_error_ns"]["max"] == 0


def test_an_isolated_pause_jump_or_small_delay_is_descriptive(monkeypatch):
    previous = None

    def reading(room, index, count):
        nonlocal previous
        if room != "hall":
            return raw(count)
        if index == 40:
            count = previous
        if index >= 88:
            count += w.BUFFER * 2
        previous = count
        return raw(count, delay=0 if index == 80 else 96)

    setup_observation(monkeypatch, reading=reading)
    report = w.observe(30)
    row = report["rooms"]["hall"]
    assert row["nonadvancing"] == row["app_nonadvancing"] == 1
    assert row["delay_below_available"] == 1
    assert row["hw_jump_steps"] == row["app_jump_steps"] == 1
    assert row["hw_delta"] == 30 * w.RATE + 2 * w.BUFFER
    assert report["counter_anomaly"] is False


@pytest.mark.parametrize(
    "direction,which,alert", [(1, "hw", "hw_fast"), (-1, "app", "app_slow")]
)
def test_counter_limit_uses_each_measured_span_and_strict_buffer_bound(
    direction, which, alert
):
    # Each five-step window takes slightly more or less than one second.
    # The other counter differs by exactly one buffer, never beyond it.
    trace = []
    for i in range(11):
        nominal = 16000 + i * (3200 + direction * 20)
        clock = BASE + nominal * w.SAMPLE_NS
        hw = nominal + direction * (i * (w.BUFFER + (which == "hw")) // 5)
        app = nominal - 80 + direction * (i * (w.BUFFER + (which == "app")) // 5)
        report = raw(hw, appl_ptr=app, avail=hw - app)
        trace.append(w.sample(D, clock, clock, report, trace[-1] if trace else None))
    assert w.progress(trace[:-1])["counter_alerts"] == []
    assert w.progress(trace) == dict(
        hw_jump_steps=0, app_jump_steps=0, counter_alerts=[alert]
    )


@pytest.mark.parametrize("why", ["changed", "late", "round"])
def test_no_partial_observation(why, monkeypatch, capsys):
    setup_observation(monkeypatch, why)
    assert w.main(["30"]) == 1
    result = capsys.readouterr()
    assert result.out == "" and result.err == f"PR9 {why}\n"


@pytest.mark.parametrize("issue", ["reopened", "levels", "reversed", "incomplete"])
def test_failure_in_the_middle_does_not_publish_a_partial_report(
    monkeypatch, capsys, issue
):
    def reading(room, index, count):
        if index == 75 and room == "living":
            if issue == "incomplete":
                raise OSError("/private/canary")
            if issue == "reopened":
                return raw(count, owner_pid=D.owner + 1)
            if issue == "reversed":
                return raw(count - w.RATE)
            return raw(count, avail=w.BUFFER)
        return raw(count)

    order = setup_observation(monkeypatch, reading=reading)
    assert w.main(["30"]) == 1
    assert 300 < len(order) <= 304
    result = capsys.readouterr()
    assert not result.out and result.err == f"PR9 {issue}\n"


@pytest.mark.parametrize("skew", [1, 16, 320, -16, -320])
def test_one_incoherent_proc_read_is_observed_and_never_fit(monkeypatch, skew):
    attempts = []

    def reading(room, index, count):
        if room == "living" and index >= 7 and not attempts:
            attempts.append(count)
            # A stale availability can be behind or ahead. The counters
            # themselves never regress, even across the immediate reread.
            return raw(count, appl_ptr=count - 400, avail=400 + skew, delay=800)
        return raw(count)

    order = setup_observation(monkeypatch, reading=reading)
    report = w.observe(30)
    assert len(attempts) == 1 and len(order) == 605
    assert report["round_ns"]["max"] == 5000
    for room, row in report["rooms"].items():
        assert row["pointer_rereads"] == (1 if room == "living" else 0)
        assert row["max_reread_skew_frames"] == (abs(skew) if room == "living" else 0)
        assert row["delay_frames"]["max"] == 96
        assert row["available_frames"]["max"] == 80


@pytest.mark.parametrize(
    "fault, reason, reads",
    [
        ("large", "levels", 1),
        ("reversed_first", "reversed", 1),
        ("twice", "levels", 2),
        ("reopened", "reopened", 2),
        ("reversed", "reversed", 2),
        ("bad_read", "incomplete", 2),
    ],
)
def test_mismatch_cannot_hide_a_fault(monkeypatch, capsys, fault, reason, reads):
    attempts = []

    def reading(room, index, count):
        if room != "hall" or index < 15:
            return raw(count)
        attempts.append(count)
        if len(attempts) == 1:
            hw = count - w.RATE if fault == "reversed_first" else count
            return raw(hw, avail=401 if fault == "large" else 64)
        if fault == "bad_read":
            raise OSError("/private/canary")
        if fault == "reopened":
            return raw(count, owner_pid=33)
        if fault == "reversed":
            return raw(attempts[0] - 1)
        return raw(count, avail=64)

    setup_observation(monkeypatch, reading=reading)
    assert w.main(["30"]) == 1 and len(attempts) == reads
    result = capsys.readouterr()
    assert not result.out and result.err == f"PR9 {reason}\n"


def test_mismatches_counted_separately_in_one_round_and_later(monkeypatch):
    # Two rooms disagree in the first round. One repeats later with greater
    # skew. The three discarded values must leave no trace in the fit.
    seen = dict.fromkeys(w.ROOMS, 0)

    def reading(room, _index, count):
        seen[room] += 1
        skew = {("living", 1): 16, ("hall", 1): -64, ("living", 9): 320}.get(
            (room, seen[room])
        )
        if skew is not None:
            return raw(count, avail=80 + skew, delay=640)
        return raw(count)

    order = setup_observation(monkeypatch, reading=reading)
    result = w.observe(30)
    assert len(order) == 607 and result["round_ns"]["max"] == 6000
    assert result["counter_anomaly"] is False
    for room, row in result["rooms"].items():
        assert (row["pointer_rereads"], row["max_reread_skew_frames"]) == {
            "living": (2, 320),
            "hall": (1, 64),
        }.get(room, (0, 0))
        assert row["delay_frames"]["max"] == 96
        assert row["available_frames"]["max"] == 80


@pytest.mark.parametrize("cost", [2_000_000, 2_000_001])
def test_round_budget_includes_the_discarded_read(monkeypatch, cost, capsys):
    attempted = False

    def reading(room, _index, count):
        nonlocal attempted
        if room == "hall" and not attempted:
            attempted = True
            return raw(count, avail=64)
        return raw(count)

    order = setup_observation(monkeypatch, reading=reading, read_ns=cost)
    if cost == 2_000_000:
        assert w.observe(30)["round_ns"]["max"] == 10_000_000
        assert len(order) == 605
    else:
        assert w.main(["30"]) == 1 and len(order) == 5
        result = capsys.readouterr()
        assert not result.out and result.err == "PR9 round\n"


def test_cli_errors_are_discrete(monkeypatch, capsys):
    def bad():
        raise KeyError("private")

    monkeypatch.setattr(w, "resolve", bad)
    for args in ([], ["0"], ["31"], ["30", "1200"], ["--private-canary"]):
        assert w.main(args) == 1
        result = capsys.readouterr()
        assert not result.out and result.err == "PR9 arguments\n"
    assert w.main(["30"]) == 1
    result = capsys.readouterr()
    assert not result.out and result.err == "PR9 incomplete\n"
    with pytest.raises(w.Invalid, match="^duration$"):
        w.observe(True)
