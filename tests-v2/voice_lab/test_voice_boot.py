"""Synthetic startup observations only. No sockets, services, logs or media."""

import json
from pathlib import Path
import runpy

import pytest

from test_voice_health import encoded, error, snap
import voice_boot as boot

PROBE = Path(__file__).resolve().parents[2] / "deploy/nexa/watch_audio.py"


def poll(ms, **changes):
    row = snap(ms, audio_ms=12000 + ms, brain_ms=40 + ms)
    for mic in row["rooms"].values():
        mic["signal_faults"] = dict(clipping=0, frozen=0, near_zero=0)
    row.update(changes)
    return row


def check(*rows):
    return boot.assess(encoded(rows))


def test_successful_probe_can_precede_brain_subscription(capsys):
    probe = runpy.run_path(str(PROBE))
    # The command was already dropped before the first joint poll. Model
    # the two-part health report, including OK with voice_stream=connecting.
    rows = []
    for i, (listeners, stream) in enumerate(
        [(0, "connecting"), (1, "connecting"), (1, "connected"), (1, "connected")]
    ):
        row = poll(i * 1000, listeners=listeners)
        row["rooms"]["hall"].update(detected=1, selected=1, dropped=1)
        for service, prefix, extra in (
            ("audio", b"nexa-audiod", "ready"),
            ("brain", b"nexa-brain", "ha=ok; voice_stream=" + stream),
        ):
            counters = row[service]
            if service == "audio":
                counters["utterances_dropped"] = 1
            detail = extra + "".join(f"; {k}={n}" for k, n in counters.items())
            uptime, state, stats, connected = probe["service_info"](
                [(1, prefix), (3, 1), (4, row[service + "_ms"]), (5, detail.encode())],
                prefix,
                counters,
            )
            row[service + "_ms"] = uptime
            row[service + "_state"] = state
            row[service] = stats
            if service == "brain":
                row["connected"] = connected
        rows.append({k: v for k, v in row.items() if k not in ("v", "ms")})

    def measure(n):
        clock = iter(range(2 * n))
        rc = probe["series"](
            n,
            1,
            iter(rows).__next__,
            now=lambda: next(clock) // 2 * 10**9,
            wait=lambda _: None,
        )
        assert rc == 0  # Even for the first sample with zero receivers.
        return boot.assess(capsys.readouterr().out.encode())

    for n in (1, 2, 3):
        assert not measure(n)["last_pair_confirmed"]
    report = measure(4)
    assert report["first_confirmed_poll_ms"] == report["last_poll_ms"] == 3000
    assert report["last_pair_confirmed"]
    assert report["no_listener_polls"] == 1 and report["disconnected_polls"] == 2
    assert report["counter_maxima"]["utterances_dropped"] == 1


@pytest.mark.parametrize(
    "change",
    [
        dict(listeners=0),
        dict(listeners=2),
        dict(connected=False),
        dict(audio_state=2),
        dict(brain_state=3),
        dict(rooms={}),
        dict(audio_ms=12000),
        dict(brain_ms=40),
        dict(brain_ms=800),
    ],
)
def test_current_pair_requires_both_ends_and_compatible_uptimes(change):
    assert not check(poll(0), poll(1000, **change))["last_pair_confirmed"]


@pytest.mark.parametrize(
    "change",
    [
        dict(state=1),
        dict(state=4),
        dict(age_ms=2000),
        dict(age_ms=None),
        dict(stale=True),
        dict(bad=True),
        dict(signal=False),
        dict(frames=100),
        dict(dropped=1),
        dict(recoveries=1),
        dict(signal_faults=dict(clipping=0, frozen=1, near_zero=0)),
    ],
)
def test_one_bad_room_prevents_confirmation(change):
    rows = [poll(0), poll(1000)]
    rows[1]["rooms"]["hall"].update(change)
    assert not check(*rows)["last_pair_confirmed"]


def test_unknown_faults_or_missing_room_are_not_zero():
    row = poll(0)
    del row["rooms"]["cocina"]["signal_faults"]
    assert not check(row, poll(1000))["last_pair_confirmed"]
    del row["rooms"]["cocina"]
    assert not check(row, poll(1000))["last_pair_confirmed"]


@pytest.mark.parametrize(
    "service, key",
    [
        ("audio", "utterances_dropped"),
        ("audio", "utterances_lagged"),
        ("brain", "subscribe_failures"),
        ("brain", "stream_losses"),
    ],
)
def test_loss_before_during_and_after_reconnection_remains_visible(service, key):
    a, b, c, d = (poll(i * 1000) for i in range(4))
    b[service][key] = c[service][key] = 4
    assert not check(a, b)["last_pair_confirmed"]
    assert check(a, b, c)["last_pair_confirmed"]
    report = check(a, b, c, d)
    assert not report["last_pair_confirmed"]  # Counter reset.
    assert report["first_confirmed_poll_ms"] == 2000
    assert report["counter_maxima"][key] == 4


@pytest.mark.parametrize("gap", [499, 1501])
def test_irregular_polls_do_not_confirm_an_interval(gap):
    assert not check(poll(0), poll(gap))["last_pair_confirmed"]


def test_rpc_failure_revokes_and_requires_two_new_polls():
    rows = [poll(0), poll(1000), error(2000)]
    assert not check(*rows)["last_pair_confirmed"]
    assert not check(*rows, poll(3000))["last_pair_confirmed"]
    report = check(*rows, poll(3000), poll(4000))
    assert report["last_pair_confirmed"] and report["errors"] == 1
    assert report["interrupted_intervals"] == 2
    assert check(error(0))["counter_maxima"] is None


def test_no_partial_success_on_malformed_or_repeated_samples():
    for tail in (poll(1000), poll(2000, listeners=True), poll(2000, extra="secret")):
        with pytest.raises(ValueError):
            check(poll(0), poll(1000), tail)
    with pytest.raises(ValueError):
        boot.assess(b"")
    assert "rooms" not in json.dumps(check(poll(0), poll(1000)))
