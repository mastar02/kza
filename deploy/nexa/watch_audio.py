"""Passive audio diagnostics. Run remotely via watch-audiod-arch.sh."""

import json
import math
import os
import re
import struct
import subprocess
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path


def command(*args):
    return subprocess.check_output(
        args, text=True, timeout=10, stderr=subprocess.DEVNULL
    ).strip()


def section(name, fn):
    try:
        fn()
        return True
    except (
        OSError,
        ValueError,
        KeyError,
        IndexError,
        struct.error,
        subprocess.SubprocessError,
        grpc.RpcError,
    ):
        print(name, "sin datos")
        return False


def release():
    manifest = json.loads(Path("/opt/nexa/current/release-manifest.json").read_bytes())
    version, sha = manifest["version"], manifest["git_sha"]
    if not re.fullmatch(r"v?\d+\.\d+\.\d+", version) or not re.fullmatch(
        r"[0-9a-f]{40}", sha
    ):
        raise ValueError()
    print("Release", version, sha)
    print(command("df", "-h", "/"))


def soak():
    files = Path("/var/lib/nexa/soak").glob("*/summary.json")
    path = max(files, key=lambda p: p.stat().st_mtime, default=None)
    if path is None:
        print("Soak sin resumen")
        return
    data = json.loads(path.read_bytes())
    print(
        f"Soak {int(data['samples_collected'])}/{int(data['expected_samples'])} muestras",
        "estado",
        data["status"] if data["status"] in ("running", "completed", "failed") else "?",
    )


def units():
    for name in (
        "nexa.target",
        "nexa-memoryd",
        "nexa-llm-fast",
        "nexa-audiod",
        "nexa-ml",
        "nexa-brain",
        "nexa-web",
        "nexa-dashboard-proxy",
        "nexa-audiod-soak-20h",
    ):
        state = command(
            "systemctl", "--user", "show", "-p", "ActiveState", "--value", name
        )
        print(name, state)


def process():
    pid = int(
        command(
            "systemctl", "--user", "show", "-p", "MainPID", "--value", "nexa-audiod"
        )
    )
    proc = Path("/proc") / str(pid)
    rss = re.search(r"^VmRSS:\s+(\d+ kB)", (proc / "status").read_text(), re.M)
    if rss is None:
        raise ValueError()
    names = {
        "alsa-capture",
        "libusb_event",
        "nexa-audiod",
        "tokio-rt-worker",
        "tokio-runtime-w",
        "tokio-blocking",
    }
    threads = Counter()
    for path in (proc / "task").glob("*/comm"):
        try:
            name = path.read_text().strip()
        except FileNotFoundError:
            continue
        threads[name if name in names else "otros"] += 1
    cpu = command("ps", "-p", str(pid), "-o", "%cpu=")
    print(
        f"PID={pid} Tasks={sum(threads.values())} VmRSS={rss[1]} FDs={len(list((proc/'fd').iterdir()))} CPU={cpu}%"
    )
    print("Hilos  cantidad")
    for name, count in sorted(threads.items()):
        print(name, count)


# Wire types del contrato nexa.v1. Se preservan las entradas repeated.
def varint(buf, pos, strict=False):
    value = 0
    for shift in range(0, 70, 7):
        byte = buf[pos]
        pos += 1
        value |= (byte & 127) << shift
        if byte < 128:
            if strict and (value >= 1 << 64 or (shift and not byte)):
                raise ValueError()
            return value, pos
    raise ValueError()


def fields(buf, wires=None, *, allow_unknown=False):
    # Only a caller requesting an exact schema rejects non-canonical varints
    # and wrong wire types before fixed-width data could look like a message.
    strict = wires is not None
    pos = 0
    while pos < len(buf):
        tag, pos = varint(buf, pos, strict)
        wire = tag & 7
        key = tag >> 3
        if strict and not 0 < key < (1 << 29):
            raise ValueError()
        if strict and (key in wires or not allow_unknown) and wires.get(key) != wire:
            raise ValueError()
        if wire == 0:
            value, pos = varint(buf, pos, strict)
        else:
            if wire == 2:
                size, pos = varint(buf, pos, strict)
            elif wire in (1, 5):
                size = 8 if wire == 1 else 4
            else:
                raise ValueError()
            value = buf[pos : pos + size]
            if len(value) != size:
                raise ValueError()
            pos += size
        yield key, value


def rpc(method):
    return fields(
        channel.unary_unary("/nexa.v1.AudioService/" + method)(b"", timeout=3)
    )


def health():
    h = dict(rpc("GetHealth"))
    print(
        "GetHealth state",
        {1: "ok", 2: "degraded", 3: "unavailable"}.get(h.get(3), "?"),
        "uptime_ms",
        h.get(4, 0),
    )
    counters = dict(re.findall(rb"(\w+)=(\d+)(?=;|\s|$)", h.get(5, b"")))
    for key in (
        "utterance_subscribers",
        "capture_xruns",
        "ring_overruns",
        "watchdog_reboots",
        "utterances_published",
        "utterances_dropped",
        "utterances_lagged",
        "playbacks_failed",
        "stale_rooms",
        "playback_degraded_rooms",
    ):
        print(key, counters.get(key.encode(), b"?").decode())


def snapshot():
    rooms = {}
    threshold = None
    subscribers = "?"
    for tag, value in rpc("GetMicrophones"):
        if tag == 3:
            row = dict(fields(value))
            rooms[row[1]] = row
        elif tag == 4:
            threshold = value
        elif tag == 5:
            subscribers = value
    return time.monotonic_ns(), rooms, threshold, subscribers


def microphones():
    cards = {}
    for card in Path("/sys/class/sound").glob("card[0-9]*"):
        for part in reversed(card.resolve().parts):
            if re.fullmatch(r"\d+-\d+(?:\.\d+)*", part):
                cards[part] = card.name
                break
    t0, first, _, _ = snapshot()
    time.sleep(1)
    t1, last, threshold, subscribers = snapshot()
    now_ms = time.time_ns() // 1_000_000
    print("command_subscribers", subscribers, "stale_after_ms", threshold or "legacy")
    print(
        "room_id usb_port ALSA state last_rms frames_captured fps_est recoveries frame_age_ms stale playback failures open_retries"
    )
    for room in ("living", "hall", "cocina", "escritorio"):
        key = room.encode()
        if key not in last:
            print(room, "sin datos")
            continue
        row = last[key]
        port = row.get(3, b"").decode("ascii")
        if not re.fullmatch(r"\d+-\d+(?:\.\d+)*", port):
            port = "?"
        count = row.get(6, 0)
        delta = count - first.get(key, {}).get(6, 0)
        fps = (
            f"{1_000_000_000*delta/(t1-t0):.1f}"
            if key in first and t1 > t0 and delta >= 0
            else "?"
        )
        (rms,) = struct.unpack("<f", row.get(5, bytes(4)))
        state = {
            1: "waiting",
            2: "receiving",
            3: "recovering",
            4: "muted",
            5: "offline",
        }
        # Older daemons do not send field 10. Use wall time, not another room's frame.
        age = row.get(10, now_ms - row[8] if row.get(8) else None)
        # New daemons know when capture is intentionally sealed, even during a transition.
        stale = (
            bool(row.get(9))
            if threshold
            else row.get(4) != 4 and (age is None or age < 0 or age >= 2_000)
        )
        playback = "degraded" if row.get(14) else "ok" if row.get(13) else "unknown"
        print(
            room,
            port,
            cards.get(port, "?"),
            state.get(row.get(4), "?"),
            f"{rms:.4f}",
            count,
            fps,
            row.get(7, 0),
            age if age is not None else "?",
            int(stale),
            playback,
            row.get(11, 0) if threshold else "?",
            row.get(15, 0) if threshold else "?",
        )
        if 16 in row:
            wake = dict(fields(row[16]))
            labels = (
                "detected",
                "no_speech",
                "incomplete",
                "yielded",
                "selected",
                "published",
                "dropped",
            )
            print(
                room,
                "wake",
                *(f"{label}={wake.get(i, 0)}" for i, label in enumerate(labels, 1)),
            )


def journal():
    # Emitir solo timestamp + categoría constante. WARN/ERROR pueden contener texto privado.
    labels = (
        "room capture",
        "XVF3800",
        "overrun",
        "ring ",
        "watchdog",
        "reboot",
        "playback ",
        "wake word detected",
        "Ambient segment",
        "utterance published",
        "WARN ",
        "ERROR ",
    )
    pattern = "|".join(map(re.escape, labels))
    lines = command(
        "journalctl",
        "--user",
        "-u",
        "nexa-audiod.service",
        "--no-pager",
        "--grep",
        pattern,
        "--case-sensitive=yes",
        "-n",
        "12",
        "-o",
        "json",
        "--output-fields=MESSAGE",
    )
    print("Journal audiod UTC")
    for line in lines.splitlines():
        entry = json.loads(line)
        msg = entry.get("MESSAGE")
        # journald codifica MESSAGE como bytes JSON si hay escapes de terminal.
        if isinstance(msg, list):
            msg = bytes(msg).decode("utf-8", errors="replace")
        if isinstance(msg, str):
            match = re.search(pattern, msg)
            if match:
                stamp = datetime.fromtimestamp(
                    int(entry["__REALTIME_TIMESTAMP"]) / 1e6, timezone.utc
                )
                print(stamp.isoformat(timespec="seconds"), match[0].strip())


# The series has an explicit projection. It never opens the event stream,
# reads the journal, decodes transcripts, or forwards arbitrary diagnostics.
AUDIO = (
    "capture_xruns ring_overruns watchdog_reboots capture_zero_runs capture_dc_runs "
    "capture_repeated_runs capture_clipping_runs utterances_dropped utterances_lagged "
    "playbacks_failed"
).split()
BRAIN = (
    "stream_losses subscribe_failures voice_admitted voice_rejected unverified_wake "
    "voice_failed queue_full invalid_audio duplicate_captures stale_captures"
).split()
WAKE = (
    "detected silent incomplete yielded selected published dropped recovered "
    "guard_frames playback_frames"
).split()
GUARD = (
    "normal strict cooldown strict_blocked cooldown_blocked "
    "strict_blocked_voice cooldown_blocked_voice normal_voice strict_voice cooldown_voice"
).split()
ROOMS = (b"escritorio", b"cocina", b"living", b"hall")


def number(n, limit=(1 << 64) - 1):
    if type(n) is not int or not 0 <= n <= limit:
        raise ValueError()
    return n


def singular(entries):
    result = {}
    for tag, value in entries:
        if tag in result:
            raise ValueError()
        result[tag] = value
    return result


def service_info(entries, service, wanted):
    raw = singular(entries)
    if raw[1] != service:
        raise ValueError()
    # The free-form prefix may describe a failure. Do not return it or
    # accept an arbitrary value there as a counter.
    segments = raw[5].split(b"; ")
    expected_keys = {name.encode() for name in wanted}
    if service == b"nexa-brain":
        expected_keys.add(b"voice_stream")
    selected = {}
    for segment in segments[1:]:
        key, _, value = segment.partition(b"=")
        if key in expected_keys:
            if key in selected:
                raise ValueError()
            selected[key] = value
    counts = {}
    for name in wanted:
        value = selected[name.encode()]
        if not re.fullmatch(rb"[0-9]{1,20}", value):
            raise ValueError()
        counts[name] = number(int(value))
    stream = selected.get(b"voice_stream")
    if service == b"nexa-brain" and stream not in (
        b"connected",
        b"connecting",
        b"offline",
    ):
        raise ValueError()
    return (
        number(raw.get(4, 0)),
        number(raw.get(3, 0), 3),
        counts,
        stream == b"connected",
    )


def guard_projection(wake, total):
    # Only newer audio services emit tags 11..20. Absent scalar values on
    # the wire mean zero only once a processed frame establishes coverage.
    if not any(tag in wake for tag in range(11, 21)):
        return None
    g = {name: number(wake.get(i, 0)) for i, name in enumerate(GUARD, 11)}
    if (
        not (g["normal"] or g["strict"] or g["cooldown"])
        or min((1 << 64) - 1, g["strict_blocked"] + g["cooldown_blocked"]) != total
        or g["normal_voice"] > g["normal"]
    ):
        raise ValueError()
    for state in ("strict", "cooldown"):
        blocked = g[state + "_blocked"]
        voiced = g[state + "_voice"]
        joint = g[state + "_blocked_voice"]
        if joint > min(blocked, voiced) or max(blocked, voiced) > g[state]:
            raise ValueError()
        if g[state] < (1 << 64) - 1 and blocked + voiced - joint > g[state]:
            raise ValueError()
    return g


def signal_faults(raw, frames):
    # The same frozen frame can also be clipped or effectively digital zero.
    # The latter two are disjoint. Absence of this message is not a zero.
    values = singular(fields(raw, {1: 0, 2: 0, 3: 0}))
    clipped, frozen, near = (number(values.get(i, 0)) for i in (1, 2, 3))
    if frozen > frames or (frames < (1 << 64) - 1 and clipped + near > frames):
        raise ValueError()
    return dict(clipping=clipped, frozen=frozen, near_zero=near)


def microphone_fields(raw, *, allow_unknown=False):
    """Use one wire contract for QD1, PC2 and the forward-compatible monitor."""
    return singular(fields(raw, _MIC_WIRES, allow_unknown=allow_unknown))


def room_metrics(raw):
    return room_metrics_from_fields(microphone_fields(raw, allow_unknown=True))


def room_metrics_from_fields(status):
    room = status[1]
    if room not in ROOMS:
        raise ValueError()
    (rms,) = struct.unpack("<f", status.get(5, bytes(4)))
    if not math.isfinite(rms) or rms < 0:
        raise ValueError()
    wake = singular(fields(status[16]))
    data = {name: number(wake.get(key, 0)) for key, name in enumerate(WAKE, 1)}
    exposure = guard_projection(wake, data["guard_frames"])
    if exposure is not None:
        data["guard"] = exposure
    data.update(
        state=number(status.get(4, 0), 5),
        frames=number(status.get(6, 0)),
        age_ms=number(status[10]) if 10 in status else None,
        stale=bool(number(status.get(9, 0), 1)),
        signal=rms > 0,
        recoveries=number(status.get(7, 0)),
        failed=number(status.get(11, 0)),
        bad=bool(number(status.get(14, 0), 1)),
    )
    if 19 in status:
        data["signal_faults"] = signal_faults(status[19], data["frames"])
    return room.decode("ascii"), data


class Restart(ValueError):
    """The audio process changed during one observation."""


class PollFailure(Exception):
    """Only locally assigned causes can appear in a failure row."""


def observe(audio_health, microphones, brain_health):
    # Reject a snapshot straddling an audio restart. Deltas across a new
    # observation require uptime continuity in both services as well.
    before = service_info(audio_health(), b"nexa-audiod", AUDIO)[0]
    rooms = {}
    listeners = None
    for tag, raw in microphones():
        if tag == 3:
            room, counts = room_metrics(raw)
            if room in rooms:
                raise ValueError()
            rooms[room] = counts
        elif tag == 5:
            if listeners is not None:
                raise ValueError()
            listeners = number(raw, (1 << 32) - 1)
    audio_ms, astate, audio, _ = service_info(audio_health(), b"nexa-audiod", AUDIO)
    brain_ms, bstate, brain, connected = service_info(
        brain_health(), b"nexa-brain", BRAIN
    )
    if before > audio_ms:
        raise Restart()
    if listeners is None:
        raise ValueError()
    return dict(
        audio_ms=audio_ms,
        brain_ms=brain_ms,
        audio_state=astate,
        brain_state=bstate,
        listeners=listeners,
        connected=connected,
        rooms=rooms,
        audio=audio,
        brain=brain,
    )


def series(n, interval, read, *, now=time.monotonic_ns, wait=time.sleep, version=1):
    start = now()
    good = 0
    for index in range(n):
        tick = now()
        try:
            values = read()
        except Restart:
            values = {"error": True, "cause": "restart"}
        except PollFailure as issue:
            values = {"error": True, "cause": "transport"}
            for cause in ("audio_rpc", "microphones_rpc", "brain_rpc"):
                if issue.args == (cause,):
                    values["cause"] = cause
        except (KeyError, ValueError, IndexError, TypeError, struct.error):
            values = {"error": True, "cause": "payload"}
        except Exception:
            # No exception text, gRPC details, environment or device paths
            # may leave this process, even on partial or malformed input.
            values = {"error": True, "cause": "transport"}
        else:
            good += 1
        print(
            json.dumps(
                dict(v=version, ms=(tick - start) // 1_000_000, **values),
                allow_nan=False,
                separators=(",", ":"),
            ),
            flush=True,
        )
        if index + 1 < n:
            wait(max(0, interval - (now() - tick) / 1e9))
    if good == n:
        return 0
    return 3 if good else 1


def collect(count, interval, connect):
    def method(client, path, cause):
        call = client.unary_unary("/nexa.v1." + path)

        def request():
            try:
                data = call(b"", timeout=1, wait_for_ready=False)
            except Exception:
                raise PollFailure(cause) from None
            return fields(data)

        return request

    def read():
        # Each tick is a fresh connection attempt. A failed channel must
        # not carry its reconnect backoff into a later availability check.
        with connect("audio") as audio, connect("brain") as brain:
            return observe(
                method(audio, "AudioService/GetHealth", "audio_rpc"),
                method(audio, "AudioService/GetMicrophones", "microphones_rpc"),
                method(brain, "BrainControlService/GetHealth", "brain_rpc"),
            )

    return series(count, interval, read)


# HealthResponse.detail is not an export format. This projection recognizes
# only the current Brain prefix and never copies its free-form contents.
_HA_DENIED = frozenset(("unauthorized", "credentials_paused", "forbidden"))
_HA_CODES = {
    value.encode(): value
    for value in (
        "ok",
        "disabled",
        "starting",
        "stale",
        "transport",
        "invalid_response",
        "http_error",
        *_HA_DENIED,
    )
}
_VOICE_STREAM = {key.encode(): key for key in ("connected", "connecting", "offline")}


def _home_snapshot(data: bytes) -> dict:
    if type(data) is not bytes or len(data) > 4096:
        raise ValueError()
    row = singular(fields(data, {1: 2, 2: 2, 3: 0, 4: 0, 5: 2}))
    if row[1] != b"nexa-brain" or row[3] not in (1, 2, 3):
        raise ValueError()
    parts = {}
    for segment in row[5].split(b"; "):
        key, sep, value = segment.partition(b"=")
        if not sep or key in parts or not re.fullmatch(rb"[a-z][a-z0-9_]*", key):
            raise ValueError()
        if key not in (b"ha", b"voice_stream"):
            if not re.fullmatch(rb"0|[1-9][0-9]{0,19}", value):
                raise ValueError()
            value = number(int(value))
        parts[key] = value
    if tuple(parts)[:3] != (b"ha", b"consecutive_failures", b"voice_stream"):
        raise ValueError()
    ha = _HA_CODES[parts[b"ha"]]
    stream = _VOICE_STREAM[parts[b"voice_stream"]]
    failures = parts[b"consecutive_failures"]
    return dict(
        brain_state=row[3],
        brain_ms=number(row.get(4, 0)),
        ha=ha,
        consecutive_failures=failures,
        access_denied=ha in _HA_DENIED,
        voice_stream=stream,
        stream_losses=parts[b"stream_losses"],
        subscribe_failures=parts[b"subscribe_failures"],
        healthy=(
            row[3] == 1 and stream == "connected" and ha == "ok" and failures == 0
        ),
    )


def _continuity(previous, current):
    """Compare two valid Brain samples. Old accumulated failures are not new losses."""
    counters = ("stream_losses", "subscribe_failures")
    if any(current[key] == (1 << 64) - 1 for key in counters):
        return "saturated"
    if previous is None:
        return "initial"
    if any(current[key] < previous[key] for key in ("brain_ms", *counters)):
        return "reset"
    if any(current[key] > previous[key] for key in counters):
        return "loss"
    return "stable"


def collect_home(count: int, interval: int, connect) -> int:
    """Sample only Brain's cached integration status over its local socket."""
    degraded = False
    previous = None

    def read():
        nonlocal degraded, previous
        try:
            with connect("brain") as brain:
                call = brain.unary_unary("/nexa.v1.BrainControlService/GetHealth")
                data = call(b"", timeout=1, wait_for_ready=False)
        except Exception:
            raise PollFailure("brain_rpc") from None
        snapshot = _home_snapshot(data)
        continuity = _continuity(previous, snapshot)
        snapshot["continuity"] = continuity
        snapshot["healthy"] &= continuity in ("initial", "stable")
        degraded |= not snapshot["healthy"]
        previous = snapshot
        return snapshot

    result = series(count, interval, read, version="home-health-v2")
    return result or (3 if degraded else 0)


# One local, explicitly requested aggregate. Not used in human or soak
# output. Never return a snapshot, an opaque ID or server-provided text.
_COVERAGE = (
    "measured_frames",
    "primary_frames",
    "probe_frames",
    "both_frames",
    "primary_alone",
    "probe_alone",
    "together",
    "censored_primary",
    "censored_probe",
    "censored_both",
)


_STARTS = (
    "observed",
    "no_speech",
    "incomplete",
    "completed",
    "quiet_observed",
    "quiet_no_speech",
    "quiet_incomplete",
    "quiet_completed",
)
_PC2_SNAPSHOT = {1: 0, 2: 0, 3: 2, 4: 0, 5: 0}
_MIC_WIRES = {
    **dict.fromkeys(range(1, 19), 0),
    **dict.fromkeys((1, 2, 3, 16, 17, 18, 19), 2),
    5: 5,
}
_PC2_COVERAGE = {**dict.fromkeys(range(1, 11), 0), 11: 2}
_PC2_STARTS = dict.fromkeys(range(1, 9), 0)
_HF4_COVERAGE = {**dict.fromkeys(range(1, 11), 0), 12: 2}
_AM1_COVERAGE = {**dict.fromkeys(range(1, 11), 0), 13: 2}
_AMBIENT = (
    "unknown",
    "excluded",
    "cooldown",
    "cooldown_voice",
    "vad_rejected",
    "level_rejected",
    "opened",
    "ongoing",
    "too_short",
    "near_minimum",
    "published",
    "unsent",
    "interrupted",
    "censored",
    "bridgeable_pairs",
)
_AM1_AMBIENT = dict.fromkeys(range(1, len(_AMBIENT) + 1), 0)
_FLOOR = (
    "paired_frames",
    "low_frames",
    "sustained",
    "peer_quiet",
    "peer_raised",
    "peer_strong",
    "runs",
)
_HF4_FLOOR = dict.fromkeys(range(1, len(_FLOOR) + 1), 0)
_HF5_FLOOR = {**_HF4_FLOOR, 8: 2}
_HF6_FLOOR = {**_HF5_FLOOR, 9: 2}
_HF9_FLOOR = {**_HF6_FLOOR, 10: 2}
_HF10_FLOOR = {**_HF9_FLOOR, 11: 2}
_HF12_FLOOR = {**_HF10_FLOOR, 12: 2}
_HF16_FLOOR = {**_HF12_FLOOR, 13: 2}
_HF18_FLOOR = {**_HF16_FLOOR, 14: 2}
_FLOOR_WIRES = {
    "hf4": _HF4_FLOOR,
    "hf5": _HF5_FLOOR,
    "hf6": _HF6_FLOOR,
    "hf9": _HF9_FLOOR,
    "hf10": _HF10_FLOOR,
    "hf12": _HF12_FLOOR,
    "hf16": _HF16_FLOOR,
    "hf18": _HF18_FLOOR,
    "hf20": {**_HF18_FLOOR, 15: 2},
}
_PEER_VOICE = ("opportunities", "assessed", "speech_like")
_SOFT_PAIRS = ("soft_frames", "soft_peer_raised", "soft_peer_strong")
_PEER_WIRES = dict.fromkeys((1, 2, 3), 0)
_RAW_PAIRS = (
    "live_zero",
    "live_unit",
    "peer_zero",
    "peer_unit",
    "both_floor",
    "mismatch",
    "live_varying",
    "live_raised",
    "live_strong",
    "peer_varying",
    "peer_raised",
    "peer_strong",
    "during_floor_varying",
    "during_floor_raised",
    "during_floor_strong",
    "during_zero_varying",
)
_RAW_WIRES = dict.fromkeys(range(1, len(_RAW_PAIRS) + 1), 0)
_PAIR_BANDS = ("early", "sustained", "soft", "mixed")
_PAIR_MATCH = ("known", "quiet", "sustained", "peer_known", "peer_quiet", "both")
_PAIR_BAND_WIRES = dict.fromkeys(range(1, len(_PAIR_BANDS) + 1), 2)
_PAIR_MATCH_WIRES = dict.fromkeys(range(1, len(_PAIR_MATCH) + 1), 0)
_RESET_ROWS = ("quiet", "brief", "sustained")
_RESET_CELL = ("known", "peer_known", "active", "both")
_RESET_TABLE_WIRES = dict.fromkeys((1, 2, 3), 2)
_RESET_CELL_WIRES = dict.fromkeys(range(1, len(_RESET_CELL) + 1), 0)


def _coverage_version(
    starts,
    floor,
    peer_voice,
    early_voice,
    soft,
    soft_voice=False,
    raw_pairs=False,
    mixed_voice=False,
    voice_pairs=False,
    reset_pairs=False,
    ambient=False,
):
    modes = (
        starts,
        floor,
        peer_voice,
        early_voice,
        soft,
        soft_voice,
        raw_pairs,
        mixed_voice,
        voice_pairs,
        reset_pairs,
        ambient,
    )
    if any(type(flag) is not bool for flag in modes) or sum(modes) > 1:
        raise ValueError()
    if ambient:
        return "am1"
    if reset_pairs:
        return "hf20"
    if voice_pairs:
        return "hf18"
    if mixed_voice:
        return "hf16"
    if raw_pairs:
        return "hf12"
    if soft_voice:
        return "hf10"
    if soft:
        return "hf9"
    if early_voice:
        return "hf6"
    if peer_voice:
        return "hf5"
    return "hf4" if floor else "pc2" if starts else "pc1"


def starts_block(data, primary_frames):
    row = singular(fields(data, _PC2_STARTS))
    counts = [number(row.get(tag, 0)) for tag in _PC2_STARTS]
    all_starts, quiet = counts[:4], counts[4:]
    # Unresolved attempts form a fourth outcome. A break can prevent the
    # endpoint from ever being assigned, including across a block boundary.
    pending = all_starts[0] - sum(all_starts[1:])
    quiet_pending = quiet[0] - sum(quiet[1:])
    if (
        all_starts[0] > primary_frames
        or any(q > n for q, n in zip(quiet, all_starts, strict=True))
        or not 0 <= quiet_pending <= pending
    ):
        raise ValueError()
    return dict(zip(_STARTS, counts, strict=True))


def _peer_counts(data, lower, upper, names=_PEER_VOICE):
    row = singular(fields(data, _PEER_WIRES))
    counts = [number(row.get(tag, 0)) for tag in _PEER_WIRES]
    total, subset, included = counts
    if not lower <= total <= upper or not included <= subset <= total:
        raise ValueError()
    return dict(zip(names, counts, strict=True))


def _raw_pair_counts(data, paired, low):
    row = singular(fields(data, _RAW_WIRES))
    counts = [number(row.get(tag, 0)) for tag in _RAW_WIRES]
    live_zero, live_unit, peer_zero, peer_unit, both, mismatch = counts[:6]
    live = live_zero + live_unit
    peer = peer_zero + peer_unit
    # Raw live floor and the existing low flag need not coincide. Their
    # symmetric difference determines an integer intersection.
    if (
        max(live, peer) > paired
        or not max(0, live + peer - paired) <= both <= min(live, peer)
        or not abs(live - low) <= mismatch <= min(live + low, 2 * paired - live - low)
        or (live + low - mismatch) % 2
    ):
        raise ValueError()

    def check(triplet, can_vary, can_rise):
        varying, raised, strong = triplet
        if (
            not 0 <= strong <= raised <= varying <= 4 * can_vary
            or raised > 4 * can_rise
        ):
            raise ValueError()

    check(counts[6:9], paired - live_zero, paired - live)
    total = counts[9:12]
    check(total, paired - peer_zero, paired - peer)
    # The peer contributes four subblocks per frame, partitioned by the
    # live channel's raw floor. Peer unit frames may vary but cannot rise.
    during = counts[12:15]
    outside = [n - part for n, part in zip(total, during, strict=True)]
    check(during, live, live - both)
    check(outside, paired - live, paired - live - (peer - both))
    on_zero = counts[15]
    on_unit = during[0] - on_zero
    if on_zero > 4 * live_zero or not 0 <= on_unit <= 4 * live_unit:
        raise ValueError()

    # Necessary constraints only. Each live partition uses distinct frames.
    # Bound how many peer-zero frames could have occurred on the live floor.
    outside_needed = (outside[0] + 3) // 4
    inside_needed = (on_zero + 3) // 4 + (on_unit + 3) // 4
    least = max(0, both - peer_unit, peer_zero + outside_needed - (paired - live))
    most = min(both, peer_zero, live - inside_needed)
    if least > most:
        raise ValueError()

    # Only live - both frames can rise. To maximize raised subblocks, pack
    # full frames first, then the larger remainder from either partition.
    # The triplet bounds already cover zero or two extra slots.
    full = on_zero // 4 + on_unit // 4
    if live - both == full + 1 and during[1] > 4 * full + max(on_zero % 4, on_unit % 4):
        raise ValueError()
    return {"raw_" + k: v for k, v in zip(_RAW_PAIRS, counts, strict=True)}


def _reset_table(data):
    # Both nested message levels require exactly three explicit children.
    rows = singular(fields(data, _RESET_TABLE_WIRES))
    if rows.keys() != _RESET_TABLE_WIRES.keys():
        raise ValueError()
    return rows


def _reset_counts(data, band, cells):
    rows = _reset_table(data)
    result = {}
    for tag, (label, (total, positive)) in enumerate(
        zip(_RESET_ROWS, cells, strict=True), 1
    ):
        row = singular(fields(rows[tag], _RESET_CELL_WIRES))
        values = [number(row.get(k, 0)) for k in _RESET_CELL_WIRES]
        known, peer, active, both = values
        # Each live reset outcome (positive, negative, unavailable) splits
        # the same HF18 category by peer sign. Python subtracts without wrap.
        parts = (
            both,
            active - both,
            peer - both,
            known - active - peer + both,
            positive - peer,
            total - positive - known + peer,
        )
        if min(parts) < 0:
            raise ValueError()
        result.update(
            (f"reset_{band}_{label}_{name}", value)
            for name, value in zip(_RESET_CELL, values, strict=True)
        )
    return result


def _voice_pair_counts(data, counts, reset=None):
    bands = singular(fields(data, _PAIR_BAND_WIRES))
    if bands.keys() != _PAIR_BAND_WIRES.keys():
        raise ValueError()
    resets = _reset_table(reset) if reset is not None else {}
    result = {}
    extra = {}
    for tag, band in enumerate(_PAIR_BANDS, 1):
        row = singular(fields(bands[tag], _PAIR_MATCH_WIRES))
        values = [number(row.get(k, 0)) for k in _PAIR_MATCH_WIRES]
        known, quiet, sustained, peer_known, peer_quiet, both = values
        prefix = "" if band == "sustained" else band + "_"
        # Partition all assessed windows by live VAD. Each row must have
        # nonnegative peer-positive AND peer-negative cells. Never infer
        # silence from unknown live VAD or from an unassessed opportunity.
        cells = (
            (quiet, peer_quiet),
            (known - quiet - sustained, peer_known - peer_quiet - both),
            (sustained, both),
            (
                counts[prefix + "assessed"] - known,
                counts[prefix + "speech_like"] - peer_known,
            ),
        )
        if any(not 0 <= positive <= total for total, positive in cells):
            raise ValueError()
        result.update(
            (f"pair_{band}_{name}", value)
            for name, value in zip(_PAIR_MATCH, values, strict=True)
        )
        # Only early, sustained and soft have a reset. Unknown continuous
        # VAD is not a fourth live category and cannot supply any evidence.
        if tag in resets:
            extra.update(_reset_counts(resets[tag], band, cells[:3]))
    result.update(extra)
    return result


def _floor_counts(data, n, version):
    wires = _FLOOR_WIRES[version]
    row = singular(fields(data, wires))
    # Every extension is a required message for its projection, even when
    # all scalar counters are zero and its wire payload is empty.
    if not (wires.keys() - _HF4_FLOOR.keys()) <= row.keys():
        raise ValueError()
    counts = [number(row.get(tag, 0)) for tag in _HF4_FLOOR]
    paired, low, sustained, quiet, raised, strong, runs = counts
    # Every sustained run consumes 74 earlier low frames. Discontinuities
    # can fall outside the measurement, so do not infer extra gap frames.
    if (
        n >= 270_000
        or not sustained + 74 * runs <= low <= paired <= n
        or runs > sustained
        or (sustained > 0 and runs == 0)
        or quiet + raised > sustained
        or strong > raised
    ):
        raise ValueError()
    result = {"measured_frames": n, **dict(zip(_FLOOR, counts, strict=True))}
    if 8 in row:
        # Each run of s sustained frames contributes ceil(s / 25) opportunities.
        # The first in every run costs one frame, all additional ones cost 25.
        lower = max(runs, (sustained + 24) // 25)
        upper = runs + (sustained - runs) // 25
        result.update(_peer_counts(row[8], lower, upper))
    if 9 in row:
        # Every run reaching 75 has already crossed both 25 and 50.
        # Only other, shorter runs can supply additional complete windows.
        required = 2 * runs
        remaining = low - sustained - 74 * runs
        early = _peer_counts(row[9], required, required + remaining // 25)
        result.update(("early_" + key, value) for key, value in early.items())
    if 10 in row:
        # A measured zero still needs a complete pair. Missing observations
        # and frames already counted at the digital floor cannot be soft.
        if not paired:
            raise ValueError()
        result.update(_peer_counts(row[10], 0, paired - low, _SOFT_PAIRS))
    if 11 in row:
        # Breaks can leave any number of incomplete runs. Peer energy
        # is not a prerequisite for assessing a window of 25 soft pairs.
        voice = _peer_counts(row[11], 0, result["soft_frames"] // 25)
        result.update(("soft_" + key, value) for key, value in voice.items())
    if 12 in row:
        result.update(_raw_pair_counts(row[12], paired, low))
    if 13 in row:
        # Even unassessed opportunities consume their 25 pairs. A mixed
        # window needs at least one unused pair from each band and 25 total.
        unused_low = low - 25 * (
            result["opportunities"] + result["early_opportunities"]
        )
        unused_soft = result["soft_frames"] - 25 * result["soft_opportunities"]
        limit = min(unused_low, unused_soft, (unused_low + unused_soft) // 25)
        voice = _peer_counts(row[13], 0, limit)
        result.update(("mixed_" + key, value) for key, value in voice.items())
    if 14 in row:
        result.update(_voice_pair_counts(row[14], result, row.get(15)))
    return result


def _ambient_counts(data, n):
    """Count the previous route on this grant, never infer requests or speech."""
    row = singular(fields(data, _AM1_AMBIENT))
    counts = {name: number(row.get(tag, 0)) for tag, name in enumerate(_AMBIENT, 1)}
    # The first frame after each gap has no observable predecessor.
    frames = sum(
        counts[name]
        for name in (
            "unknown",
            "excluded",
            "cooldown",
            "vad_rejected",
            "level_rejected",
            "opened",
            "ongoing",
        )
    )
    short, pairs = counts["too_short"], counts["bridgeable_pairs"]
    complete = counts["published"] + counts["unsent"]
    terminals = short + complete + counts["interrupted"] + counts["censored"]
    # Near and paired closures can certify the same additional voice votes.
    near = counts["near_minimum"]
    # Beyond one near closure per pair, a second near costs at least
    # four more votes. Above two per pair, each costs six on its own.
    extra = max(6 * near, 8 * pairs, 4 * (near + pairs))
    # At a block boundary one witnessed opening may still be unresolved.
    if (
        frames != n
        or counts["cooldown_voice"] > counts["cooldown"]
        or counts["near_minimum"] > short
        or pairs > short // 2
        or counts["interrupted"] > counts["excluded"]
        or counts["opened"] - terminals not in (0, 1)
        or 8 * short + extra + 17 * complete > counts["ongoing"]
        # The initial unknown has no earlier opening to censor. This
        # strict bound also excludes a block with zero unknown frames.
        or counts["censored"] >= counts["unknown"]
    ):
        raise ValueError()
    return {"measured_frames": n, **counts}


def coverage_block(
    data,
    *,
    starts=False,
    floor=False,
    peer_voice=False,
    early_voice=False,
    soft=False,
    soft_voice=False,
    raw_pairs=False,
    mixed_voice=False,
    voice_pairs=False,
    reset_pairs=False,
    ambient=False,
):
    version = _coverage_version(
        starts,
        floor,
        peer_voice,
        early_voice,
        soft,
        soft_voice,
        raw_pairs,
        mixed_voice,
        voice_pairs,
        reset_pairs,
        ambient,
    )
    floor = version in _FLOOR_WIRES
    wires = _HF4_COVERAGE if floor else _PC2_COVERAGE if starts else None
    if ambient:
        wires = _AM1_COVERAGE
    row = singular(fields(data, wires))
    if (
        (starts and 11 not in row)
        or (floor and 12 not in row)
        or (ambient and 13 not in row)
    ):
        raise ValueError()
    routes = row.pop(13) if ambient else None
    outcomes = row.pop(11) if starts else None
    paired = row.pop(12) if floor else None
    if not row.keys() <= set(range(1, len(_COVERAGE) + 1)):
        raise ValueError()
    counts = [number(row.get(tag, 0)) for tag in range(1, len(_COVERAGE) + 1)]
    n, p, q, both, left, right, pair, c_left, c_right, c_pair = counts
    if (
        not n
        or n % 750
        or both > min(p, q)
        or p + q - both > n
        or left + c_left > p - both
        or right + c_right > q - both
        or left + c_left + pair + c_pair > p
        or right + c_right + pair + c_pair > q
    ):
        raise ValueError()
    if ambient:
        # Validate all PC1 fields above but expose no detector counts.
        return _ambient_counts(routes, n)
    if floor:
        return _floor_counts(paired, n, version)
    result = dict(zip(_COVERAGE, counts, strict=True))
    if starts:
        result["starts"] = starts_block(outcomes, p)
    return result


def coverage_snapshot(
    channel,
    *,
    starts=False,
    floor=False,
    peer_voice=False,
    early_voice=False,
    soft=False,
    soft_voice=False,
    raw_pairs=False,
    mixed_voice=False,
    voice_pairs=False,
    reset_pairs=False,
    ambient=False,
):
    version = _coverage_version(
        starts,
        floor,
        peer_voice,
        early_voice,
        soft,
        soft_voice,
        raw_pairs,
        mixed_voice,
        voice_pairs,
        reset_pairs,
        ambient,
    )
    strict = version != "pc1"
    check_bounds = ambient or version in _FLOOR_WIRES
    call = channel.unary_unary("/nexa.v1.AudioService/GetMicrophones")
    payload = call(
        b"",
        timeout=2,
        wait_for_ready=False,
        metadata=(("x-nexa-probe-coverage", version),),
    )
    rooms = {}
    seen = set()
    for tag, mic in fields(payload, _PC2_SNAPSHOT if strict else None):
        if tag != 3:
            if strict:
                if tag in seen:
                    raise ValueError()
                seen.add(tag)
            if check_bounds and tag in (2, 5):
                number(mic, 1 if tag == 2 else (1 << 32) - 1)
            continue
        data = microphone_fields(mic) if strict else singular(fields(mic))
        if check_bounds:
            number(data.get(4, 0), 5)
            number(data.get(9, 0), 1)
            number(data.get(14, 0), 1)
        if strict and 19 in data:
            signal_faults(data[19], number(data.get(6, 0)))
        room = data[1]
        if room not in ROOMS or room in rooms:
            raise ValueError()
        rooms[room] = None
        if 18 in data:
            if (
                number(data[4]) != 2
                or number(data.get(9, 0))
                or number(data[10]) >= 2000
            ):
                raise ValueError()
            block = coverage_block(
                data[18],
                starts=starts,
                floor=floor,
                peer_voice=peer_voice,
                early_voice=early_voice,
                soft=soft,
                soft_voice=soft_voice,
                raw_pairs=raw_pairs,
                mixed_voice=mixed_voice,
                voice_pairs=voice_pairs,
                reset_pairs=reset_pairs,
                ambient=ambient,
            )
            if check_bounds and block["measured_frames"] > number(data.get(6, 0)):
                raise ValueError()
            rooms[room] = block
    # Without a witnessed block, an old producer is indistinguishable.
    if set(rooms) != set(ROOMS) or (strict and not any(rooms.values())):
        raise ValueError()
    return {name.decode("ascii"): rooms[name] for name in ROOMS}


def private_coverage(
    connect,
    *,
    starts=False,
    floor=False,
    peer_voice=False,
    early_voice=False,
    soft=False,
    soft_voice=False,
    raw_pairs=False,
    mixed_voice=False,
    voice_pairs=False,
    reset_pairs=False,
    ambient=False,
):
    try:
        _coverage_version(
            starts,
            floor,
            peer_voice,
            early_voice,
            soft,
            soft_voice,
            raw_pairs,
            mixed_voice,
            voice_pairs,
            reset_pairs,
            ambient,
        )
        with connect("audio") as audio:
            result = coverage_snapshot(
                audio,
                starts=starts,
                floor=floor,
                peer_voice=peer_voice,
                early_voice=early_voice,
                soft=soft,
                soft_voice=soft_voice,
                raw_pairs=raw_pairs,
                mixed_voice=mixed_voice,
                voice_pairs=voice_pairs,
                reset_pairs=reset_pairs,
                ambient=ambient,
            )
    except Exception:
        # RPC failures and malformed payloads must not disclose their content.
        return 1
    print(json.dumps(result, separators=(",", ":")))
    return 0 if all(result.values()) else 3


def local_channel(grpc, path):
    return grpc.insecure_channel(
        "unix://" + str(path),
        options=[
            ("grpc.default_authority", "localhost"),
            ("grpc.use_local_subchannel_pool", 1),
        ],
    )


def _bounds(args):
    if len(args) != 2 or not all(re.fullmatch("[1-9][0-9]{0,3}", x) for x in args):
        raise SystemExit(2)
    samples, interval_s = map(int, args)
    if samples > 8641 or interval_s > 3600:
        raise SystemExit(2)
    return samples, interval_s


if __name__ == "__main__":
    home_mode = sys.argv[1:2] == ["home-health"]
    if home_mode:
        samples, interval_s = _bounds(sys.argv[2:])
    if len(sys.argv) != 2 and any(arg.startswith("private-") for arg in sys.argv[1:]):
        raise SystemExit(2)
    try:
        import grpc
    except Exception:
        if home_mode or sys.argv[1:] in (
            ["private-floor"],
            ["private-peer-voice"],
            ["private-early-voice"],
            ["private-soft"],
            ["private-soft-voice"],
            ["private-raw-pairs"],
            ["private-mixed-voice"],
        ):
            raise SystemExit(1) from None
        raise

    directory = Path("/run/user") / str(os.getuid()) / "nexa"

    def client(name):
        return local_channel(grpc, directory / (name + ".sock"))

    if sys.argv[1:] == ["private-coverage"]:
        raise SystemExit(private_coverage(client))
    if sys.argv[1:] == ["private-starts"]:
        raise SystemExit(private_coverage(client, starts=True))
    if sys.argv[1:] == ["private-floor"]:
        raise SystemExit(private_coverage(client, floor=True))
    if sys.argv[1:] == ["private-peer-voice"]:
        raise SystemExit(private_coverage(client, peer_voice=True))
    if sys.argv[1:] == ["private-early-voice"]:
        raise SystemExit(private_coverage(client, early_voice=True))
    if sys.argv[1:] == ["private-soft"]:
        raise SystemExit(private_coverage(client, soft=True))
    if sys.argv[1:] == ["private-soft-voice"]:
        raise SystemExit(private_coverage(client, soft_voice=True))
    if sys.argv[1:] == ["private-raw-pairs"]:
        raise SystemExit(private_coverage(client, raw_pairs=True))
    if sys.argv[1:] == ["private-mixed-voice"]:
        raise SystemExit(private_coverage(client, mixed_voice=True))
    if sys.argv[1:] == ["human"]:
        with client("audio") as channel:
            print(datetime.now(timezone.utc).isoformat(timespec="seconds"))
            checks = [
                section(fn.__name__, fn)
                for fn in (release, soak, units, process, health, microphones, journal)
            ]
            raise SystemExit(0 if all(checks) else 1)
    if home_mode:
        raise SystemExit(collect_home(samples, interval_s, client))
    samples, interval_s = _bounds(sys.argv[1:])
    raise SystemExit(collect(samples, interval_s, client))
