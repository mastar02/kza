"""HF13. Passive interval totals for a consenting desk microphone only.

The reader and monitor share a process. A pause, a bad read, a lost right
to review coverage or an incomplete interval discards the entire contrast.
No samples, individual levels, timestamps or per-window outcomes leave it.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import sys
import time
import tomllib

HEALTH = ("capture_xruns", "ring_overruns", "watchdog_reboots")
FRAMES = 750
SCHEMA = "nexa-xvf-interval-counts-v1"


def _need(valid):
    if not valid:
        raise ValueError("hf13_invalid")


def _wire(x):
    # Recheck raw S16 delta feasibility with the same strict protobuf reader.
    out = bytearray()
    while x >= 128:
        out.append((x & 127) | 128)
        x >>= 7
    out.append(x)
    return bytes(out)


def check(watch, block, raw):
    expected = {
        "measured_frames",
        *watch._FLOOR,
        *watch._PEER_VOICE,
        *watch._SOFT_PAIRS,
    }
    expected.update("early_" + k for k in watch._PEER_VOICE)
    if raw:
        expected.update("soft_" + k for k in watch._PEER_VOICE)
        expected.update("raw_" + k for k in watch._RAW_PAIRS)
    _need(
        type(block) is dict
        and block.keys() == expected
        and all(type(n) is int and 0 <= n < 1 << 64 for n in block.values())
        and block["measured_frames"] > 0
        and block["measured_frames"] % FRAMES == 0
    )


def delta(watch, left, right, raw):
    check(watch, left, raw)
    check(watch, right, raw)
    out = {k: right[k] - v for k, v in left.items()}
    low = out["low_frames"]
    _need(
        min(out.values()) >= 0
        and out["measured_frames"] == out["paired_frames"] == FRAMES
        and out["peer_strong"] <= out["peer_raised"]
        and out["peer_raised"] + out["peer_quiet"] <= out["sustained"] <= low <= FRAMES
        and out["soft_peer_strong"]
        <= out["soft_peer_raised"]
        <= out["soft_frames"]
        <= FRAMES - low
    )
    # Inference may settle a previous block's outstanding opportunity.
    # Only the two counters advanced by the same callback move in lockstep.
    for prefix in ("", "early_", "soft_") if raw else ("", "early_"):
        _need(out[prefix + "speech_like"] <= out[prefix + "assessed"])
    if raw:
        payload = b"".join(
            _wire(tag << 3) + _wire(out["raw_" + key])
            for tag, key in enumerate(watch._RAW_PAIRS, 1)
        )
        checked = watch._raw_pair_counts(payload, FRAMES, low)
        _need(checked == {k: v for k, v in out.items() if k.startswith("raw_")})
    return out


def probes(watch, audio, raw):
    health = audio.unary_unary("/nexa.v1.AudioService/GetHealth")
    previous = None

    def fetch():
        nonlocal previous
        info = health(b"", timeout=1, wait_for_ready=False)
        uptime, state, counts, _ = watch.service_info(
            watch.fields(info), b"nexa-audiod", HEALTH
        )
        _need(state == 1 and uptime > 0)
        if previous is not None:
            _need(uptime >= previous[0] and counts == previous[1])
        previous = (uptime, counts)
        table = watch.coverage_snapshot(audio, soft=not raw, raw_pairs=raw)
        _need(
            set(table) == {"escritorio", "living", "hall", "cocina"}
            and all(table.values())
        )
        block = table["escritorio"]
        check(watch, block, raw)
        return block

    return fetch


def measure(
    watch, contrast, fetch, connect, *, raw, count, now=time.monotonic, wait=time.sleep
):
    """Use only completed minute blocks, with guard time on both sides."""
    _need(type(raw) is bool and type(count) is int and 2 <= count <= 20)
    began = now()
    initial = fetch()
    check(watch, initial, raw)

    def next_block(start, base, minimum):
        # A live audio stream can be stale at block level. Never spin until
        # permission comes back, and never attempt to recover across a cut.
        for _ in range(66):
            wait(1.0)
            block = fetch()
            elapsed = now() - start
            _need(0 <= elapsed <= 64)
            if block != base:
                _need(elapsed >= minimum)
                return block, delta(watch, base, block, raw)
        raise ValueError("hf13_timeout")

    left, _ = next_block(began, initial, 0)
    start = now()
    windows = []
    # The first read of VERSION is also behind a fresh permission check.
    _need(fetch() == left)
    with connect() as read:
        for _ in range(count):
            samples = []
            # ~2s between reads, leaving 3s to the next 60s boundary.
            for tick in range(1, 29):
                due = start + tick * 2
                wait(max(0.0, due - now()))
                _need(fetch() == left and due <= now() < due + 0.8)
                sample = read()
                _need(fetch() == left and now() < due + 1.7)
                samples.append(sample)
            right, d = next_block(start, left, 58.0)
            windows.append((d, samples))
            left = right
            start = now()
    result = contrast.summarize(windows, raw=raw)
    fields = contrast.BASE_FIELDS + (contrast.RAW_FIELDS if raw else ())
    _need(
        type(result) is dict
        and result.keys() == set(fields)
        and all(
            type(v) is int and 0 <= v <= 4 * FRAMES * count for v in result.values()
        )
        and result["windows"] == count
        and result["samples"] == 28 * count
        and result["paired_frames"] == result["measured_frames"] == FRAMES * count
        and fetch() == left
    )
    return dict(
        schema=SCHEMA,
        mode="hf12" if raw else "hf9",
        counters=result,
        speech_identified=False,
        device_fault_confirmed=False,
        production_authorized_by_report=False,
    )


def main(argv=None):
    args = sys.argv[1:] if argv is None else argv
    if (
        len(args) != 2
        or args[0] not in ("hf9", "hf12")
        or args[1] not in ("2", "10", "20")
    ):
        return 2
    try:
        import grpc
        import watch_audio as watch
        import xvf_beam
        import xvf_contrast

        raw = args[0] == "hf12"
        with Path("/etc/nexa/rooms.toml").open("rb") as stream:
            config = tomllib.load(stream)
        path = Path("/run/user") / str(os.getuid()) / "nexa" / "audio.sock"
        with watch.local_channel(grpc, path) as audio:
            result = measure(
                watch,
                xvf_contrast,
                probes(watch, audio, raw),
                lambda: xvf_beam.desk(config),
                raw=raw,
                count=int(args[1]),
            )
        message = json.dumps(
            result, separators=(",", ":"), allow_nan=False, sort_keys=True
        )
    except Exception:
        # No USB payload, configuration, exception detail or partial aggregates.
        return 1
    print(message)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
