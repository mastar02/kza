"""HF12-D. Compare the Rust projection with the private reader on synthetic counts.

From the checkout on Linux, run python3 -B tests-v2/voice_lab/raw_pairs_cross.py.
Only the zero-pair case uses the outer Python reader: its caller guards T > 0.
All other rows exercise counter arithmetic alone, including synthetic totals
beyond the live time budget. Agreement cannot prove physical realizability.
"""

import hashlib
import json
import os
from pathlib import Path
import random
import re
import runpy
import subprocess
import sys
import tempfile


ROOT = Path(__file__).resolve().parents[2]
WATCH = ROOT / "deploy/nexa/watch_audio.py"
GRPC = ROOT / "crates/nexa-audiod/src/grpc.rs"
PROTO = ROOT / "crates/nexa-proto/proto/nexa/v1/audio.proto"
PINS = {
    "validator": "e7e3ce8904a2ace3ab8daf6a7d23cb1f5a224550f20695c8fdb8b2397e7d83dd",
    "schema": "b7b3fd6ae1d860c47f8f2c4bab65b01c9c0e8e5bbab3005afc7e5e56dbfdae38",
    "reader": "33ebb97a7592433bd385135b612f1b38492367f1581ee47ac2d1f1661d171321",
}
MAX = 2**64 - 1


def _sha(data):
    return hashlib.sha256(data).hexdigest()


def _literal(data, marker, key):
    if data.count(marker) != 1:
        raise ValueError("source")
    start = data.index(marker)
    body = data[start : data.index(b"\n}\n", start) + 3]
    if _sha(body) != PINS[key]:
        raise ValueError("pin")
    return body.decode("utf-8")


_HARNESS = """
mod nexa_proto { pub mod v1 {
    pub struct PrivateRawPairs { FIELDS }
    pub struct PrivateChannelFloor {
        pub paired_frames: u64, pub low_frames: u64, pub raw_pairs: Option<PrivateRawPairs>
    }
}}
fn main() {
    use std::io::{self, BufRead, Write};
    use nexa_proto::v1::{PrivateChannelFloor, PrivateRawPairs};
    let mut out = io::BufWriter::new(io::stdout().lock());
    for line in io::stdin().lock().lines() {
        let [paired_frames, low_frames, NAMES]: [u64; 18] = line.unwrap()
            .split_ascii_whitespace().map(|s| s.parse::<u64>().unwrap())
            .collect::<Vec<_>>().try_into().unwrap();
        let floor = PrivateChannelFloor {
            paired_frames, low_frames, raw_pairs: Some(PrivateRawPairs { NAMES })
        };
        out.write_all(if valid_raw_pairs(&floor) { b"1" } else { b"0" }).unwrap();
    }
    out.flush().unwrap();
}
"""


def _sources():
    rust = _literal(GRPC.read_bytes(), b"fn valid_raw_pairs(", "validator")
    proto = _literal(PROTO.read_bytes(), b"message PrivateRawPairs {", "schema")
    if _sha(WATCH.read_bytes()) != PINS["reader"]:
        raise ValueError("reader")
    reader = runpy.run_path(str(WATCH))
    fields = re.findall(r"uint64 ([a-z_]+) = (\d+);", proto)
    names = tuple(name for name, _ in fields)
    tags = [int(tag) for _, tag in fields]
    if names != reader["_RAW_PAIRS"] or tags != list(range(1, 17)):
        raise ValueError("schema")
    declarations = ", ".join(f"pub {name}: u64" for name in names)
    main = _HARNESS.replace("FIELDS", declarations).replace("NAMES", ", ".join(names))
    return reader, (main + rust).encode()


def _native(source, payload):
    if sys.platform != "linux":
        raise RuntimeError("platform")
    with tempfile.TemporaryDirectory(dir="/tmp", prefix="hf12-") as cwd:
        path = Path(cwd)
        if path.stat().st_mode & 0o777 != 0o700:
            raise ValueError("private")
        (path / "main.rs").write_bytes(source)
        env = {
            key: os.environ[key]
            for key in ("PATH", "HOME", "RUSTUP_HOME", "RUSTUP_TOOLCHAIN")
            if key in os.environ
        }
        opts = dict(
            cwd=cwd,
            env={**env, "TMPDIR": cwd},
            check=True,
            stderr=subprocess.DEVNULL,
            timeout=60,
        )
        subprocess.run(
            [
                "rustc",
                "--edition=2024",
                "-Dwarnings",
                "-Coverflow-checks=yes",
                "main.rs",
            ],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            **opts,
        )
        return subprocess.run(
            ["./main"], input=payload, stdout=subprocess.PIPE, **opts
        ).stdout


def _frame(rng, *, independent):
    # Class per channel: exact zero, unit, above. Four blocks per frame can
    # independently be constant, varying only, raised or strong where feasible.
    def blocks(kind):
        sample = [rng.randrange((1, 2, 4)[kind]) for _ in range(4)]
        return tuple(sum(v >= threshold for v in sample) for threshold in (1, 2, 3))

    a, b = rng.randrange(3), rng.randrange(3)
    live, peer = blocks(a), blocks(b)
    low = bool(rng.randrange(2)) if independent else a < 2
    inside = peer if a < 2 else (0, 0, 0)
    return (
        1,
        low,
        a == 0,
        a == 1,
        b == 0,
        b == 1,
        a < 2 and b < 2,
        low != (a < 2),
        *live,
        *peer,
        *inside,
        peer[0] if a == 0 else 0,
    )


def _edges():
    yield "empty", (0,) * 18, False
    # Disjoint varying blocks on live zero, unit and outside the live floor.
    for t, live, units, inside, zero, outside, expected in (
        (2, 1, 0, 1, 1, 0, False),
        (2, 1, 1, 1, 1, 0, True),
        (3, 2, 0, 2, 0, 0, True),
        (3, 2, 0, 2, 2, 0, True),
        (3, 2, 0, 2, 1, 0, False),
        (4, 2, 1, 2, 1, 4, True),
        (4, 2, 1, 2, 1, 5, False),
    ):
        frame = (t, live, 1, live - 1, 1, units, 1, 0)
        blocks = (0, 0, 0, inside + outside, 0, 0, inside, 0, 0, zero)
        yield "partition", frame + blocks, expected
    # Two partial frames with one or both peers above the floor. Also test
    # the boundary with a full frame and unequal remainders (6 + 3 blocks).
    for t, both, zero, varying, raised, expected in (
        (2, 1, 1, 2, 1, True),
        (2, 1, 1, 2, 2, False),
        (2, 0, 1, 2, 2, True),
        (4, 2, 6, 9, 7, True),
        (4, 2, 6, 9, 8, False),
        (4, 3, 6, 9, 4, True),
        (4, 1, 6, 9, 9, True),
    ):
        frame = (t, t, t // 2, t // 2, 0, both, both, 0)
        peer = (varying, raised, 0)
        yield "capacity", (*frame, 0, 0, 0, *peer, *peer, zero), expected
    for both in (MAX, MAX - 1):
        yield (
            "limit",
            (MAX, MAX, 0, MAX, 0, MAX, both, 0, MAX, 0, 0, MAX, 0, 0, MAX, 0, 0, 0),
            both == MAX,
        )
    yield "limit", (MAX,) * 18, False


def _cases():
    yield from _edges()
    rng = random.Random(12)
    for i in range(512):
        frames = [_frame(rng, independent=i % 2) for _ in range(rng.randint(1, 24))]
        counts = tuple(map(sum, zip(*frames, strict=True)))
        # Replicating a multiset of frames preserves its counts' joint validity.
        for factor, group in ((1, "frames"), (MAX // max(counts), "scaled")):
            row = tuple(x * factor for x in counts)
            yield group, row, True
            for j, n in enumerate(row):
                # Keep T positive here. All other counters may fall to zero.
                up = n + 1 if n < MAX else 1
                down = n - 1 if n > int(j == 0) else MAX
                for change in (up, down):
                    yield group + "_mutated", row[:j] + (change,) + row[j + 1 :], None


def _varint(n):
    if not 0 <= n <= MAX:
        raise ValueError("u64")
    out = bytearray()
    while n >= 128:
        out.append(128 | (n & 127))
        n >>= 7
    out.append(n)
    return bytes(out)


def _accepted(reader, row):
    t, low, *values = row
    expected = {
        "raw_" + k: v for k, v in zip(reader["_RAW_PAIRS"], values, strict=True)
    }
    raw = b"".join(
        _varint(tag << 3) + _varint(value)
        for tag, value in enumerate(values, 1)
        if value
    )
    try:
        got = reader["_raw_pair_counts"](raw, t, low)
    except ValueError:
        if not t:
            raise
        return False
    if (
        type(got) is not dict
        or got != expected
        or any(type(v) is not int for v in got.values())
    ):
        raise ValueError("dictionary")
    if not t:
        # The zero-pair guard belongs to the containing Python reader. Confirm
        # the same envelope is accepted with one pair and empty raw counts.
        if any(row):
            raise ValueError("empty")
        envelope = b"".join(_varint(tag << 3 | 2) + b"\0" for tag in range(8, 13))
        control = reader["_floor_counts"](b"\x08\x01" + envelope, 1, "hf12")
        if not expected.items() <= control.items():
            raise ValueError("control")
        try:
            reader["_floor_counts"](envelope, 1, "hf12")
        except ValueError:
            return False
    return True


def _measure(cases, reader, source, *, accept=_accepted, pins=PINS):
    payload = "".join(" ".join(map(str, row)) + "\n" for _, row, _ in cases).encode()
    rust = _native(source, payload)
    if len(rust) != len(cases) or not set(rust) <= set(b"01"):
        raise ValueError("output")
    groups = {}
    python = bytearray()
    for (group, row, expected), bit in zip(cases, rust, strict=True):
        accepted = accept(reader, row)
        python.append(48 + accepted)
        counts = groups.setdefault(
            group, dict(accepted=0, rejected=0, differences=0, errors=0)
        )
        counts["accepted" if accepted else "rejected"] += 1
        counts["differences"] += python[-1] != bit
        counts["errors"] += expected is not None and expected != accepted
    unique = len({row for _, row, _ in cases})
    return dict(
        pins=pins,
        harness=_sha(source),
        cases=len(cases),
        unique=unique,
        input=_sha(payload),
        rust=_sha(rust),
        python=_sha(python),
        groups=groups,
        ok=unique >= 10_000
        and set(python) == set(b"01")
        and python == rust
        and not any(g["errors"] for g in groups.values()),
    )


def main():
    try:
        if len(sys.argv) != 1:
            raise ValueError("arguments")
        report = _measure(list(_cases()), *_sources())
    except (OSError, RuntimeError, ValueError, subprocess.SubprocessError):
        print("HF12-D failed", file=sys.stderr)
        return 2
    print(json.dumps(report, sort_keys=True))
    return int(not report["ok"])


if __name__ == "__main__":
    raise SystemExit(main())
