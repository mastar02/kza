"""HF16-D. Compare project_coverage and the reader on complete synthetic blocks.

Linux only, no services. As in HF12-D, exercise the exact native functions on
pinned counter declarations. This is not an alternative wire decoder.
"""

import json
import re
import subprocess
import sys

import raw_pairs_cross as raw
from raw_pairs_cross import _varint as varint

PINS = {
    "validator": "a2a709a03028aa2ee0f1f89365f46ca12c61e62bc9beb2075b76c109d6d6d6d8",
    "schema": "dc36e5d24fbca0d829b895badbd21f4378a332f09732b35bed135b3ff5967fca",
    "reader": "6c27e4189838c1604156fb2c8b325e06ee0d2df4eaa8734a34646e4d0b51c2a0",
}
# Outer scalar counters, then floor scalars, then fields 8..13 in wire
# order. Neither starts nor ambient is part of these projections.
WIDTHS = (10, 7, 3, 3, 3, 3, 16, 3)
SIZE = sum(WIDTHS)

_HARNESS = """
use nexa_proto::v1::*;
fn main() {
    use std::io::{self, BufRead, Write};
    let mut out = io::BufWriter::new(io::stdout().lock());
    for line in io::stdin().lock().lines() {
        let line=line.unwrap();
        let mut numbers=line.split_ascii_whitespace().map(|s| s.parse::<u64>().unwrap());
        let block = CONSTRUCT;
        assert!(numbers.next().is_none());
        let projected = project_coverage(block,"hf16");
        // A positive verdict must preserve the complete requested block.
        if let Some(returned) = projected { assert!(returned == block); }
        // The same row must be immune to both a malformed partition and
        // one with all frames unknown. Neither consumes an input column.
        let raw = project_coverage(block,"hf12");
        for unknown in [0, block.measured_frames] {
            let mut extra = block;
            extra.ambient = Some(PrivateAmbientCoverage { unknown, ..Default::default() });
            assert!(project_coverage(extra,"hf16") == projected);
            assert!(project_coverage(extra,"hf12") == raw);
        }
        let allowed = projected.is_some();
        out.write_all(if allowed { b"1" } else { b"0" }).unwrap();
    }
    out.flush().unwrap();
}
"""


def _sources(*, voice_pairs=False, reset_pairs=False):
    if (
        type(voice_pairs) is not bool
        or type(reset_pairs) is not bool
        or (voice_pairs and reset_pairs)
    ):
        raise ValueError("mode")
    reader, _ = raw._sources()
    g = raw.GRPC.read_bytes()
    body = g[g.index(b"fn valid_raw_pairs(") : g.index(b"fn millis_u32(")]
    p = raw.PROTO.read_bytes()
    schema = p[
        p.index(b"message PrivateWakeCoverage {") : p.index(
            b"\n}", p.index(b"message PrivatePeerVoice {")
        )
        + 2
    ]
    if (
        raw._sha(body) != PINS["validator"]
        or raw._sha(schema) != PINS["schema"]
        or raw._sha(raw.WATCH.read_bytes()) != PINS["reader"]
    ):
        raise ValueError("pin")
    structs = {}
    code = "mod nexa_proto { pub mod v1 {"
    for name, fields in re.findall(r"message (\w+) \{([^}]+)\}", schema.decode()):
        info = re.findall(r"(\w+) (\w+) = (\d+);", fields)
        if [int(t) for _, _, t in info] != list(range(1, len(info) + 1)):
            raise ValueError("tags")
        structs[name] = info
        if name == "PrivateAmbientCoverage":
            code += "#[derive(Default)]"
        code += "#[derive(Clone,Copy,PartialEq)] pub struct " + name + "{"
        for typ, key, _ in info:
            ty = {"uint64": "u64", "PrivateWakeStarts": "Option<()>"}.get(
                typ, "Option<" + typ + ">"
            )
            code += "pub " + key + ": " + ty + ","
        code += "}"

    def build(name):
        if name == "uint64":
            return "numbers.next().unwrap()"
        fields = []
        for typ, key, _ in structs[name]:
            if (
                typ in ("PrivateWakeStarts", "PrivateAmbientCoverage")
                or (typ == "PrivateVoicePairs" and not (voice_pairs or reset_pairs))
                or (typ == "PrivateResetPairs" and not reset_pairs)
            ):
                fields.append(key + ": None")
                continue
            value = build(typ)
            if typ != "uint64":
                value = "Some(" + value + ")"
            fields.append(key + ": " + value)
        return name + "{" + ",".join(fields) + "}"

    block = build("PrivateWakeCoverage")
    extra = 60 if reset_pairs else 24 if voice_pairs else 0
    if block.count("numbers.next()") != SIZE + extra:
        raise ValueError("size")
    harness = _HARNESS.replace("CONSTRUCT", block)
    if voice_pairs or reset_pairs:
        harness = harness.replace('"hf16"', '"hf20"' if reset_pairs else '"hf18"')
    return reader, (code + "}}" + harness).encode() + body


def _scalars(values):
    return b"".join(
        varint(tag << 3) + varint(v) for tag, v in enumerate(values, 1) if v
    )


def _message(tag, data):
    return varint((tag << 3) | 2) + varint(len(data)) + data


def _accepted(reader, row):
    if len(row) != SIZE:
        raise ValueError("size")
    start = 0
    chunks = []
    for width in WIDTHS:
        chunks.append(_scalars(row[start : start + width]))
        start += width
    floor = chunks[1] + b"".join(_message(i, b) for i, b in enumerate(chunks[2:], 8))
    try:
        result = reader["coverage_block"](
            chunks[0] + _message(12, floor), mixed_voice=True
        )
    except ValueError:
        return False
    keys = ["mixed_" + k for k in reader["_PEER_VOICE"]]
    if tuple(result[k] for k in keys) != row[-3:]:
        raise ValueError("order")
    return True


def _row(low, soft, opportunities, assessed=0, positive=0):
    # A 100-frame run yields 26 sustained pairs and two windows per
    # floor band. Mixed evidence cannot borrow from any of those four,
    # or from the two soft windows, even though none was assessed.
    return (
        750,
        3,
        3,
        0,
        1,
        1,
        1,
        0,
        0,
        1,  # a joint group can have no simultaneous frames
        150 + low + soft,
        100 + low,
        26,
        10,
        12,
        11,
        1,
        2,
        0,
        0,
        2,
        0,
        0,
        50 + soft,
        25,
        15,
        2,
        0,
        0,
        100 + low,
        *([0] * 15),
        opportunities,
        assessed,
        positive,
    )


def _cases():
    for low in range(52):
        for soft in range(52):
            n = min(low, soft, (low + soft) // 25)
            for op in range(n + 2):
                yield "budget", _row(low, soft, op, op, op), op <= n
            yield "assessed", _row(low, soft, n, n + 1), False
            yield "positive", _row(low, soft, n, n, n + 1), False
    for low, soft in [(0, 0), (1, 24), (24, 1), (51, 49), (100, 500), (600, 0)]:
        n = min(low, soft, (low + soft) // 25)
        row = _row(low, soft, n)
        for k, v in enumerate(row):
            for mutation in sorted(
                {0, 1, 24, 25, 74, 75, 749, 750, 751, 269250, 270000, v + 1, raw.MAX}
            ):
                if mutation != v:
                    yield "one_change", row[:k] + (mutation,) + row[k + 1 :], None


def main():
    try:
        if len(sys.argv) != 1:
            raise ValueError("arguments")
        report = raw._measure(list(_cases()), *_sources(), accept=_accepted, pins=PINS)
    except (ValueError, OSError, RuntimeError, subprocess.SubprocessError):
        print("HF16-D failed", file=sys.stderr)
        return 2
    print(json.dumps(report, sort_keys=True))
    return int(not report["ok"])


if __name__ == "__main__":
    raise SystemExit(main())
