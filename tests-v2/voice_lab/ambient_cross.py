"""AM337. Cross the pinned AM1 projection and wire reader on synthetic counts.

On Linux, run python3 -B tests-v2/voice_lab/ambient_cross.py without arguments.
The expected bits come from constructed blocks and targeted counterexamples.
They witness contract bounds, not reachability, requests or a live device.
No snapshot, RPC, audio, wall clock, or individual observation is an input.
"""

from collections import namedtuple
from itertools import product
import json
import subprocess
import sys

import mixed_voice_cross as mixed
import raw_pairs_cross as raw

PINS = mixed.PINS
_PC1 = (
    "measured_frames primary_frames probe_frames both_frames primary_alone "
    "probe_alone together censored_primary censored_probe censored_both"
).split()
_Ambient = namedtuple(
    "_Ambient",
    "unknown excluded cooldown cooldown_voice vad_rejected level_rejected "
    "opened ongoing too_short near_minimum published unsent interrupted "
    "censored bridgeable_pairs",
    defaults=(0,) * 15,
)
_HARNESS = """
use nexa_proto::v1::*;
fn main() {
    use std::io::{self, BufRead, Write};
    let mut out = io::BufWriter::new(io::stdout().lock());
    for line in io::stdin().lock().lines() {
        let line = line.unwrap();
        let mut numbers = line.split_ascii_whitespace().map(|s| s.parse::<u64>().unwrap());
        let block = PrivateWakeCoverage {
            PC_FIELDS
            starts: None, channel_floor: None,
            ambient: Some(PrivateAmbientCoverage { AM_FIELDS }),
        };
        assert!(numbers.next().is_none());
        let valid = valid_ambient_block(&block);
        let result = project_coverage(block, "am1");
        assert!(result == valid.then_some(block));

        let pc1 = PrivateWakeCoverage { ambient: None, ..block };
        assert!(!valid_ambient_block(&pc1));
        assert!(project_coverage(pc1, "am1").is_none());
        assert!(project_coverage(block, "pc1") == Some(pc1));
        // An unrelated invalid floor cannot grant, veto or leak into AM1.
        let extra = PrivateWakeCoverage {
            starts: Some(()),
            channel_floor: Some(PrivateChannelFloor {
                paired_frames: 0, low_frames: u64::MAX, sustained: 0, runs: 0,
                peer_quiet: 0, peer_raised: 0, peer_strong: 0, peer_voice: None,
                early_voice: None, soft: None, soft_voice: None, raw_pairs: None,
                mixed_voice: None, voice_pairs: None, reset_pairs: None,
            }),
            ..block
        };
        assert!(project_coverage(extra, "am1") == result);
        out.write_all(if valid { b"1" } else { b"0" }).unwrap();
    }
    out.flush().unwrap();
}
"""


def _sources():
    # Keep the exact checked declarations and functions. Replace only HF16's
    # synthetic stdin/stdout harness, never edit a source file or a service.
    reader, source = mixed._sources()
    decl, sep, rest = source.partition(b"use nexa_proto::v1::*;")
    validator = rest[rest.index(b"fn valid_raw_pairs(") :]
    if not sep or raw._sha(validator) != PINS["validator"]:
        raise ValueError("pin")
    harness = _HARNESS
    for name, fields, label, marker in (
        ("PrivateWakeCoverage", tuple(_PC1), "_COVERAGE", "PC_FIELDS"),
        ("PrivateAmbientCoverage", _Ambient._fields, "_AMBIENT", "AM_FIELDS"),
    ):
        header = "pub struct " + name + "{" + "".join(f"pub {k}: u64," for k in fields)
        if reader[label] != fields or decl.count(header.encode()) != 1:
            raise ValueError("schema")
        harness = harness.replace(
            marker, "".join(f"{k}: numbers.next().unwrap()," for k in fields)
        )
    return reader, decl + harness.encode() + validator


def _accepted(reader, row):
    if len(row) != 25:
        raise ValueError("size")
    wire = mixed._scalars(row[:10]) + mixed._message(13, mixed._scalars(row[10:]))
    try:
        data = reader["coverage_block"](wire, ambient=True)
    except ValueError:
        return False
    expected = dict(measured_frames=row[0], **_Ambient(*row[10:])._asdict())
    if (
        type(data) is not dict
        or data != expected
        or any(type(v) is not int for v in data.values())
    ):
        raise ValueError("projection")
    return True


def _fill(n, a):
    # All spare frames are rejected at the VAD gate. Rebalance after each
    # targeted mutation so a broken partition cannot mask another check.
    spare = n - sum(
        (a.unknown, a.excluded, a.cooldown, a.level_rejected, a.opened, a.ongoing)
    )
    if spare < 0:
        raise ValueError("budget")
    return a._replace(vad_rejected=spare)


def _blocks(n):
    # Fund disjoint bursts of 1, 7, 5+5 or 7+3 votes. Each opening already
    # paid one vote. Eight trailing quiet frames count toward ongoing.
    for one, seven, balanced, mixed_pair, pub, unsent, stop, gap, pending in product(
        range(3), range(3), range(3), *(range(2),) * 6
    ):
        pairs = balanced + mixed_pair
        short = one + seven + 2 * pairs
        complete = pub + unsent
        a = _Ambient(
            unknown=1 + gap,
            excluded=stop,
            cooldown=7 * pub,
            cooldown_voice=3 * pub,
            level_rejected=n // 20,
            opened=short + complete + stop + gap + pending,
            ongoing=8 * one + 14 * seven + 24 * pairs + 17 * complete,
            too_short=short,
            near_minimum=seven + mixed_pair,
            bridgeable_pairs=pairs,
            published=pub,
            unsent=unsent,
            interrupted=stop,
            censored=gap,
        )
        yield f"blocks_{n}", a, True
        yield "cooldown", a._replace(cooldown_voice=a.cooldown + 1), False
        # Give each impossible subset more than enough frames for its votes.
        near = short + 1 + mixed_pair
        excess = short // 2 + 1
        yield "near", a._replace(near_minimum=near, ongoing=a.ongoing + 6 * near), False
        yield (
            "pairs",
            a._replace(bridgeable_pairs=excess, ongoing=a.ongoing + 8 * excess),
            False,
        )
        if stop:
            yield "interruption", a._replace(excluded=0), False
        if gap:
            yield "censor", a._replace(unknown=1), False
        if pending:
            yield "two_pending", a._replace(opened=a.opened + 1), False
        elif a.opened:
            yield "extra_terminal", a._replace(opened=a.opened - 1), False


def _limits():
    # One fewer continuing frame must fail even if the frame partition
    # remains exact. A near closure may be inside a pair: 7+3 costs 24
    # continuing frames, 7+7 costs 28, never charge both witnesses twice.
    for name, cost, opened, changes in (
        ("short", 8, 1, dict(too_short=1)),
        ("near_votes", 14, 1, dict(too_short=1, near_minimum=1)),
        ("pair_votes", 24, 2, dict(too_short=2, bridgeable_pairs=1)),
        ("shared", 24, 2, dict(too_short=2, bridgeable_pairs=1, near_minimum=1)),
        ("both_near", 28, 2, dict(too_short=2, bridgeable_pairs=1, near_minimum=2)),
        ("published", 17, 1, dict(published=1)),
        ("unsent", 17, 1, dict(unsent=1)),
    ):
        for count in (1, 2, 7, 15):
            for delta in (-1, 0, 1):
                yield (
                    name,
                    _Ambient(
                        unknown=1,
                        opened=opened * count,
                        ongoing=cost * count + delta,
                        **{k: v * count for k, v in changes.items()},
                    ),
                    delta >= 0,
                )
    # Three pairs with four near closures need at least one 7+7 pair
    # and two 7+3 pairs. The looser independent bounds admit 72 frames.
    for pairs, near, minimum in ((3, 4, 76), (2, 3, 52), (4, 7, 108)):
        for cost in range(minimum - 4, minimum + 2):
            yield (
                "aggregate",
                _Ambient(
                    unknown=1,
                    opened=2 * pairs,
                    ongoing=cost,
                    too_short=2 * pairs,
                    near_minimum=near,
                    bridgeable_pairs=pairs,
                ),
                cost >= minimum,
            )


def _edges():
    # PC1 has no floor-mode horizon. Exercise standalone and censored
    # detector groups, including simultaneous and disjoint crossings.
    high = raw.MAX - raw.MAX % 750
    for n in (750, 1500, 270000, high):
        a = _Ambient(unknown=n)
        for left, right, both in ((1, 0, 0), (0, 1, 0), (0, 0, 1), (1, 1, 1)):
            pc = (n, 2, 2, 1, left, right, both, 0, 0, 0)
            yield "pc1", pc + a, True
            for i in (4, 5, 6):
                if pc[i]:
                    bad = list(pc)
                    bad[i + 3] = 2 if i == 6 else 1
                    yield "pc1_subset", tuple(bad) + a, False
        for p, q in ((1, 2), (2, 1)):
            yield "pc1_joint", (n, p, q, 0, 0, 0, 1, 0, 0, 1) + a, False
        yield "pc1", (n, 1, 1, 0, 0, 0, 0, 0, 0, 1) + a, True
        yield "pc1", (n, n, n, n, 0, 0, n, 0, 0, 0) + a, True
        for p, q, b in ((0, 1, 1), (1, 0, 1), (n, 1, 0)):
            yield "pc1_frames", (n, p, q, b, 0, 0, 0, 0, 0, 0) + a, False
        for total in (n - 1, n + 1):
            yield "block_length", (total,) + (0,) * 9 + _Ambient(unknown=total), False
        pc = (n,) + (0,) * 9
        yield "unknown", pc + _Ambient(excluded=n), False
        yield "partition", pc + _Ambient(unknown=n, excluded=1), False
        yield "partition", pc + _Ambient(unknown=n - 1), False
        yield (
            "cooldown_equal",
            pc + _Ambient(unknown=1, cooldown=n - 1, cooldown_voice=n - 1),
            True,
        )

    yield "zero", (0,) * 25, False
    yield "overflow", (750,) + (0,) * 9 + _Ambient(unknown=raw.MAX, excluded=751), False
    yield (
        "overflow",
        (high, raw.MAX, high + 1) + (0,) * 7 + _Ambient(unknown=high),
        False,
    )
    many = 1 << 61
    yield (
        "overflow",
        (high,)
        + (0,) * 9
        + _Ambient(unknown=1, excluded=high - 1 - many, opened=many, too_short=many),
        False,
    )
    base = (750,) + (0,) * 9 + _Ambient(unknown=750)
    for i in range(25):
        yield "max", base[:i] + (raw.MAX,) + base[i + 1 :], False


def _cases():
    for n in (750, 1500):
        pc = (n, 5, 6, 1, 2, 3, 1, 1, 1, 1)
        for group, a, expected in _blocks(n):
            yield group, pc + _fill(n, a), expected
        for group, a, expected in _limits():
            yield group, pc + _fill(n, a), expected
    yield from _edges()


def _measure():
    cases = list(_cases())
    result = raw._measure(cases, *_sources(), accept=_accepted, pins=PINS)
    result["oracle"] = raw._sha(bytes(48 + expected for _, _, expected in cases))
    result["ok"] &= result["cases"] == result["unique"] and (
        result["oracle"] == result["rust"] == result["python"]
    )
    return result


def main():
    try:
        if len(sys.argv) != 1:
            raise ValueError("arguments")
        result = _measure()
    except (ValueError, OSError, RuntimeError, subprocess.SubprocessError):
        print("AM337 failed", file=sys.stderr)
        return 2
    print(json.dumps(result, sort_keys=True))
    return int(not result["ok"])


if __name__ == "__main__":
    raise SystemExit(main())
