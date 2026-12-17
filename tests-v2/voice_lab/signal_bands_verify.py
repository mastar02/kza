"""Recompute SB1 from the sealed synthetic inputs. No network or user recordings."""

import hashlib
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

import experiment as exp
import signal_bands_reference as sb
from experiment import require
from hybrid_run import encode

MARK = b"SB1_BANK "
TEST = "pipeline::review::archive::signal_levels::oracle::sb1_pinned_bank"
TARGET = Path(__file__).resolve().parents[2]
PUBLIC = frozenset(
    {
        "sb1_argument",
        "sb1_numpy",
        "sb1_inventory",
        "sb1_levels",
        "sb1_profiles",
        "sb1_signal",
        "sb1_units",
        "sb1_size",
        "sb1_table",
        "sb1_payload",
        "sb1_rust",
        "sb1_receipt",
        "sb1_rows",
        "sb1_schema",
        "sb1_pcm",
        "sb1_points",
        "sb1_parseval",
        "sb1_round",
        "sb1_result",
        "sb1_recheck",
    }
)


def _check_packet(packet):
    """Check the actual stdin bytes, even when native() is called separately."""
    pos = (sb.FIXED + sb.ARCHIVE) * sb.HEADER.size
    require(type(packet) is bytes and len(packet) >= pos, "sb1_size")
    raw = memoryview(packet)
    require(sb.digest(raw[:pos]) == sb.SEAL, "sb1_table")
    for n, expected in sb.HEADER.iter_unpack(raw[:pos]):
        end = pos + 2 * n
        require(
            1 <= n <= sb.MAX_SAMPLES
            and end <= len(raw)
            and hashlib.sha256(raw[pos:end]).digest() == expected,
            "sb1_payload",
        )
        pos = end
    require(pos == len(raw), "sb1_payload")


def native(packet):
    _check_packet(packet)
    cmd = [
        "cargo",
        "test",
        "--release",
        "--offline",
        "--locked",
        "-p",
        "nexa-brain",
        "--lib",
        TEST,
        "--",
        "--ignored",
        "--exact",
        "--test-threads=1",
        "--nocapture",
    ]
    p = subprocess.run(
        cmd, cwd=TARGET, input=packet, capture_output=True, timeout=600, check=False
    )
    require(type(p.returncode) is int and p.returncode == 0, "sb1_rust")
    return extract(p.stdout)


def _rows(rows):
    require(
        type(rows) is list and len(rows) == len(sb.PROFILES) * (sb.FIXED + sb.ARCHIVE),
        "sb1_rows",
    )
    return rows


def _unsigned(token):
    # Every JSON numeric token must be an unsigned integer percentage.
    # This also rejects -0 before it can become an ordinary zero.
    require(len(token) <= 3 and token.isdecimal(), "sb1_points")
    return int(token)


def extract(stdout):
    require(type(stdout) is bytes, "sb1_receipt")
    # The Rust oracle prints one compact UTF-8 line terminated by LF. Cargo
    # may print other lines, but a carriage return cannot introduce a receipt.
    prefix, marker, tail = stdout.partition(MARK)
    require(
        marker and MARK not in tail and (not prefix or prefix.endswith(b"\n")),
        "sb1_receipt",
    )
    raw, ending, _ = tail.partition(b"\n")
    try:
        rows = json.loads(
            raw.decode("utf-8"),
            parse_int=_unsigned,
            parse_float=_unsigned,
            parse_constant=_unsigned,
        )
        _rows(rows)
        require(encode(rows) == raw + ending, "sb1_receipt")
        return rows
    except (ValueError, RecursionError):
        raise exp.Invalid("sb1_receipt") from None


def validate(row, data):
    require(type(row) is list and len(row) == 2, "sb1_schema")
    sha, bands = row
    units = sb.units(data)
    require(type(sha) is str and sha == sb.digest(data), "sb1_pcm")
    if bands is not None:
        require(
            type(bands) is list
            and len(bands) == 4
            and all(type(i) is int and 0 <= i <= 100 for i in bands)
            and sum(bands) == 100,
            "sb1_points",
        )
    require(bands == sb.spectrum(units), "sb1_result")


def inputs(bank):
    table = sb.manifest(bank)
    require(sb.digest(table) == sb.SEAL, "sb1_table")
    return b"".join((table, *bank))


def measure(root):
    require(np.__version__ == "2.5.5", "sb1_numpy")
    require(
        type(sb.ac.PROFILES) is tuple and sb.ac.PROFILES == sb.PROFILES,
        "sb1_profiles",
    )
    bank = tuple(sb.bank(root))
    rows = _rows(native(inputs(bank)))
    tested = 0
    for units in bank:
        x = units.astype("<f4") / np.float32(32768)
        for name in sb.PROFILES:
            view = x if name == "neutral" else sb.ac.signal.transform(x, name)[0]
            validate(rows[tested], view)
            tested += 1
    require(
        len(rows) == tested and sb.digest(sb.manifest(bank)) == sb.SEAL, "sb1_recheck"
    )
    return dict(
        schema="nexa-sb1-numpy-v1",
        synthetic_only=True,
        production_authorized_by_report=False,
        numpy=np.__version__,
        manifest_sha256=sb.SEAL,
        rows_sha256=sb.digest(encode(rows)),
        fixed=sb.FIXED,
        cuts=sb.ARCHIVE // 2,
        checked=tested,
        absent=sum(r[1] is None for r in rows),
    )


def main():
    try:
        require(len(sys.argv) == 2 and sys.argv[1] and __debug__, "sb1_argument")
        result = measure(Path(sys.argv[1]))
        print(encode(result).decode(), end="")
    except Exception as exc:
        code = (
            exc.args[0] if isinstance(exc, exp.Invalid) and len(exc.args) == 1 else None
        )
        print(
            code if type(code) is str and code in PUBLIC else "sb1_failed",
            file=sys.stderr,
        )
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
