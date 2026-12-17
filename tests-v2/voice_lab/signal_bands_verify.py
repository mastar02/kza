"""Recompute SB1 from the sealed synthetic inputs. No network or user recordings."""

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


def native(packet):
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
    require(p.returncode == 0, "sb1_rust")
    return extract(p.stdout)


def extract(stdout):
    results = [
        line[len(MARK) :] for line in stdout.splitlines() if line.startswith(MARK)
    ]
    require(len(results) == 1, "sb1_receipt")
    rows = json.loads(results[0])
    require(type(rows) is list and len(rows) == 3 * (sb.FIXED + sb.ARCHIVE), "sb1_rows")
    return rows


def validate(row, data):
    require(type(row) is list and len(row) == 2, "sb1_schema")
    sha, bands = row
    require(sha == sb.digest(data), "sb1_pcm")
    if bands is not None:
        require(
            type(bands) is list
            and len(bands) == 4
            and all(type(i) is int and 0 <= i <= 100 for i in bands)
            and sum(bands) == 100,
            "sb1_points",
        )
    units = (data * 32768).astype("<i2")
    require(np.array_equal(units.astype("<f4") / np.float32(32768), data), "sb1_units")
    require(bands == sb.spectrum(units), "sb1_result")


def inputs(bank):
    table = sb.manifest(bank)
    require(sb.digest(table) == sb.SEAL, "sb1_table")
    return b"".join((table, *bank))


def measure(root):
    require(np.__version__ == "2.5.5", "sb1_numpy")
    bank = tuple(sb.bank(root))
    rows = native(inputs(bank))
    tested = 0
    for units in bank:
        x = units.astype("<f4") / np.float32(32768)
        for name in sb.ac.PROFILES:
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
        require(len(sys.argv) == 2 and __debug__, "sb1_argument")
        result = measure(Path(sys.argv[1]))
        print(encode(result).decode(), end="")
    except (
        exp.Invalid,
        ValueError,
        TypeError,
        MemoryError,
        OSError,
        subprocess.SubprocessError,
    ) as exc:
        print(
            str(exc)
            if isinstance(exc, exp.Invalid) and str(exc).startswith("sb1_")
            else "sb1_failed",
            file=sys.stderr,
        )
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
