"""AR380. Reconcile every aligned synthetic frame and a reverse replay.

Each process receives measured levels, voice activity and primary crossings
only. The bridge checks the first crossing of *all* four roles. Never send
the winning role, delivery time, expected bits, archive key or transcript.
"""

import hashlib
import math
import os
from pathlib import Path
import stat
from struct import Struct
import subprocess

import experiment as exp
from experiment import require
from hybrid_run import sha
import profile_stage as stage

PIN = "bd64cb463c75e2ff13534aa4b69b19e7130e28ecd9a20a91480bec0066c9750d"
HEADER = Struct("<8sI")
SIZE = Struct("<I")
FRAME = Struct("<8fB")
LIMIT = 1_600_000
COLUMNS = {"winner", "at", "delivery", "signal", "expected"}


def _stamp(info):
    return info.st_dev, info.st_ino, info.st_ctime_ns, info.st_mtime_ns, info.st_size


def _run(root, body):
    folder = root / "ar380-native"
    stage.private(root, folder=True)
    src = stage.private(folder, folder=True)
    binary = folder / "ar380-1"
    try:
        with os.fdopen(
            os.open(binary, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK), "rb"
        ) as f:
            fd = f.fileno()
            here = os.fstat(fd)
            stamp = _stamp(here)
            require(
                stat.S_ISREG(here.st_mode)
                and here.st_uid == os.getuid()
                and here.st_nlink == 1
                and stat.S_IMODE(here.st_mode) == 0o700
                and 0 < here.st_size <= 8 << 20
                and stamp == _stamp(binary.lstat())
                and hashlib.file_digest(f, "sha256").hexdigest() == PIN
                and stamp == _stamp(os.fstat(fd)),
                "ar380_identity",
            )
            proc = subprocess.run(
                [f"/proc/self/fd/{fd}"],
                pass_fds=(fd,),
                input=body,
                capture_output=True,
                cwd=exp.ROOT,
                check=False,
                env={"LC_ALL": "C"},
                timeout=60,
                umask=0o077,
            )
            require(
                proc.returncode == 0
                and proc.stderr == b""
                and stamp == _stamp(os.fstat(fd)) == _stamp(binary.lstat())
                and _stamp(src) == _stamp(stage.private(folder, folder=True)),
                "ar380_native",
            )
            return proc.stdout
    except (OSError, subprocess.SubprocessError):
        pass
    raise exp.Invalid("ar380_run") from None


def _entry(record):
    require(
        type(record) is dict
        and record.keys() == COLUMNS
        and all(type(record[k]) is int for k in COLUMNS - {"signal"})
        and type(record["signal"]) is bytes,
        "ar380_columns",
    )
    raw = record["signal"]
    n, left = divmod(len(raw), FRAME.size)
    winner, at = record["winner"], record["at"]
    want = record["expected"]
    require(
        not left
        and 0 <= winner < 4
        and 0 <= at < n <= min(1024, at + 4)
        and record["delivery"] >= at
        and want in (0, 1, 3, 7)
        and (record["delivery"] >= at + 4 or want <= 1)
        and (not want or at >= 15 and n == at + 4),
        "ar380_shape",
    )
    times = {}
    for i, frame in enumerate(FRAME.iter_unpack(raw)):
        mask = frame[-1]
        require(
            mask < 16 and all(0 <= v <= 1 and math.isfinite(v) for v in frame[:-1]),
            "ar380_frame",
        )
        for role in range(4):
            if mask & (1 << role):
                times.setdefault(role, i)
    require(times.get(winner) == at, "ar380_trigger")
    return n, times


def _decode(count, layout, raw):
    require(
        type(raw) is bytes
        and len(raw) == HEADER.size + 4 * sum(n + 1 for n, _ in layout)
        and len(layout) == count
        and HEADER.unpack_from(raw) == (b"AR380r1\n", count),
        "ar380_output",
    )
    pos = HEADER.size
    results = []
    for n, times in layout:
        require(SIZE.unpack_from(raw, pos) == (n,), "ar380_length")
        pos += 4
        block = raw[pos : pos + n * 4]
        pos += n * 4
        for i, v in enumerate(block):
            if v:
                frame, role = divmod(i, 4)
                require(
                    v in (1, 3, 7) and frame >= 18 and times.get(role) == frame - 3,
                    "ar380_mask",
                )
        results.append(block)
    require(pos == len(raw), "ar380_trailing")
    return results


def _pass(records, execute):
    require(type(records) is list and 1 <= len(records) <= 16384, "ar380_cases")
    data = bytearray(HEADER.pack(b"AR380v1\n", len(records)))
    layout = []
    total = 0
    for row in records:
        n, times = _entry(row)
        total += n
        require(total <= LIMIT, "ar380_budget")
        data.extend(SIZE.pack(n))
        data.extend(row["signal"])
        layout.append((n, times))
    body = bytes(data)
    out = execute(body)
    validated = _decode(len(records), layout, out)
    return validated, dict(
        cases=len(records), frames=total, request=sha(body), response=sha(out)
    )


def compare(root: Path, records):
    """Re-run both traversals, including all non-decision frames."""

    def invoke(body):
        return _run(root, body)

    forward, a = _pass(records, invoke)
    reverse, b = _pass(records[::-1], invoke)
    require(forward == reverse[::-1] and a["frames"] == b["frames"], "ar380_order")
    verdicts = []
    for row, masks in zip(records, forward, strict=True):
        winner, at = row["winner"], row["at"]
        complete = len(masks) == 4 * (at + 4)
        v = masks[-4 + winner] if complete else 0
        # When the publication is shorter, even an acoustic objection
        # visible retrospectively was too late to affect that delivery.
        value = v if row["delivery"] >= at + 4 else v & 1
        require(value == row["expected"], "ar380_reference")
        verdicts.append(value)
    return verdicts, dict(native=PIN, forward=a, reverse=b)
