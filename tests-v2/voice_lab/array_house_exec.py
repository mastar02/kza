"""AR372. Run just the pinned synthetic house test. The driver checks source and rows."""

import hashlib
import os
from pathlib import Path
import stat
import subprocess

import experiment as exp
from experiment import require
import profile_stage as stage
import transfer_router as runner

BINARY = (
    "target/release/build/nexa-brain/99f236c716e65cbf/out/array_brain-99f236c716e65cbf"
)
PIN = "21ff1c65303f8bdaf597965789b687170e93f5d7a456d7c3ff1e7062d3e7b3e0"
TEST = "synthetic_array_brain"
LIMIT = 64 << 20


def _stamp(info):
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns


def target():
    """Bind the artifact built at 59300e57 in this checkout, never a PATH lookup."""
    binary = exp.ROOT / BINARY
    try:
        stamp = runner._stamp(binary)
        with os.fdopen(
            os.open(binary, os.O_RDONLY | os.O_NONBLOCK | os.O_NOFOLLOW), "rb"
        ) as stream:
            info = os.fstat(stream.fileno())
            require(
                stat.S_ISREG(info.st_mode)
                and _stamp(info) == stamp
                and hashlib.file_digest(stream, "sha256").hexdigest() == PIN
                and runner._stamp(binary) == stamp,
                "ar372_binary",
            )
        return binary, stamp
    except (OSError, RuntimeError):
        pass
    raise exp.Invalid("ar372_binary") from None


def _read(path, stamp):
    # stage.locked caps FT63 files at 16 MiB. array_brain allows 64 MiB.
    require(_stamp(stage.private(path)) == stamp, "ar372_file")
    body = stage.read(path, LIMIT)
    require(
        len(body) == stamp[2] and _stamp(stage.private(path)) == stamp, "ar372_file"
    )
    return body


def _run(binary, start, finish):
    result = subprocess.run(
        [str(binary), "--exact", TEST, "--ignored", "--quiet", "--test-threads=1"],
        stdin=subprocess.DEVNULL,
        cwd=exp.ROOT,
        capture_output=True,
        env={
            "PATH": "/usr/bin:/bin",
            "LC_ALL": "C",
            "CUDA_VISIBLE_DEVICES": "",
            "NEXA_ARRAY_INPUT": str(start),
            "NEXA_ARRAY_OUTPUT": str(finish),
        },
        check=False,
        timeout=900,
        start_new_session=True,
        umask=0o077,
    )
    lines = [line for line in result.stdout.splitlines() if line]
    slow = f"test {TEST} has been running for over 60 seconds".encode()
    require(
        result.returncode == 0
        and result.stderr == b""
        and lines
        and lines[:-1]
        in ([], [b"running 1 test", b"."], [b"running 1 test", slow, b"."])
        and runner._SUMMARY.fullmatch(lines[-1]),
        "ar372_runner",
    )


def execute(root, binary, stamp, body: bytes) -> bytes:
    """Stage one opaque synthetic batch privately. Never publish partial receipts."""
    require(
        isinstance(root, Path)
        and isinstance(binary, Path)
        and binary == exp.ROOT / BINARY
        and type(stamp) is tuple
        and len(stamp) == 5
        and all(type(n) is int for n in stamp)
        and type(body) is bytes
        and 0 < len(body) <= LIMIT,
        "ar372_input",
    )
    try:
        base = stage.private(root, folder=True)
        require(target() == (binary, stamp), "ar372_target")
        with stage.ks._directory(root) as parent:
            require(os.path.samestat(base, os.fstat(parent)), "ar372_root")
            with stage._scratch(root, parent) as (node, original):
                start, finish = node / "input.jsonl", node / "output.jsonl"

                def bound(*files):
                    require(
                        os.path.samestat(base, stage.private(root, folder=True))
                        and os.path.samestat(original, stage.private(node, folder=True))
                        and set(node.iterdir()) == set(files)
                        and runner._stamp(binary) == stamp,
                        "ar372_changed",
                    )

                bound()
                stage.publish(start, body)
                saved = _stamp(stage.private(start))
                require(_read(start, saved) == body, "ar372_input")
                bound(start)
                _run(binary, start, finish)
                bound(start, finish)
                require(_read(start, saved) == body, "ar372_input")
                output = _stamp(stage.private(finish))
                result = _read(finish, output)
                bound(start, finish)
                require(
                    _stamp(stage.private(start)) == saved
                    and _stamp(stage.private(finish)) == output,
                    "ar372_changed",
                )
                return result
    except (OSError, RuntimeError, ValueError, subprocess.SubprocessError):
        pass
    raise exp.Invalid("ar372_launch") from None
