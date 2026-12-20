"""FT58-I2. Classify already validated synthetic FT57-BR readings over stdin.

Input text stays in memory. Only fixed categories keyed by the SHA-256 of
the original UTF-8 bytes leave the adapter. No observations authorize actions.
"""

import json
import os
from pathlib import Path
import re
import stat
import subprocess

import experiment as exp
from experiment import Invalid, require
from hybrid_run import sha
import journey_identity as provenance
from journey_inputs import git
import profile_stage as stage
import voice_design_pass as vd


_SCHEMA = "nexa-synthetic-ft58i-v2"
_BATCH = 4096
_RELEASE = re.compile(
    r"target/release/(?:deps|build/nexa-brain/[0-9a-f]{16}/out)/transfer_router-[0-9a-f]{16}"
)
_SUMMARY = re.compile(
    rb"test result: ok\. 1 passed; 0 failed; 0 ignored; 0 measured; [0-9]+ filtered out"
    rb"; finished in [0-9]+(?:\.[0-9]+)?s"
)
_FLAGS = (
    "named accepted requires_veto room_only targeted explicit_room "
    "other_slots reading proposal abstain"
).split()
# Closed projections in transfer_router.rs. A late state query can retain
# the weather or slow path, and a forecast or date is outside the four reads.
_STATES = {"light_state", "climate_state", "temperature"}
_READS = _STATES | {"time"}
_LIGHT = {
    "light_on",
    "light_off",
    "room_on",
    "room_off",
    "yellow",
    "brightness",
    "light_setting",
}
_ROUTES = {
    "rejected": ("REJECTED", {"blocked"}),
    "refusal_only": ("FAST_HOUSEHOLD", {"blocked"}),
    "household": ("FAST_HOUSEHOLD", {"other"}),
    "compound": ("COMPOUND", {"compound"}),
    "domotics": (
        "FAST_DOMOTICS",
        _LIGHT | {"ask_climate", "climate", "scene", "other"},
    ),
    "home_state": ("FAST_DOMOTICS", _STATES | {"clarify"}),
    "home_clarification": ("FAST_DOMOTICS", {"ask_scene", "clarify"}),
    "room_required": ("FAST_DOMOTICS", {"clarify"}),
    "media": ("FAST_HOUSEHOLD", {"other"}),
    "time": ("FAST_TIME", {"time", "other"}),
    "weather": ("FAST_WEATHER", _STATES | {"clarify", "other"}),
    "slow_llm": ("SLOW_LLM", _STATES | {"clarify", "unknown"}),
}
_CATEGORIES = {
    "room": {None, "escritorio", "living", "cocina", "hall", "other"},
    "object": {None, "light", "climate", "scene", "cover", "fan", "media_player"},
    "color": {None, "yellow", "other"},
}
_FIELDS = {"key", "path", "route", "intent", "percent", *_FLAGS, *_CATEGORIES}


def key(text: str) -> str:
    """No trimming, case folding or Unicode normalization."""
    require(vd.words._valid_text(text), "ft58i_text")
    return sha(text.encode("utf-8"))


def _texts(readings):
    require(type(readings) is dict and readings, "ft58i_readings")
    unique = {}
    for name, pair in readings.items():
        require(
            type(name) is str
            and name in vd.MODELS
            and type(pair) is tuple
            and len(pair) == 2
            and all(type(p) is dict and p for p in pair)
            and pair[0].keys() == pair[1].keys(),
            "ft58i_pair",
        )
        for column in pair:
            for pcm, item in column.items():
                require(
                    provenance.digest(pcm)
                    and type(item) is dict
                    and type(item.get("status")) is str,
                    "ft58i_input",
                )
                vd._check(name, item)
                if item["status"] != "truncated":
                    text = item["text"]
                    require(
                        unique.setdefault(key(text), text) == text, "ft58i_collision"
                    )
    return unique


def _stamp(binary):
    require(binary.resolve(strict=True) == binary, "ft58i_path")
    info = binary.lstat()
    require(
        stat.S_ISREG(info.st_mode)
        and info.st_uid == os.getuid()
        and stat.S_IMODE(info.st_mode) & 0o6022 == 0
        and os.access(binary, os.X_OK),
        "ft58i_mode",
    )
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns


def _target(binary, pin):
    wt = exp.ROOT
    require(
        provenance.digest(pin)
        and isinstance(binary, Path)
        and wt.is_absolute()
        and wt == wt.resolve(strict=True)
        and binary.is_absolute()
        and binary.is_relative_to(wt)
        and _RELEASE.fullmatch(binary.relative_to(wt).as_posix()),
        "ft58i_release",
    )
    stamp = _stamp(binary)
    head = git(wt, "rev-parse", "HEAD")
    require(
        provenance.revision(head)
        and Path(git(wt, "rev-parse", "--show-toplevel")) == wt
        and not git(wt, "status", "--porcelain", "--untracked-files=all")
        and exp.digest(binary) == pin
        and _stamp(binary) == stamp,
        "ft58i_target",
    )
    return head, stamp


def _receipt(raw, expected):
    row = stage.record(raw, "ft58i_json")
    require(
        row.keys() == _FIELDS
        and row["key"] == expected
        and all(type(row[k]) is bool for k in _FLAGS)
        and all(row[k] in choices for k, choices in _CATEGORIES.items())
        and (
            row["percent"] is None
            or (type(row["percent"]) is int and 0 <= row["percent"] <= 100)
        ),
        "ft58i_fields",
    )
    route, intent = row["route"], row["intent"]
    require(
        route in _ROUTES
        and row["path"] == "PATH_TYPE_" + _ROUTES[route][0]
        and intent in _ROUTES[route][1]
        and (row["accepted"] or route == "rejected")
        and row["reading"] == (intent in _READS)
        and row["room_only"] == (intent in {"room_on", "room_off"})
        and sum((row["reading"], row["proposal"], row["abstain"])) == 1,
        "ft58i_class",
    )
    command = route in {"domotics", "media"}
    settings = row["color"] is not None or row["percent"] is not None
    require(
        (command or not (settings or row["targeted"] or row["other_slots"]))
        and (intent not in _LIGHT or row["object"] == "light")
        and (
            not row["explicit_room"]
            or (
                route == "domotics"
                and intent in _LIGHT
                and not row["room_only"]
                and row["targeted"]
                and row["room"] is not None
            )
        )
        and (
            intent != "brightness"
            or (row["percent"] is not None and row["color"] is None)
        )
        and (
            intent != "yellow" or (row["percent"] is None and row["color"] == "yellow")
        )
        and (route in {"household", "compound"} or row["proposal"] == command)
        and (
            route not in {"rejected", "slow_llm", "refusal_only"}
            or not row["requires_veto"]
        )
        and (
            not (command or route in {"home_clarification", "time", "weather"})
            or row["requires_veto"]
        ),
        "ft58i_flags",
    )
    return row


def _responses(raw, order):
    n = len(order)
    require(type(raw) is bytes and len(raw) <= 512 + n * 1024, "ft58i_size")
    lines = raw.split(b"\n")
    require(
        len(lines) == n + 7
        and lines[:2] == [b"", b"running 1 test"]
        and lines[-5:-3] == [f"FT58I_END {n}".encode(), b"."]
        and _SUMMARY.fullmatch(lines[-3])
        and lines[-2:] == [b"", b""],
        "ft58i_envelope",
    )
    for digest, line in zip(order, lines[2:-5], strict=True):
        require(line.startswith(b"FT58I ") and len(line) <= 1024, "ft58i_line")
        yield digest, _receipt(line[6:], digest)


def _run(binary, stamp, texts, order):
    body = b"".join(
        json.dumps(
            dict(schema=_SCHEMA, key=digest, text=texts[digest]),
            ensure_ascii=False,
            separators=(",", ":"),
        ).encode("utf-8")
        + b"\n"
        for digest in order
    )
    require(_stamp(binary) == stamp, "ft58i_changed")
    proc = subprocess.run(
        [
            str(binary),
            "--exact",
            "synthetic_transfer_router",
            "--ignored",
            "--nocapture",
            "--quiet",
            "--test-threads=1",
        ],
        input=body,
        cwd=exp.ROOT,
        env={"PATH": "/usr/bin:/bin", "LC_ALL": "C", "CUDA_VISIBLE_DEVICES": ""},
        capture_output=True,
        check=False,
        timeout=120,
        start_new_session=True,
        umask=0o077,
    )
    require(
        type(proc.returncode) is int
        and proc.returncode == 0
        and proc.stderr == b""
        and _stamp(binary) == stamp,
        "ft58i_native",
    )
    return _responses(proc.stdout, order)


def inspect(root: Path, binary: Path, pin: str, readings: dict) -> dict[str, dict]:
    """Keep both ASR directions, excluding only truncated decodes. Require exact replay."""
    try:
        stage.private(root, folder=True)
        texts = _texts(readings)
        target = _target(binary, pin)
        ordered = sorted(texts)
        result = {}
        for reverse in (False, True):
            order = ordered[::-1] if reverse else ordered
            for i in range(0, len(order), _BATCH):
                for digest, row in _run(
                    binary, target[1], texts, order[i : i + _BATCH]
                ):
                    if reverse:
                        require(result[digest] == row, "ft58i_repeat")
                    else:
                        result[digest] = row
        require(_target(binary, pin) == target, "ft58i_changed")
        return result
    except (
        OSError,
        ValueError,
        TypeError,
        LookupError,
        AttributeError,
        RuntimeError,
        ArithmeticError,
        subprocess.SubprocessError,
    ):
        raise Invalid("ft58i_invalid") from None
