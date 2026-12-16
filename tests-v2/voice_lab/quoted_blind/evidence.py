"""Bind the sealed text set to the existing voice_lab.rs JSONL protocol."""

import hashlib
import json
import math
from pathlib import Path

import measure
import paired_brain_io as native
from experiment import Invalid
from island_reads_inputs import unique

CASES = Path(__file__).with_name("cases.tsv")
CASES_SHA = "abec0b03b555d398ecac7e734d081101b848bfa6f61c2ccad7f7d54ea1f486d9"
INPUT_SHA = "d01a580627e87d401de4c15d0164fb5fcec75e2682ffabdd84db5fc66baf6fdd"
PROFILES = {"silent": None, "turn_on": "turn_on", "turn_off": "turn_off"}
PATHS = {
    "PATH_TYPE_" + kind
    for kind in "UNSPECIFIED FAST_DOMOTICS FAST_HOUSEHOLD FAST_WEATHER FAST_TIME COMPOUND SLOW_LLM REJECTED".split()
}
PLAYBACK = {"completed", "silent", "cancelled", "unconfirmed", "timeout"}


def frozen() -> tuple[list[dict], dict[str, tuple[str, str]]]:
    data = CASES.read_bytes()
    if hashlib.sha256(data).hexdigest() != CASES_SHA:
        raise ValueError("different_frozen_cases")
    clips, labels = [], {}
    for line in data.decode("utf-8").splitlines():
        key, group, expected, text = line.split("\t")
        clip_id = "blind-" + key
        labels[clip_id] = group, expected
        clips.append(
            dict(
                schema="nexa-synthetic-v1",
                id=clip_id,
                clip=0,
                kind=1,
                score=0.90,
                solo=True,
                rms=0.04,
                samples=42000,
                shadow="",
                leading_speech_cut=False,
                command_tail="quiet",
                reads=[
                    dict(
                        text=text,
                        avg_logprob=-0.1,
                        compression_ratio=1.0,
                        no_speech_prob=0.001,
                    )
                ],
            )
        )
    return clips, labels


def canonical(clips: list[dict]) -> bytes:
    data = b"".join(
        (
            json.dumps(clip, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
            + "\n"
        ).encode()
        for clip in clips
    )
    if hashlib.sha256(data).hexdigest() != INPUT_SHA:
        raise ValueError("different_input_protocol")
    return data


def _finite(value: str) -> float:
    number = float(value)
    if not math.isfinite(number):
        raise ValueError("nonfinite")
    return number


def receipts(raw: bytes, profile: str, clips: list[dict]) -> tuple[dict, dict]:
    """Never salvage a partial run. No uncontrolled text in errors or output."""
    if type(raw) is not bytes or not raw.endswith(b"\n") or b"\r" in raw:
        raise ValueError("invalid_receipt_framing")
    lines = raw[:-1].split(b"\n")
    if len(lines) != len(clips):
        raise ValueError("wrong_receipt_count")
    expected_hash = list(bytes.fromhex(INPUT_SHA))
    rows = {}
    for clip, line in zip(clips, lines, strict=True):
        try:
            row = json.loads(
                line.decode("utf-8"),
                object_pairs_hook=unique,
                parse_float=_finite,
                parse_constant=_finite,
            )
            if type(row) is not dict:
                raise ValueError("non_object")
            native.validated(row, clip, expected_hash)
            if (
                row["id"] != clip["id"]
                or row["clip"] != clip["clip"]
                or row["multi_rate_gate"] is not None
                or (row["path"] is not None and row["path"] not in PATHS)
                or row["playback"] not in PLAYBACK
                or any(
                    type(p["body"].get("entity_id")) is not str for p in row["posts"]
                )
            ):
                raise ValueError("inconsistent_receipt")
        except (Invalid, ValueError, TypeError, KeyError, RecursionError):
            raise ValueError(f"invalid_receipt:{profile}:{clip['id']}") from None
        rows[clip["id"]] = row
    load = measure.mock_load(rows, (4, PROFILES[profile]), require_peak=True)
    return rows, load
