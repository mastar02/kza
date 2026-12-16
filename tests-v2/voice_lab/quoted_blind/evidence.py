"""Bind the sealed text set to the existing voice_lab.rs JSONL protocol."""

import hashlib
import json
import math
from pathlib import Path

import measure
import paired_brain_io as native
from experiment import Invalid
from island_reads_inputs import unique

from .seals import BLIND, RESERVE, THIRD, Seal

PROFILES = {"silent": None, "turn_on": "turn_on", "turn_off": "turn_off"}
PATHS = {
    "PATH_TYPE_" + kind
    for kind in "UNSPECIFIED FAST_DOMOTICS FAST_HOUSEHOLD FAST_WEATHER FAST_TIME COMPOUND SLOW_LLM REJECTED".split()
}
PLAYBACK = {"completed", "silent", "cancelled", "unconfirmed", "timeout"}


def frozen(bank: Seal) -> tuple[list[dict], dict[str, tuple[str, str]]]:
    if bank is BLIND:
        path = Path(__file__).with_name("cases.tsv")
    elif bank is RESERVE:
        path = Path(__file__).parent.with_name("quoted_reserve") / "cases.tsv"
    elif bank is THIRD:
        path = Path(__file__).parent.with_name("quoted_third") / "cases.tsv"
    else:
        raise ValueError("unknown_bank")
    if path.is_symlink() or path.parent.is_symlink():
        raise ValueError("unbound_cases")
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != bank.cases_sha:
        raise ValueError("different_frozen_cases")
    clips, labels = [], {}
    lines = data.decode("utf-8").splitlines()
    if len(lines) != bank.count:
        raise ValueError("wrong_case_count")
    for number, line in enumerate(lines, 1):
        key, group, expected, text = line.split("\t")
        if key != f"{bank.prefix}{number:03d}" or expected not in (
            "silent",
            "no_effect",
            "on",
            "off",
            "query",
        ):
            raise ValueError("inconsistent_label")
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


def canonical(clips: list[dict], bank: Seal) -> bytes:
    data = b"".join(
        (
            json.dumps(clip, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
            + "\n"
        ).encode()
        for clip in clips
    )
    if hashlib.sha256(data).hexdigest() != bank.input_sha:
        raise ValueError("different_input_protocol")
    return data


def _finite(value: str) -> float:
    number = float(value)
    if not math.isfinite(number):
        raise ValueError("nonfinite")
    return number


def receipts(
    raw: bytes, profile: str, clips: list[dict], bank: Seal
) -> tuple[dict, dict]:
    """Never salvage a partial run. No uncontrolled text in errors or output."""
    if type(raw) is not bytes or not raw.endswith(b"\n") or b"\r" in raw:
        raise ValueError("invalid_receipt_framing")
    lines = raw[:-1].split(b"\n")
    if len(lines) != len(clips):
        raise ValueError("wrong_receipt_count")
    expected_hash = list(bytes.fromhex(bank.input_sha))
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
