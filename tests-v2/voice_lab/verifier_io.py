"""VP2. Bind every verifier observation to the fixed synthetic H90 crops."""

from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path

import experiment as exp
import light_losses_inputs as history
import measure
import phase_repeat_inputs as strict
import recognize
from corpus import digest
from experiment import require
from rebind_reads import BANKS, same

# Manifest pins come from the earlier crop experiment. The first two
# digests here are the ordered H90 capture and its original Turbo reads.
INPUTS = {
    "tune": (
        "49b9702d7084bd8908688fd088d037b21afef77481f846909e758492039bf0c2",
        "ab958bfffc16a0973d5c29208932c35a99543cf7ef38c5a05f71d89a7ad0ac8b",
        348,
        112,
        68,
    ),
    "guard": (
        "c1717ee4a2ddf7e0d67efee5ab0408104342424a7be25f8e54bde0a734be396e",
        "810a6060d66c1797e728544752e0f859c758222dd4cb74d143a730d89974a76d",
        576,
        185,
        88,
    ),
    "holdout": (
        "40730cb80a7a65372dcb0d16c74aa9d80d5a4013aeb4acf73c11664589e6fc97",
        "1ba39c47bc1483983791ec7aa22f1507ea6cb8711fd89cdf4388cd96cd24b51d",
        280,
        152,
        46,
    ),
}
ARMS = {"base": 320, "candidate": 280, "control": 240, "repeat": 320}
SIMULATED = ("base", "candidate", "control")


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def encode(value):
    return (
        json.dumps(
            value,
            sort_keys=True,
            ensure_ascii=False,
            allow_nan=False,
            separators=(",", ":"),
        )
        + "\n"
    ).encode()


def checked(path, pin=None):
    require(
        path.is_file()
        and not path.is_symlink()
        and exp.outside(path) == path
        and path.stat().st_size <= 32 * 2**20,
        "vp2_input",
    )
    raw = path.read_bytes()
    require((pin is None or sha(raw) == pin) and raw.endswith(b"\n"), "vp2_changed")
    return [strict.parse(line) for line in raw.splitlines()]


def observation(row, key, clip, pcm_hash, expected, reference):
    identity = dict(
        id=key,
        clip=0,
        sha256=expected,
        start=clip["start"],
        end=clip["end"],
        pcm_f32le_sha256=pcm_hash,
    )
    require(
        row.keys() == identity.keys() | {"reads"}
        and same(identity, {k: row[k] for k in identity})
        and type(row["reads"]) is list
        and len(row["reads"]) == 4,
        "vp2_pair",
    )
    out = {}
    for (name, left), read in zip(ARMS.items(), row["reads"], strict=True):
        require(
            type(read) is dict
            and set(read) == {"name", "left_ms", "right_ms", "text", "latency_ms"}
            and read["name"] == name
            and type(read["left_ms"]) is type(read["right_ms"]) is int
            and read["left_ms"] == left
            and read["right_ms"] == 640 - left
            and type(read["text"]) is str
            and len(read["text"].encode()) <= 16384
            and type(read["latency_ms"]) in (int, float)
            and math.isfinite(read["latency_ms"])
            and read["latency_ms"] >= 0,
            "vp2_read",
        )
        out[name] = read
    require(
        out["base"]["text"] == out["repeat"]["text"] == reference,
        "vp2_unstable_reference",
    )
    return out


def bind(split, bank: Path, capture, reads, phase, seal):
    cap_pin, asr_pin, total, delivered, paired = INPUTS[split]
    manifest = bank / "manifest.jsonl"
    pins = {manifest: BANKS[split], capture: cap_pin, reads: asr_pin, phase: seal}
    require(
        len(pins) == 4 and bank.name == split and exp.outside(bank) == bank, "vp2_bank"
    )
    cases = checked(manifest, BANKS[split])
    events = checked(capture, cap_pin)
    frozen = checked(reads, asr_pin)
    changes = checked(phase, seal)
    require(
        len(cases) == len(events) == total
        and len(frozen) == delivered
        and len(changes) == paired,
        "vp2_counts",
    )
    corpus = {r["id"]: r for r in cases}
    require(
        len(corpus) == total
        and list(corpus) == [x["id"] for x in events]
        and all(len(x["clips"]) <= 1 for x in events),
        "vp2_grid",
    )
    for key in corpus:
        path = bank / (key + ".wav")
        require(not path.is_symlink() and path.is_file(), "vp2_wave")
    verified = {}
    it = iter(changes)
    for (case, i, clip, pcm), old in zip(
        recognize.bank(bank, capture), frozen, strict=True
    ):
        key = case["id"]
        require(
            old["id"] == key and i == old["clip"] == 0 and key not in verified,
            "vp2_order",
        )
        history.check_read(case, clip, old)
        if clip["kind"] == 5:
            verified[key] = observation(
                next(it, {}),
                key,
                clip,
                recognize.pcm_digest(pcm),
                case["sha256"],
                old["shadow"],
            )
    require(
        len(verified) == paired
        and next(it, None) is None
        and all(digest(path) == pin for path, pin in pins.items()),
        "vp2_inputs_changed",
    )
    return corpus, events, frozen, verified


def variant(events, frozen, verified, arm):
    """The only intervention is a fixed column of unmodified verifier text.

    Keep all timing metadata frozen for Brain. Costs of the new inferences
    are reported independently, not used to choose a reading.
    """
    require(arm in SIMULATED, "vp2_arm")

    def update(key, record):
        if record["kind"] != 5:
            require(key not in verified and record["kind"] == 1, "vp2_kind")
            return record
        return record | dict(shadow=verified[key][arm]["text"])

    frames = b"".join(
        encode(row | dict(clips=[update(row["id"], c) for c in row["clips"]]))
        for row in events
    )
    rows = b"".join(encode(update(row["id"], row)) for row in frozen)
    return {"capture.jsonl": frames, "reads.jsonl": rows}


def save(path, raw):
    with open(path, "xb", opener=lambda name, flags: os.open(name, flags, 0o600)) as f:
        require(f.write(raw) == len(raw), "vp2_short")
    require(digest(path) == sha(raw), "vp2_write")


def prepare(root, inputs):
    require(
        not root.exists() and root.parent.is_dir() and exp.outside(root) == root,
        "vp2_output",
    )
    root.mkdir(mode=0o700)
    pins = {}
    for arm in SIMULATED:
        (root / arm).mkdir(mode=0o700)
        for file, raw in variant(*inputs[1:], arm).items():
            save(root / arm / file, raw)
            pins[arm + "/" + file] = sha(raw)
    save(root / "inputs.json", encode(pins))
    return sha(encode(pins))


def receipts(root, inputs, arm, suggestion):
    cases = inputs[0]
    files = variant(*inputs[1:], arm)
    d = root / arm
    for file, raw in files.items():
        path = d / file
        require(
            exp.outside(path) == path
            and not path.is_symlink()
            and digest(path) == sha(raw),
            "vp2_replay_changed",
        )
    read = d / "reads.jsonl"
    cap = d / "capture.jsonl"
    proof = d / (suggestion + ".receipts.jsonl")
    recorded = checked(proof)
    report = measure.evidence(
        cases,
        BANKS[next(iter(cases.values()))["split"]],
        cap,
        read,
        proof,
        profile=(4, history.PROFILES[suggestion]),
    )
    rows = {}
    decoded = measure.rows_by_clip(read)
    for r in recorded:
        k = r["id"]
        require(k not in rows and same(r["clip"], 0), "vp2_duplicate")
        history.check_receipt(r, decoded[k, 0], report["reads_sha256"])
        rows[k] = r
    require(
        set(rows) == {k for k, _ in decoded} and not report["missing_read"],
        "vp2_missing",
    )
    require(
        digest(proof) == report["receipts_sha256"]
        and all(digest(d / f) == sha(raw) for f, raw in files.items()),
        "vp2_drift",
    )
    return rows, report
