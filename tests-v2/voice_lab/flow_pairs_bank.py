"""Deterministic native-format pairs made only from the two registered banks."""

from __future__ import annotations

import hashlib
import io
import json
import struct
import wave
from dataclasses import dataclass

import bridge_proof_inputs as proof
import corpus
import experiment as exp
from ablate_transcript import fingerprint
from experiment import require

SPLIT = "flow-pairs-v1"
FRAME = corpus.FRAME
WIDTH = 2
BLOCK = FRAME * WIDTH
EMPTY = bytes(BLOCK)
GAPS = (4, 8, 24, 40, 96)
PAIRS = 72
TOTAL = PAIRS * len(GAPS)
CONTRAST = ((0, 1), (7, 5), (2, 4), (12, 9))
NOISE = 12


def digest(data):
    return hashlib.sha256(data).hexdigest()


def encoded(data):
    return (
        json.dumps(data, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n"
    ).encode()


def sources(tune, guard):
    cases, inputs = {}, {}
    for name, root in (("tune", tune), ("guard", guard)):
        require(root.name == name, "wrong_bank")
        verified, inputs[name] = proof.bank(root)
        cases.update(verified)
    return cases, inputs


def plan(cases):
    """No trace, inference or capture data is available to this selector."""

    def key(v, phrase, profile):
        return f"tune-{v}-{phrase:03}-{profile}"

    pairs = []
    for block, (a, b) in enumerate(CONTRAST):
        for i in range(6):
            v, profile = divmod(i, 2)
            pairs.append(
                (
                    "requests",
                    key(v, a, profile),
                    key((v + block // 2) % 3, b, profile ^ (block % 2)),
                )
            )
    used = {k for _, a, b in pairs for k in (a, b)}
    remaining = {}
    for i in range(6):
        v, profile = divmod(i, 2)
        candidates = [
            key(v, n, profile)
            for n, (_, label) in enumerate(corpus.phrases("tune"))
            if label != "none" and key(v, n, profile) not in used
        ]
        remaining[i] = sorted(candidates, key=lambda k: digest(f"{SPLIT}/{k}".encode()))
        require(len(remaining[i]) >= 8, "request_grid")
    for order in (0, 1):
        for i in range(24):
            req = remaining[i % 6][4 * order + i // 6]
            voice, profile = (i + i // 3 + order) % 3, (i + order) % 3
            control = f"guard-{voice}-{2*i+order:03}-{profile}"
            pairs.append(
                ("control_first", control, req)
                if not order
                else ("control_last", req, control)
            )
    ids = [k for _, a, b in pairs for k in (a, b)]
    require(
        len(pairs) == PAIRS
        and len(set(ids)) == 2 * PAIRS
        and all(cases[k]["request"] is k.startswith("tune-") for k in ids),
        "wrong_pair_grid",
    )
    return pairs


def padding(key, frame):
    # Pairs of opposite signs have zero mean and a fixed absolute level.
    raw = hashlib.shake_256(f"{SPLIT}/{key}/{frame}".encode()).digest(FRAME // 2)
    return b"".join(
        struct.pack("<hh", a, -a) for x in raw for a in (NOISE if x & 1 else -NOISE,)
    )


@dataclass(frozen=True)
class Input:
    case: dict
    data: bytes
    replaced: tuple[int, ...]


def read(root, case):
    key = case["id"]
    path = root / (key + ".wav")
    require(not path.is_symlink(), "symlink_input")
    raw = path.read_bytes()
    require(digest(raw) == case["sha256"], "changed_wave")
    with wave.open(io.BytesIO(raw), "rb") as src:
        require(
            (
                src.getframerate(),
                src.getsampwidth(),
                src.getnchannels(),
                src.getnframes(),
            )
            == (corpus.HZ, WIDTH, 1, case["samples"]),
            "changed_wave",
        )
        pcm = bytearray(src.readframes(case["samples"]))
    require(len(pcm) == case["samples"] * WIDTH and not len(pcm) % BLOCK, "short_read")
    replaced = []
    for i in range(len(pcm) // BLOCK):
        if i * FRAME < case["end"] and (i + 1) * FRAME > case["onset"]:
            continue
        if pcm[i * BLOCK : (i + 1) * BLOCK] == EMPTY:
            pcm[i * BLOCK : (i + 1) * BLOCK] = padding(key, i)
            replaced.append(i)
    return Input(case, bytes(pcm), tuple(replaced))


def zone(item, start, stop, offset):
    c = item.case
    require(start <= c["onset"] < c["end"] <= stop, "body_cut")
    return dict(
        source=c["id"],
        source_sha256=c["sha256"],
        request=c["request"],
        action=c["action"],
        expected=c["expected"],
        profile=c["profile"],
        pause_ms=c["pause_ms"],
        onset=offset + c["onset"] - start,
        end=offset + c["end"] - start,
        body_sha256=digest(item.data[WIDTH * c["onset"] : WIDTH * c["end"]]),
        retained=[start, stop],
        filled_frames=[
            (i * FRAME - start + offset) // FRAME
            for i in item.replaced
            if start <= i * FRAME < stop
        ],
    )


def pair(first, second, number, kind, variant):
    gap = GAPS[variant]
    before = (first.case["end"] + FRAME - 1) // FRAME
    after = second.case["onset"] // FRAME
    require(
        first.case["samples"] // FRAME - before == 66 and after == 30, "source_margins"
    )
    right = min(after, gap // 2)
    cut_a, cut_b = (before + gap - right) * FRAME, (after - right) * FRAME
    zones = [
        zone(first, 0, cut_a, 0),
        zone(second, cut_b, second.case["samples"], cut_a),
    ]
    require(zones[0]["body_sha256"] != zones[1]["body_sha256"], "identical_bodies")
    data = first.data[: WIDTH * cut_a] + second.data[WIDTH * cut_b :]
    for z in zones:
        require(
            digest(data[WIDTH * z["onset"] : WIDTH * z["end"]]) == z["body_sha256"],
            "body_changed",
        )
    blocks = [data[i : i + BLOCK] for i in range(0, len(data), BLOCK)]
    # A full nonblank matching frame can occur only once. A clip touching
    # a naturally silent body is still checked in full by the analyzer.
    nonblank = [b for b in blocks if b != EMPTY]
    require(len(set(nonblank)) == len(nonblank), "repeated_nonblank_frame")
    audio = io.BytesIO()
    with wave.open(audio, "wb") as out:
        out.setparams((1, WIDTH, corpus.HZ, 0, "NONE", ""))
        out.writeframes(data)
    wav = audio.getvalue()
    key = f"tune-90-{number:03}-{variant}"
    case = dict(
        schema="nexa-synthetic-v1",
        id=key,
        split="tune",
        samples=len(data) // WIDTH,
        sha256=digest(wav),
    )
    labels = dict(
        id=key,
        sha256=case["sha256"],
        split=SPLIT,
        pair=number,
        kind=kind,
        gap_frames=gap,
        separation_samples=zones[1]["onset"] - zones[0]["end"],
        blank_body_frames=len(blocks) - len(nonblank),
        zones=zones,
    )
    return case, labels, wav


def build(tune, guard, directory, *, compare=False):
    cases, registered = sources(tune, guard)
    manifest, labels = bytearray(), bytearray()
    filled = blanks = frames = 0
    for i, (kind, a, b) in enumerate(plan(cases)):
        first, second = (
            read(tune if key.startswith("tune-") else guard, cases[key])
            for key in (a, b)
        )
        for variant in range(len(GAPS)):
            case, row, data = pair(first, second, i, kind, variant)
            path = directory / (case["id"] + ".wav")
            if compare:
                require(
                    not path.is_symlink() and exp.digest(path) == case["sha256"],
                    "pair_mismatch",
                )
            else:
                with path.open("xb") as handle:
                    handle.write(data)
            manifest.extend(encoded(case))
            labels.extend(encoded(row))
            filled += sum(len(z["filled_frames"]) for z in row["zones"])
            blanks += row["blank_body_frames"]
            frames += case["samples"] // FRAME
    for name, raw in (("manifest.jsonl", manifest), ("zones.jsonl", labels)):
        path = directory / name
        if compare:
            require(
                not path.is_symlink() and exp.digest(path) == digest(raw),
                "manifest_mismatch",
            )
        else:
            with path.open("xb") as handle:
                handle.write(raw)
    require(sources(tune, guard)[1] == registered, "changed_sources")
    protocol = dict(
        split=SPLIT,
        inputs=registered,
        pairs=PAIRS,
        cases=TOTAL,
        frames=frames,
        gaps=GAPS,
        sample_rate=corpus.HZ,
        frame=FRAME,
        noise_s16=NOISE,
        noise_rms=NOISE / 32768,
        filled_frames=filled,
        blank_body_frames=blanks,
        manifest_sha256=digest(manifest),
        zones_sha256=digest(labels),
    )
    return dict(protocol=protocol, protocol_sha256=fingerprint(protocol))


def source():
    src = exp.source()
    for name in (
        "flow_pairs.py",
        "flow_pairs_bank.py",
        "bridge_proof_inputs.py",
        "rebind_reads.py",
    ):
        src["runners"]["tests-v2/voice_lab/" + name] = exp.digest(exp.LAB / name)
    return src
