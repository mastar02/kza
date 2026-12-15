"""Derivar un piso sintético fuera de los segmentos de consensus-v1 verificado."""

from __future__ import annotations

import hashlib
import json
import os
import re
import sys
import tempfile
from pathlib import Path

import consensus as cs
import experiment as exp
from experiment import Invalid, require

VARIANT = "room-tone-v1"
# Generate bytes explicitly in little-endian order, independent of the host.
LEVELS = tuple(2 * (i & 15) - 15 for i in range(256))
LOW = bytes(n & 255 for n in LEVELS)
HIGH = bytes((n >> 8) & 255 for n in LEVELS)


def metadata(parent_pin, parent_stamp):
    return {
        "suite": cs.SUITE,
        "variant": VARIANT,
        "synthetic_only": True,
        "parent_manifest_sha256": parent_pin,
        "parent_provenance_sha256": parent_stamp,
        "sources": {
            **cs.generator_source(),
            "consensus_room.py": exp.digest(Path(__file__)),
        },
        "floor": {
            "generator": "SHAKE256(nexa/consensus/room-tone-v1/<decimal_seed>)",
            "clock": "absolute_sample_16000_hz",
            "pcm16le": "2*(byte&15)-15",
            "mask": "outside_parts_only",
        },
    }


def add_floor(row, wav):
    # assemble() emits a canonical header followed by one PCM chunk. Draw
    # even the skipped intervals so equal seeds align on absolute samples.
    domain = f"nexa/consensus/{VARIANT}/{row['seed']}".encode("ascii")
    noise = hashlib.shake_256(domain).digest(row["samples"])
    signal = bytearray(2 * len(noise))
    signal[::2] = noise.translate(LOW)
    signal[1::2] = noise.translate(HIGH)
    header = len(wav) - len(signal)
    for part in row["parts"]:
        a, b = 2 * part["start"], 2 * part["end"]
        signal[a:b] = wav[header + a : header + b]
    return wav[:header] + signal


class Recipe:
    """Replay both canonical manifests from the original speech alone."""

    def __init__(self, meta, provenance):
        self.parent_pin = meta["parent_manifest_sha256"]
        self.parent_stamp = meta["parent_provenance_sha256"]
        pair = self.parent_pin, self.parent_stamp
        require(
            all(re.fullmatch("[a-f0-9]{64}", value) for value in pair)
            and (not set(pair).intersection(cs.FROZEN_V1) or pair == cs.FROZEN_V1)
            and cs.encoded(metadata(*pair)) == provenance,
            "invalid_room_provenance",
        )
        self.stamp = cs.sha(provenance)
        self.original = hashlib.sha256()
        self.derived = hashlib.sha256()

    def apply(self, row, wav):
        self.original.update(cs.encoded(row))
        data = add_floor(row, wav)
        descriptor = {
            **row,
            "variant": VARIANT,
            "parent_wave_sha256": row["sha256"],
            "sha256": cs.sha(data),
            "provenance_sha256": self.stamp,
        }
        self.derived.update(cs.encoded(descriptor))
        return descriptor, data

    def finish(self, pin):
        require(self.original.hexdigest() == self.parent_pin, "parent_manifest")
        require(self.derived.hexdigest() == pin, "room_manifest")
        return {
            "variant": VARIANT,
            "parent_manifest_sha256": self.parent_pin,
            "parent_provenance_sha256": self.parent_stamp,
        }


def derive(source, pin, root):
    cases, identity = cs.validate(source, pin)
    require("variant" not in identity, "original_consensus_required")
    meta = metadata(pin, identity["provenance_sha256"])
    provenance = cs.encoded(meta)
    recipe = Recipe(meta, provenance)
    with (root / "provenance.json").open("xb") as out:
        out.write(provenance)
    with (root / "manifest.jsonl").open("xb") as manifest:
        for key, row in cases.items():
            name = key + ".wav"
            wav = cs.read_bytes(source / name, cs.MAX_WAV)
            require(cs.sha(wav) == row["sha256"], "changed_wave")
            descriptor, data = recipe.apply(row, wav)
            with (root / name).open("xb") as out:
                out.write(data)
            manifest.write(cs.encoded(descriptor))
    result = exp.digest(root / "manifest.jsonl")
    recipe.finish(result)
    require(cs.validate(source, pin)[1] == identity, "changed_source")
    return result


def main(argv=None):
    parser = exp.Parser(description=__doc__, allow_abbrev=False)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--consensus-sha256", required=True)
    args = parser.parse_args(argv)
    old = os.umask(0o077)
    try:
        source, root = exp.outside(args.source), exp.outside(args.output)
        require(
            not args.source.is_symlink()
            and not args.output.is_symlink()
            and not root.is_relative_to(source)
            and root.name == "consensus",
            "invalid_paths",
        )
        root.mkdir(mode=0o700)
        with tempfile.TemporaryDirectory(dir=root) as tmp:
            stage = Path(tmp) / "consensus"
            stage.mkdir(mode=0o700)
            pin = derive(source, args.consensus_sha256, stage)
            _, info = cs.validate(stage, pin)
            for item in stage.iterdir():
                item.rename(root / item.name)
        require(cs.validate(root, pin)[1] == info, "changed_inputs")
        print(json.dumps(info, sort_keys=True))
        return 0
    except (Exception, KeyboardInterrupt) as error:  # noqa: BLE001 - omit file names and decoder details.
        print(
            str(error) if isinstance(error, Invalid) else "invalid_room_bank",
            file=sys.stderr,
        )
        return 2
    finally:
        os.umask(old)


if __name__ == "__main__":
    sys.exit(main())
