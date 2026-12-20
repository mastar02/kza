"""FT57-S. Emit only verified synthetic f32 votes and the Python timeline digest.

Use the original producer checkout first on PYTHONPATH and this module
second. Pipe stdout into nexa-audiod's ignored synthetic_intervals test
(feature voice-lab). No samples, text, credentials, or actions cross the pipe.
"""

from pathlib import Path
import struct
import sys

import causal_inputs as inputs
from causal_sweep import PRESETS
import causal_voice as voice
from experiment import Invalid, Parser, require
from hybrid_run import encode, sha
from profile_stage import locked, record
from voice_design_capture import BAD
from voice_design_pass import PINS


def _bits(score):
    require(type(score) is float and 0 <= score <= 1, "ft57s_score")
    raw = struct.pack("<f", score)
    require(struct.unpack("<f", raw)[0] == score, "ft57s_precision")
    return struct.unpack("<I", raw)[0]


def _trace(row):
    def collect(lead, quiet, keep):
        result = []
        for start, stop, closed in voice.intervals(
            row, lead=lead, quiet_frames=quiet, keep=keep
        ):
            lo, end = start // voice.FRAME, stop // voice.FRAME
            decision = end + (quiet - keep if closed else 0)
            require(
                not start % voice.FRAME
                and not stop % voice.FRAME
                and 0 <= lo < end <= decision <= len(row),
                "ft57s_decision",
            )
            result.append([lo, end, closed, decision])
        return result

    return [collect(*p) for p in PRESETS]


def schedule(bank, inventory, scores):
    require(
        type(bank) is str
        and bank in ("ba1", "vd54")
        and type(inventory) is str
        and PINS.fullmatch(inventory)
        and type(scores) is list,
        "ft57s_identity",
    )
    if bank == "vd54":
        require(
            len(scores) == 480 and encode(scores[:240]) == encode(scores[240:]),
            "ft57s_mirror",
        )
        scores = scores[:240]
        require(scores.count(None) == 4, "ft57s_holes")
    else:
        require(len(scores) == 1204 and None not in scores, "ft57s_population")
    bits, output = [], []
    for row in scores:
        if row is None:
            bits.append(None)
            output.append(None)
            continue
        require(type(row) is list and 0 < len(row) <= 512, "ft57s_frames")
        bits.append([_bits(score) for score in row])
        output.append(_trace(row))
    pin = sha(encode([bank, inventory, PRESETS, output]))
    return dict(bank=bank, inventory=inventory, expected=pin, scores=bits)


def run(root, bank, pin):
    require(type(pin) is str and PINS.fullmatch(pin), "ft57s_pin")
    if bank == "vd54":
        bound, _, _, _ = inputs.load(root, pin)
        folder = root / inputs.FOLDER
        index = record(locked(folder / inputs.INDEX, pin), "ft57s_inputs")
        raw = locked(folder / "scores.json", index["files"]["scores.json"])
        scores = record(raw, "ft57s_scores")["scores"]
    else:
        require(bank == "ba1", "ft57s_bank")
        import causal_transfer

        bound, _, scores, _, _ = causal_transfer.load(root, pin)
    require(bound == pin, "ft57s_inventory")
    return schedule(bank, pin, scores)


def main(argv=None):
    p = Parser(description=__doc__, allow_abbrev=False)
    p.add_argument("root", type=Path)
    p.add_argument("--bank", required=True, choices=["vd54", "ba1"])
    p.add_argument("--inventory", required=True)
    args = p.parse_args(argv)
    try:
        data = encode(run(args.root, args.bank, args.inventory))
    except (Invalid, ImportError, OSError, struct.error, *BAD):
        print('{"error":"ft57s_invalid"}', file=sys.stderr)
        return 2
    sys.stdout.buffer.write(data)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
