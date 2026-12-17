"""WN8-E. Reconstruct the sealed synthetic windows before any Turbo call."""

from collections import Counter
from dataclasses import dataclass
from pathlib import Path
import signal
import sys

import numpy as np

import experiment as exp
from experiment import require
from hybrid_run import encode, sha
import profile_stage as store
import wake_journey_run as journey
import wake_posterior_cache as front

PLAN = "d0c3de361facd9de747bc6e13ea1d728bc394d1b591a7c4d4c41d4da350e0613"
MODEL = "5e32c05ee3a84eb0ae80a9e4863e5bbb25b5ade4c7f5ce3d419b59ca88ec306e"
WN6 = "4a49293d434e81e573260940fa69441c8a353b90e1e1faddef880928242229e5"
WN7 = "01124385c67230640aa70cb42ec7c7ea6f21d70b8f5e9d5b5bcf3bd785da2f2b"
FJ = "d78bdb556b21d6ec07c5f47f3228288f05ef458515b3d851126ae25903c153c9"
COUNTS = {"fit": 7884, "transfer": 1468 + 1099}
FRAME = 1280


def source():
    require(
        exp.digest(exp.LAB / "WAKE_ENCODER.md") == PLAN
        and exp.digest(exp.LAB / "WAKE_ENCODER_MODEL.md") == MODEL
        and sha(encode(front.source())) == WN6
        and sha(encode(journey.source())) == WN7
        and journey.wn6.fit.cache is front
        and front.old.data.F == FRAME,
        "wn8_plan",
    )
    return dict(
        plan=PLAN, model=MODEL, wn6=WN6, wn7=WN7, inputs=exp.digest(Path(__file__))
    )


def key(clip):
    require(
        type(clip) is np.ndarray
        and clip.ndim == 1
        and clip.dtype == np.dtype("<f4")
        and clip.flags.c_contiguous
        and 2 * FRAME <= len(clip) <= FRAME * 103
        and len(clip) % FRAME == 0
        and np.isfinite(clip).all()
        and clip.min() >= -1
        and clip.max() < 1
        and np.array_equal(clip * 32768, np.rint(clip * 32768)),
        "wn8_s16",
    )
    return sha(clip.tobytes())


@dataclass
class Population:
    split: object
    slots: list
    before: dict | None = None
    cases: dict | None = None
    journey_rows: list | None = None

    def inventory(self):
        purpose = "fit" if self.before is None else "transfer"
        length = COUNTS[purpose]
        require(len(self.slots) == length, "wn8_size")
        seq = []
        for part, idx, pin, clip in self.slots:
            require(key(clip) == pin, "wn8_clip")
            clip.setflags(write=False)
            seq.append((part, idx, pin, len(clip)))
        return dict(
            purpose=purpose,
            count=length,
            agenda=sha(encode(seq)),
            fit=sha(encode(self.split.inventory)),
            before=None if self.before is None else sha(encode(self.before)),
            journey=None
            if self.journey_rows is None
            else journey._inventory(self.journey_rows),
        )


def _transfer(root, split):
    wn6 = journey.wn6
    ref = wn6._baseline(root, 1, wn6.source()["old"])
    prior = ref["observations"]
    wn6.pairs._validated(prior)
    raw_rows, trace = wn6.old.inputs(root)
    require(encode(trace) == encode(ref["wn1_trace"]), "wn8_history")
    start = wn6.old.initial.score.front.engine(root)
    slots = []
    counts = Counter()
    for bench, row, raw in raw_rows:
        i = counts[bench]
        counts[bench] += 1
        refrow = prior[bench][i]
        full = sha(raw)
        require(full not in split.exposures, "wn8_overlap")
        timing, clip = wn6.old.score.window.window(start, raw)
        observed = dict(row, trace=timing, pcm_sha256=full)
        expected = {k: v for k, v in refrow.items() if k not in ("probs", "address")}
        require(
            encode(observed) == encode(expected)
            and (clip is None) == (refrow["probs"] is None),
            "wn8_pair",
        )
        if clip is not None:
            pin = key(clip)
            require(pin not in split.windows, "wn8_slice")
            slots.append((bench, i, pin, clip))
    require(
        counts == {"ba15": 1152, "wn4v": 384} and len(slots) == ref["ready"] == 1468,
        "wn8_sources",
    )

    cases = journey._bank(root)
    rows = []
    for r, clip in journey._signals(
        root, cases, False, split.exposures, split.windows, dict(window=[])
    ):
        if clip is not None:
            slots.append(("fj1", len(rows), key(clip), clip))
        rows.append(r)
    require(
        journey._inventory(rows) == FJ
        and len(rows) == 1204
        and len(slots) == COUNTS["transfer"],
        "wn8_journey",
    )
    return Population(split, slots, prior, cases, rows)


def population(root, purpose):
    store.private(root, folder=True)
    if purpose == "fit":
        split, slots = front._cold(root)
        require((len(split.train), len(split.held)) == (7344, 540), "wn8_train")
        return Population(split, slots)
    require(purpose == "transfer", "wn8_population")
    return _transfer(root, front.original(root))


def unchanged(root):
    front.upstream(root)
    front.old._unchanged(root, front.old.source())
    journey._bank(root)
    journey.wn6._baseline(root, 1, journey.wn6.source()["old"])


def main(argv=None):
    p = exp.Parser(description=__doc__, allow_abbrev=False)
    p.add_argument("root", type=Path)
    p.add_argument("purpose", choices=COUNTS)
    args = p.parse_args(argv)
    try:
        git, plan = exp.source(), source()
        inventory = population(args.root, args.purpose).inventory()
        unchanged(args.root)
        require(exp.source() == git and source() == plan, "wn8_changed")
        print(encode(inventory).decode().strip())
    except KeyboardInterrupt:
        print("wn8_interrupted", file=sys.stderr)
        return 130
    except Exception as error:
        reason = str(error) if isinstance(error, exp.Invalid) else ""
        print(
            reason
            if reason
            in {
                "wn8_plan",
                "wn8_overlap",
                "wn8_size",
                "wn8_s16",
                "wn8_sources",
                "wn8_pair",
                "wn8_clip",
                "wn8_train",
                "wn8_journey",
                "wn8_history",
                "wn8_slice",
                "wn8_changed",
            }
            else "wn8_inputs_failed",
            file=sys.stderr,
        )
        return 2
    return 0


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, exp.terminate)
    sys.exit(main())
