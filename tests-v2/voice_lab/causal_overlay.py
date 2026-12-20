"""CV162. First causal interval vs. the first synthetic LP159-Q publication.

Read only the three pinned LP160-Q captures and their matching FT97 data.
Keep the reference envelope out of the decision. No ASR or home client.
See CAUSAL_OVERLAY.md for the scope of the measurement and import order.
"""

import os
from pathlib import Path
import subprocess
import sys

import causal_attachment as observer
import causal_join as join
from experiment import Invalid, Parser, require
from hybrid_run import encode, sha
import sealed_replay as replay

PLAN = "0d877e0b33b561e208dee3ca01cea65024eefe34b41defc1a9f8395f24d1fa59"
CAPTURE = "4854d5d7b363c6d0794495923c3cef4bd696a9a0"
TARGET = (
    "77b6005ca414ee890e8d0772c96a6c02b11b56bc",
    "5a3759944494cd30d14c7893e8063fc79915671978397bb1a44f95fabe5c2029",
)
BANKS = {
    "ba1": (
        "lp157-a01r",
        "c68af5ab1ae6c0eda4075c52edb0b3a6ef4e6dfc830d2d57209e98ff1469ddfa",
    ),
    "vd54": (
        "lp157-a54r",
        "7ab5a1954d3851a9ac0186993fd15eae5b5f0146f1019ad519efe131abe9522e",
    ),
    "vd86": (
        "lp157-a86r",
        "93c3bf95d41cad01466090fb1dbcf66294a1ae3873c21a19b3780a7692307287",
    ),
}


def _identity():
    # The capture is a historical input. Its original summary binds each
    # sealed_* file to the old checkout. The analysis also binds the new one.
    source = replay._sources()
    root = Path(__file__).resolve().parent
    require(
        replay.LAB == root
        and replay.exp.digest(root / "CAUSAL_OVERLAY.md") == PLAN
        and all(
            Path(m.__file__).resolve() == root / (m.__name__ + ".py")
            for m in (observer, join)
        ),
        "cv162_source",
    )
    return source, {
        path.name: replay.exp.digest(path)
        for path in (
            Path(m.__file__).resolve() for m in (observer, join, sys.modules[__name__])
        )
    }


def _decide(rows, activities):
    answers = []
    for row, activity in zip(rows, activities, strict=True):
        if row is None:
            require(activity is None, "cv162_hole")
            answers.append(None)
            continue
        native = row["arms"][1]
        clips = native["clips"]
        require(
            native["enabled"] is True and len(clips) == native["published"], "cv162_arm"
        )
        scores = [vad for vad, _rms in activity["activity"]]
        require(len(scores) == row["frames"], "cv162_frames")
        # A decision must not change the input later used for scoring.
        edge = {k: clips[0][k] for k in ("start", "end")} if clips else None
        answers.append(observer.attach(scores, edge))
    return answers


def report(root, suite):
    require(type(suite) is str and suite in BANKS, "cv162_suite")
    directory = replay.store.private(root, folder=True)
    source, files = _identity()
    name, pin = BANKS[suite]
    feed = replay._path(root, name)
    tape = replay.PINS[suite]
    ft = root / ("ft97-" + suite)
    archive = replay.ft97.bank._snapshot(ft)
    slots, events, activities, _ = replay.frames.verified(root, suite, tape)
    require(replay.frames._holes(slots) == replay.frames._HOLES[suite], "cv162_holes")
    frozen = b"".join(replay.frames.blocks(suite, slots, events, activities))
    require((len(frozen), sha(frozen)) == replay.frames._STREAMS[suite], "cv162_frames")
    base = replay._base(suite, dict(source, driver=CAPTURE), frozen)
    plan = replay.wire.layout(frozen)
    del frozen
    target, rows, snapshot = replay._read(feed, pin, base, plan)
    require((target["git"], target["sha256"]) == TARGET, "cv162_target")
    decisions = _decide(rows, activities)
    groups = join.evaluate(suite, slots, rows, decisions)
    result = encode(
        dict(
            schema="nexa-synthetic-cv162-v1",
            synthetic_only=True,
            recognition_measured=False,
            physical_actions_measured=False,
            independent_validation=False,
            production_authorized_by_report=False,
            suite=suite,
            sources=source,
            analysis=files,
            protocol=PLAN,
            native_target=target,
            capture=pin,
            ft97=tape,
            decisions_sha256=sha(encode(decisions)),
            groups=groups,
        )
    )
    require(
        (source, files) == _identity()
        and archive == replay.ft97.bank._snapshot(ft)
        and snapshot == replay.ft97.bank._snapshot(feed)
        and os.path.samestat(directory, replay.store.private(root, folder=True)),
        "cv162_changed",
    )
    return result


def run(root, suite, verify=None):
    require(type(suite) is str and suite in BANKS, "cv162_suite")
    dst = root / ("cv162-" + suite)
    if verify is None:
        require(not os.path.lexists(dst), "cv162_existing")
    else:
        replay.ft97.bank._pin(verify)
        before = replay.ft97.bank._snapshot(dst)
        require(before[1].keys() == {replay.SUMMARY}, "cv162_inventory")
    raw = report(root, suite)
    if verify is None:
        replay.store.store_new(root, dst, {replay.SUMMARY: raw})
    else:
        require(
            raw == replay.store.locked(dst / replay.SUMMARY, verify)
            and before == replay.ft97.bank._snapshot(dst),
            "cv162_mismatch",
        )
    return sha(raw)


def main(argv=None):
    p = Parser(allow_abbrev=False)
    p.add_argument("root", type=Path)
    p.add_argument("suite", choices=BANKS)
    p.add_argument("--verify")
    try:
        print(run(**vars(p.parse_args(argv))))
    except (
        Invalid,
        OSError,
        subprocess.SubprocessError,
        ValueError,
        TypeError,
        KeyError,
        IndexError,
        OverflowError,
        RecursionError,
    ):
        print("CV162: no verified result", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
