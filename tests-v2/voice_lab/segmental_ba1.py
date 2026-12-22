"""WK266-A. Synthetic first crossings on whole FJ1 signals, in shadow only.

The caller supplies a causal observer reset for each wave and compares both
complete reports. P12 is the isolated SC2 reference, not operational FJ2.
Timing in a control group describes exposure and earns no request credit.
"""

from pathlib import Path
from typing import get_args

import numpy as np

import adapt_grid as grid
import experiment as exp
from experiment import Invalid, require
from function_journey_types import Control
from hybrid_run import encode, sha
import measure
import wake_journey_run as journey

ARMS = ("p12", "segmental", "union")
GROUPS = (*grid.GROUPS, "reference", "variant", "f02", "off_literal")


def _pair(raw, observe, stream, head):
    # Independent views on the same immutable bytes. Neither reader gets
    # case metadata, an anchor, a cropped interval or the other decision.
    samples = np.frombuffer(raw, dtype="<i2").astype(np.float32)
    samples /= np.float32(32768)
    signal = samples.tobytes()
    frames = samples.size // grid.FRAME
    vectors = stream(np.frombuffer(signal, dtype=np.float32))
    require(len(vectors) == frames, "wk266a_p12_length")
    p12 = grid.wake.scan(vectors, head)["first"]
    require(p12 is None or type(p12) is int and 12 <= p12 <= frames, "wk266a_p12_tick")
    try:
        segmental = observe(np.frombuffer(signal, dtype=np.float32))
    except Exception:
        raise Invalid("wk266a_observer") from None
    require(
        segmental is None or type(segmental) is int and 1 <= segmental <= frames,
        "wk266a_crossing",
    )
    first = min((t for t in (p12, segmental) if t is not None), default=None)
    return dict(p12=p12, segmental=segmental, union=first)


def _tags(case):
    yield from grid._tags(case)
    if case["request"]:
        yield case["cohort"]
        if case["goal"] == "f02":
            yield "f02"
            if case["cohort"] == "reference":
                yield "off_literal"


def _group(keys, cases, first):
    states = {arm: grid._states(keys, arm, cases, first) for arm in ARMS}
    base = states["p12"]
    result = dict(n=len(keys))
    for arm, now in states.items():
        earlier = {
            k for k in base["any"] & now["any"] if first[k][arm] < first[k]["p12"]
        }
        gained = now["timely"] - base["timely"]
        lost = base["timely"] - now["timely"]
        result[arm] = dict(
            any=len(now["any"]),
            missed=len(keys) - len(now["any"]),
            premature=len(now["premature"]),
            timely=len(now["timely"]),
            late=len(now["late"]),
            any_added=len(now["any"] - base["any"]),
            any_removed=len(base["any"] - now["any"]),
            timely_gained=len(gained),
            timely_lost=len(lost),
            timely_from_missing=len(gained - base["any"]),
            timely_from_late=len(gained & base["late"]),
            timely_from_premature=len(gained & base["premature"]),
            timely_to_missing=len(lost - now["any"]),
            timely_to_late=len(lost & now["late"]),
            timely_to_premature=len(lost & now["premature"]),
            premature_added=len(now["premature"] - base["premature"]),
            late_added=len(now["late"] - base["late"]),
            earlier=len(earlier),
            unsafe_advance=sum(
                k in now["premature"] or not cases[k]["request"] for k in earlier
            ),
            timely_from_onset_ms=measure.percentiles(
                [
                    (first[k][arm] * grid.FRAME - cases[k]["onset"]) / 16
                    for k in now["timely"]
                ]
            ),
        )
    return result


def _blockers(split, groups, arm):
    reasons = grid._blockers(split, groups, arm)
    if groups["all"][arm]["unsafe_advance"]:
        reasons.append("unsafe_advance")
    return reasons


def _summarize(cases, first, pins):
    require(first.keys() == cases.keys() == pins.keys(), "wk266a_rows")
    tags = {k: set(_tags(c)) for k, c in cases.items()}

    def panels(keys):
        return {
            name: _group([k for k in keys if name in tags[k]], cases, first)
            for name in GROUPS
        }

    def by(field, names):
        return {
            name: panels([k for k, c in cases.items() if c[field] == name])
            for name in names
        }

    splits = by("split", journey.fj.SPLITS)
    blockers = {}
    for arm in ARMS[1:]:
        blockers[arm] = list(
            dict.fromkeys(
                reason
                for split, group in splits.items()
                for reason in _blockers(split, group, arm)
            )
        )
    results = [[k, pins[k], first[k]["p12"], first[k]["segmental"]] for k in cases]
    return dict(
        schema="nexa-synthetic-wk266-ba1-v1",
        synthetic_only=True,
        independent_validation=False,
        physical_actions_measured=False,
        production_authorized_by_report=False,
        cases=len(cases),
        results_sha256=sha(encode(results)),
        groups=panels(cases),
        splits=splits,
        profiles=by("profile", grid.PROFILES),
        by_control={
            name: _group(
                [k for k, c in cases.items() if c["control"] == name], cases, first
            )
            for name in get_args(Control)
        },
        blockers=blockers,
    )


def evaluate(root: Path, observe, reverse: bool) -> dict:
    """Compare first one-based 80 ms end frames. Reverse only the wave order."""
    require(type(reverse) is bool and callable(observe), "wk266a_arguments")
    require(
        (grid.HZ, grid.FRAME, grid.TAIL, grid.wake.fit.WINDOW)
        == (16000, 1280, 12800, 12)
        and grid.wake.GATE_F32 == float(np.float32(0.9)),
        "wk266a_contract",
    )
    try:
        require(
            isinstance(root, Path) and root.is_absolute() and exp.outside(root) == root,
            "wk266a_root",
        )
        cases = journey._bank(root)
        before = sha(encode(list(cases.items())))
        assets = root / "assets"
        fixed = grid.wake.fixed_inputs(assets, False)
        paths = fixed[0]
        stream = grid.wake.Stream(paths)
        head = grid.wake.detector(paths[grid.wake.REFERENCE])
        files = journey.fj.files._Files()
        first, pins, seen = {}, {}, set()
        for key in reversed(cases) if reverse else cases:
            case = cases[key]
            raw = journey._pcm(root, case, files)
            require(
                type(raw) is bytes
                and len(raw) == case["samples"] * 2
                and len(raw) % (2 * grid.FRAME) == 0
                and len(raw) >= 2 * grid.FRAME * grid.wake.fit.WINDOW,
                "wk266a_pcm",
            )
            pin = sha(raw)
            require(pin not in seen, "wk266a_duplicate")
            seen.add(pin)
            pins[key] = pin
            first[key] = _pair(raw, observe, stream, head)
        files.verify()
        require(
            before
            == sha(encode(list(cases.items())))
            == sha(encode(list(journey._bank(root).items())))
            and grid.wake.fixed_inputs(assets, False) == fixed,
            "wk266a_changed",
        )
        return _summarize(cases, first, pins)
    except Invalid:
        raise
    except Exception:
        raise Invalid("wk266a_failed") from None
