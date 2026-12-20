"""HF32-D. Bind two synthetic proof captures and their HF31 projection.

Keep the complete rows in memory for the next laboratory step. Only counts
and digests leave the verifier. Neither comparison establishes authorization.
"""

from pathlib import Path
import struct
import sys

import after_cut_score as hf31
import experiment as exp
from experiment import Invalid, require
from hybrid_run import encode, sha
from measure import TAIL_STATES

A = "d96b799521313f3ab6804c7e494760ff93bb316d"
B = "7d9d56e0363556c1d4169dd2693516d5002d732e"
MODES = {"cut-proof": "cut", "cut-proof-pilot": "cut-pilot"}
EXTRA = {"rms", "shadow", "command_tail"}


def _clip(c, where):
    require(
        type(c) is dict and c.get("kind") in (*hf31.WAKE, "Ambient", "FollowUp"),
        f"kind_{where}",
    )
    if c["kind"] not in hf31.WAKE:
        require(EXTRA.isdisjoint(c), f"non_wake_proof_{where}")
        return c

    # Only the synthetic Command and MultiRateWake consume an endpoint result.
    require(c.get("after_snapshot") is False, f"late_wake_{where}")
    rms = c.get("rms")
    require(type(rms) is float and 0 <= rms <= 1, f"rms_{where}")
    tail = c.get("command_tail")
    require(type(tail) is str and tail in TAIL_STATES, f"tail_{where}")
    shadow = c.get("shadow")
    require(type(shadow) is str, f"shadow_{where}")
    try:
        size = len(shadow.encode("utf-8"))
    except UnicodeError:
        raise Invalid(f"shadow_{where}") from None
    # Rust trim() uses Unicode White_Space. Python also strips U+001C..U+001F.
    nonempty = any(not ch.isspace() or "\x1c" <= ch <= "\x1f" for ch in shadow)
    require(size <= 4096 and c.get("shadow_nonempty") is nonempty, f"shadow_{where}")
    return {k: v for k, v in c.items() if k not in EXTRA}


def _observe(i, case, row, mode, trace, joined, arm):
    where = f"{arm}_{i}"
    require(
        type(row) is dict
        and row.get("schema") == "nexa-hf32c-v1"
        and row.get("mode") == mode
        and "observation" in row,
        f"proof_header_{where}",
    )
    old = row | dict(schema="nexa-hf31c-v1", mode=MODES[mode])
    obs = row["observation"]
    if obs is not None:
        require(
            type(obs) is dict
            and obs.keys() == hf31.OBS
            and type(obs["clips"]) is list
            and len(obs["clips"]) <= len(trace),
            f"proof_observation_{where}",
        )
        old["observation"] = obs | dict(
            first=_clip(obs["first"], f"{where}_first"),
            clips=[
                _clip(c, f"{where}_clips_{j}") for j, c in enumerate(obs["clips"], 1)
            ],
        )
    try:
        projected = hf31._observation(i, case, old, MODES[mode], trace, joined)
    except Invalid as exc:
        raise Invalid(f"{exc}_{where}") from None
    if projected is None:
        return None, None
    return {k: v for k, v in obs.items() if k != "elapsed_ms"}, projected


def _location(left, right):
    """Both observations already have closed keys. Never print a field value."""
    if type(left) is type(right) is dict:
        for key in sorted(left.keys() | right.keys()):
            if key not in left or key not in right:
                return f"_{key}"
            if not hf31.binder.same(left[key], right[key]):
                return f"_{key}" + _location(left[key], right[key])
    if type(left) is type(right) is list:
        for i, (a, b) in enumerate(zip(left, right), 1):
            if not hf31.binder.same(a, b):
                return f"_{i}" + _location(a, b)
        return "_count"
    return ""


def _identity(mode, a, b):
    return dict(
        mode=mode,
        revisions=[a, b],
        manifest_sha256=hf31.ba.MANIFEST,
        cache_sha256=hf31.CACHE,
    )


def acquire(root: Path, mode: str, a: Path, b: Path, repeat=None):
    """Authenticate A B and optionally B2 A2. Only the original pair is returned."""
    require(
        type(mode) is str
        and mode in MODES
        and (repeat is None or (type(repeat) in (tuple, list) and len(repeat) == 2)),
        "comparison",
    )
    paths = [a, b, *(repeat or ())]
    require(len(set(paths)) == len(paths), "comparison")
    cases, archive, events = hf31._inputs(root)
    captures, pins = [], []
    for folder, revision in zip(paths, (A, B, B, A)):
        rows, pin = hf31._capture(folder, revision, mode, events, archive["key"])
        captures.append(rows)
        pins.append(pin)

    prefix = hf31._prefix(True)
    proof, legacy = [], []
    for i, (case, wave) in enumerate(
        zip(cases.values(), archive["waves"], strict=True)
    ):
        event = events[case["id"]]
        raw = hf31.cache.read(root / hf31.ba.BANK, case["id"] + ".wav", case["sha256"])[
            44:
        ]
        # Include every skipped pilot row and every wave with no later delivery.
        hf31.ba.evidence.signal(wave, event, raw)
        joined = prefix + raw
        observed = [
            _observe(i, case, rows[i], mode, event["trace"], joined, arm)
            for rows, arm in zip(captures, ("a", "b", "b2", "a2"))
        ]
        full, projected = zip(*observed, strict=True)
        if repeat is not None:
            for arm, first, again in zip(
                ("a", "b"), full[:2], reversed(full[2:]), strict=True
            ):
                if not hf31.binder.same(first, again):
                    raise Invalid(
                        f"replica_disagreement_{arm}_{i}" + _location(first, again)
                    )
        if full[0] is not None:
            proof.append((i, *full[:2]))
            legacy.append((i, *projected[:2]))

    require(
        len(proof) == (24 if mode.endswith("-pilot") else hf31.ba.CASES), "population"
    )
    identity = _identity(mode, A, B)
    prior = _identity(MODES[mode], hf31.A, hf31.B)
    report = dict(
        schema="nexa-hf32d-v1",
        synthetic_only=True,
        independent_validation=False,
        physical_actions_measured=False,
        production_authorized_by_report=False,
        **identity,
        waves=len(proof),
        verified_waves=hf31.ba.CASES,
        evidence=pins,
        observation_sha256=sha(encode([identity, proof])),
        legacy_observation_sha256=sha(encode([prior, legacy])),
    )
    return report, (captures[0], captures[1])


def main(argv=None):
    p = exp.Parser(description=__doc__, allow_abbrev=False)
    p.add_argument("lab", type=Path)
    p.add_argument("--mode", choices=MODES, required=True)
    p.add_argument("--a", type=Path, required=True)
    p.add_argument("--b", type=Path, required=True)
    p.add_argument("--repeat", nargs=2, type=Path, metavar=("B2", "A2"))
    args = p.parse_args(argv)
    try:
        report, _ = acquire(args.lab, args.mode, args.a, args.b, args.repeat)
        sys.stdout.buffer.write(encode(report))
    except (
        Invalid,
        AttributeError,
        IndexError,
        KeyError,
        OSError,
        OverflowError,
        RecursionError,
        TypeError,
        ValueError,
        struct.error,
    ) as exc:
        reason = str(exc) if isinstance(exc, Invalid) else "malformed_input"
        print(f"HF32-D invalid: {reason}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
