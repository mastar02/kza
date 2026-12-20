"""VD58-U. Pair historical .52 af/ar with separate .58 bf/br on VD54.

Use twenty VD54-R index pins in af, bf, br, ar order, five blocks each
(start, other, stop, control-a, control-b). This order describes pairings.
The historical comparison cannot establish contemporaneous ABBA scheduling
or independent validation. Supply the .58 Git revision and binary SHA-256
separately. The producer, ASR and synthetic signals remain those of VD54-U.
Rebuilds on --verify are read-only.
"""

from pathlib import Path
import subprocess
import sys

import experiment as exp
import journey_identity as identity
import voice_design_complete as complete


def recheck(
    root: Path, revision: str, pin: str, pins: list[str], verify: str | None = None
) -> str:
    """Seal vd54r-safe58-complete.json once, or replay it against an external pin."""
    exp.require(
        identity.revision(revision)
        and identity.digest(pin)
        and all(
            revision != previous["git"] and pin != previous["sha256"]
            for previous in complete.TARGETS.values()
        ),
        "vd58u_target",
    )
    return complete._sealed(
        root,
        dict(a="vd54r-main", b="vd54r-safe58"),
        pins,
        verify,
        targets=dict(a=complete.TARGETS["a"].copy(), b=dict(git=revision, sha256=pin)),
        schema="nexa-synthetic-vd58-recheck-v1",
        comparison=dict(historical=True, concurrent_abba=False),
    )


def main(argv=None):
    parser = exp.Parser(description=__doc__, allow_abbrev=False)
    parser.add_argument("root", type=Path)
    parser.add_argument("--revision", required=True, action="append")
    parser.add_argument("--pin", required=True, action="append")
    parser.add_argument("--pins", required=True, action="append", nargs=20)
    parser.add_argument("--verify", action="append")
    args = parser.parse_args(argv)
    try:
        [revision], [pin], [pins] = args.revision, args.pin, args.pins
        [verify] = args.verify or [None]
        digest = recheck(args.root, revision, pin, pins, verify)
    except (
        exp.Invalid,
        OSError,
        RuntimeError,
        ValueError,
        TypeError,
        LookupError,
        ArithmeticError,
        AttributeError,
        subprocess.SubprocessError,
    ):
        print("VD58-U invalid", file=sys.stderr)
        return 2
    print(digest)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
