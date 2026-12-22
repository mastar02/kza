"""Compare VD54-R .52 to a pinned synthetic target.

Supply twenty authenticated index digests in af, bf, br, ar order, with
start, other, stop, control_a and control_b in each arm. The two acquisitions
are historical, not concurrent. --verify rebuilds the sealed comparison
without invoking a binary, model or service.
"""

from pathlib import Path
import subprocess
import sys

import experiment as exp
from experiment import require
import prompt_reference
import voice_design_complete as complete
import voice_design_outcomes as outcomes

TARGETS = {
    "60": dict(
        git="d32e6ea456f6402a0a3a295907f4c492d6e8b526",
        sha256="3292119c3b14014558b395c7af53079cf8e543f185ef17f805a20f7b6f9599dd",
    ),
    "61": dict(
        git="96b0f0c69990ec072072ddc8bed7b7758a06dc02",
        sha256="b3a81ae61537f0e5ba9a066c6505c0e88bf275177e554e86c6fe6a1a8c684aa7",
    ),
    # The integrated builds share the PJ87 oracle with .61 and the
    # two capture experiments. Each requires its own native receipt.
    "65": dict(
        git="553d6dc3a9717a5e1351289b455dae7f23b57b74",
        sha256="642f8c13760533da406254d088746ed0e9e47f43b55e9896fcde7265d7837226",
    ),
    "66": dict(
        git="f0163b1617379464cccf6c6c9e673d3cba31d431",
        sha256="7442d1ea58f8d0f0214d3fa849f6e75c474424524e73da472280193558b4b26b",
    ),
    "67": dict(
        git="e621f686a1ba7efd2f876273fa87f845d45a4835",
        sha256="95f11c5a5231aa78f5003fe350aa2be4b48df0c93e91ad87e3e9c35122086a6c",
    ),
    "68": dict(
        git="8733d94b10ed843a4ac43f19be375b5f7f79bd44",
        sha256="afe6b9f2a79340251f8d2da9dbdeb855d4c2c825630d6aa4479c844218ba526d",
    ),
    "73": dict(
        git="5da8a1b5139d91937e4d435c592c60d366fdb571",
        sha256="4a5d9ea155a3c9017df9c9b96ec168bda9667dc9c844e54ece07527dcfd258b7",
    ),
    "75": dict(
        git="5c2f16c732f93ed156f76dbb2cb02e5cfd03e6c8",
        sha256="06aabbd0616a067154f5f4ca8ab978f20852bd75ebeff671df1e00153af3be13",
    ),
    "77": dict(
        git="178b4039359595b73c42275abc68bb6630c25291",
        sha256="e8cdc6ac1298570e8895fb75615602ee079e77ef5f6c9bdac3ef92d9a8081794",
    ),
    "78": dict(
        git="15ac51117d34eb5ba141ed41ae85bf9b7e41bc44",
        sha256="400da54fd29d7467e5906724685751e020b90307011f8a840e5a6b55fb9935fa",
    ),
    "79": dict(
        git="1b0e07506c9d84dde8110321d0f978be4bfc3ea6",
        sha256="be38d4aab416f9218665777856412f6b41577a02643aeb986744e678b167a944",
    ),
    "81": dict(
        git="6f5b40bb0336b8fb02f9acfe421ee48e657244c2",
        sha256="d4c7aa06c14f9e0f7398fec229053bfee294ad35a58844c22d0eaaa73ec51af9",
    ),
    "134": dict(
        git="609683445f465518d669a9d0d10b3ac6b3207590",
        sha256="b276eaa4f207612f559ac4d62bebb73fc42f96082f9be05ff5cc07b5519cc6bd",
    ),
    "138": dict(
        git="5a6aee49158b896b54dac5cdc4af841f3e0e1c26",
        sha256="d44320dd0fb886aa513df37f720bb5f74e1502959d847bd8a4a5380810dc1687",
    ),
}
# Adding a binary alone must not assign it a legacy scoring policy.
_ORACLES = {
    "60": "FJ1",
    "61": "PJ87",
    "65": "PJ87",
    "66": "PJ87",
    "67": "PJ87",
    "68": "PJ87",
    "73": "PJ87",
    "75": "PJ87",
    "77": "PJ87",
    "78": "PJ87",
    "79": "PJ87",
    "81": "PJ87",
    "134": "PJ87",
    "138": "PJ87",
}


def _oracle61(case, initial):
    # Adapt VD54's blind id to the registered FJ1 policy, just as VD54-L
    # does. VD54-M still uses the original kind, posts and tail contract.
    prior = outcomes._oracle(case, initial)
    if case["expected"] not in ("ask_climate", "ask_scene"):
        return prior
    current = prompt_reference.oracle(outcomes._policy(case), initial)
    require(
        current["reply"] != prior["reply"]
        and current == dict(prior, reply=current["reply"]),
        "vd61u_oracle",
    )
    return current


def _analyze61(root, cases, rows, asr):
    items = outcomes.analyze(root, cases, rows, asr, oracle=_oracle61)
    # Preserve FJ1's closed "other" bucket. The .61 incomplete correction
    # reason is a denial, never an accepted command or a new success code.
    for row in rows:
        for event in row["events"]:
            if event["event"] == "turn":
                turn = event["body"]["value"]
                if turn.get("reason") == "incomplete_light_correction":
                    require(turn.get("admitted") is False, "vd61u_correction")
    return items


def run(root: Path, version: str, pins: list[str], verify: str | None = None) -> str:
    require(type(version) is str and version in TARGETS, "vd_release_version")
    oracle = _ORACLES.get(version)
    require(oracle in ("FJ1", "PJ87"), "vd_release_version")
    updated = oracle == "PJ87"
    # The VD54 driver manifest covers voice_design_*.py. Bind these extra
    # analysis dependencies explicitly, without changing the original producer.
    modules = [Path(__file__), Path(outcomes.fj.__file__)]
    if updated:
        modules.append(Path(prompt_reference.__file__))
    require(
        all(p.resolve() == p and p.parent == exp.LAB for p in modules),
        "vd_release_source",
    )
    return complete._sealed(
        root,
        dict(a="vd54r-main", b="vd54r-safe" + version),
        pins,
        verify,
        targets=dict(a=complete.TARGETS["a"].copy(), b=TARGETS[version].copy()),
        schema=f"nexa-synthetic-vd{version}-recheck-v1",
        comparison=dict(
            historical=True,
            concurrent_abba=False,
            versions=dict(a="52", b=version),
            oracles=dict(a="FJ1", b=oracle),
            analyzer={p.name: exp.digest(p) for p in modules},
        ),
        analyze_b=_analyze61 if updated else None,
    )


def main(argv=None):
    parser = exp.Parser(description=__doc__, allow_abbrev=False)
    parser.add_argument("root", type=Path)
    parser.add_argument(
        "--version", required=True, action="append", choices=tuple(_ORACLES)
    )
    parser.add_argument("--pins", required=True, action="append", nargs=20)
    parser.add_argument("--verify", action="append")
    args = parser.parse_args(argv)
    try:
        [version], [pins] = args.version, args.pins
        [verify] = args.verify or [None]
        digest = run(args.root, version, pins, verify)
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
        print("VD60/61-U invalid", file=sys.stderr)
        return 2
    print(digest)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
