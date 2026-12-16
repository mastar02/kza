"""BA11-C. Apply frozen BA7/BA9 screening to the two sealed MA1 simulations."""

import re
import stat
from pathlib import Path

import bridge_reserves as ba9
import bridge_reserves_score as score
import experiment as exp
import ma1_report as ma1
import transition_report as tr
from boundary_audit import read
from experiment import require
from fresh_bank import publish
from hybrid_run import encode, sha
from transition_score import INITIALS

RUNS = {"before": "rc47ma1tr1", "after": "rc47ma1tr2"}
PINS = {
    "before": "9c94785324e8ba9da0b954abb6d466f28188c45bf1a1eb79c7874dd29e940556",
    "after": "abde48490e8118079fbe98219101942932c84bd69cd1497e5f9eb34598b62e2d",
}
PROTOCOL = "f4764e3a69e0d6ef087d648554f9c8d698b15ce82fa700a456a04f59b0d849b7"
FROZEN = {
    **ba9.FROZEN,
    "MA1_BRIDGE.md": PROTOCOL,
    "ma1_report.py": "ab68dfe53d5215c5f14f299827dc18a8a5f5418ddec786ec28c55fb7155f16d0",
    "bridge_reserves.py": "7919a0f2764228783bc17a11b22b4479cdb09073645c5a018f4df4d7a78e320d",
    "bridge_reserves_score.py": "91a18b6de2138f4bc22b39354d4541b1572bc09891c624a31cf8bd7797676c2f",
    "BRIDGE_RESERVES.md": "5dc5f8865cfb18c70d3244f9355dc876b9d03406cfb0e4b90479029bac895c1a",
}
ERRORS = frozenset(
    f"ba11_{name}"
    for name in "drift exists frozen output pin private result scorer target unsealed".split()
)


def source():
    require(
        all(exp.digest(exp.LAB / name) == pin for name, pin in FROZEN.items()),
        "ba11_frozen",
    )
    return dict(
        ma1.source(),
        frozen=FROZEN,
        ba11={
            name: exp.digest(exp.LAB / name)
            for name in (
                "ma1_bridge.py",
                "ma1_bridge_score.py",
                "ablate_transcript.py",
                "aux_states_pairs.py",
                "rebind_reads.py",
                "rearm_proof_inputs.py",
                "phase_repeat_inputs.py",
                "fresh_bank.py",
                "hybrid_run.py",
            )
        },
    )


def payload(root, origin):
    import ma1_bridge_score

    require(
        Path(ma1_bridge_score.__file__).resolve() == exp.LAB / "ma1_bridge_score.py",
        "ba11_scorer",
    )
    fixture = ma1._fixture()
    cases, streams, columns = tr._frozen(root, fixture)
    events, reads = ba9.bind(cases, streams, columns)
    # Complete screening, including waves with no publications, before either
    # simulated house is opened. Neither version gets to select its own waves.
    plans = {k: score.screen(events["cur"][k], events["h90"][k]) for k in cases}
    homes = {v: (RUNS[v], ma1.BRAINS[v], PINS[v]) for v in tr.VERSIONS}
    bodies = tr._receipts(root, homes, INITIALS, fixture)
    result = ma1_bridge_score.aggregate(cases, events, columns, reads, bodies, plans)
    require(type(result) is dict and result, "ba11_result")
    return encode(
        dict(
            schema="nexa-ma1-bridge-v1",
            synthetic_only=True,
            independent_validation=False,
            production_authorized_by_report=False,
            inference_executed=False,
            protocol=PROTOCOL,
            source=origin,
            evidence=dict(
                manifest=fixture.manifest,
                capture=fixture.capture,
                reader=fixture.reader,
                reader_git=fixture.producer,
                reader_sha256=fixture.seal,
                columns={arm: sha(data) for arm, data in columns.items()},
                houses=RUNS,
                brain=ma1.BRAINS,
                receipts_sha256=PINS,
            ),
            result=result,
        )
    )


def _private(out):
    require(stat.S_IMODE(out.lstat().st_mode) == 0o600, "ba11_private")
    return read(out, tr.MAX)


def run(root, label, verify=None):
    require(
        PINS.keys() == RUNS.keys() == ma1.BRAINS.keys() == set(tr.VERSIONS)
        and all(type(p) is str and tr.PIN.fullmatch(p) for p in PINS.values())
        and len(set(PINS.values())) == 2,
        "ba11_unsealed",
    )
    require(
        root.is_dir()
        and root == exp.outside(root)
        and re.fullmatch(r"ba11c-[a-z0-9]{1,24}", label),
        "ba11_target",
    )
    out = root / (label + ".json")
    require(not out.is_symlink() and out == exp.outside(out), "ba11_target")
    if verify is None:
        require(not out.exists(), "ba11_exists")
    else:
        require(
            type(verify) is str
            and tr.PIN.fullmatch(verify)
            and sha(_private(out)) == verify,
            "ba11_pin",
        )
    origin = source()
    raw = payload(root, origin)
    require(
        0 < len(raw) <= tr.MAX and payload(root, origin) == raw and source() == origin,
        "ba11_drift",
    )
    if verify is None:
        publish(out, raw)
    require(
        _private(out) == raw and (verify is None or sha(raw) == verify), "ba11_output"
    )
    return sha(raw)


def main(argv=None):
    p = exp.Parser(description=__doc__, allow_abbrev=False)
    p.add_argument("root", type=Path)
    p.add_argument("label")
    p.add_argument("--verify", action="append")
    args = p.parse_args(argv)
    try:
        require(not args.verify or len(args.verify) == 1, "ba11_pin")
        print(run(args.root, args.label, args.verify[0] if args.verify else None))
        return 0
    except exp.Invalid as error:
        code = error.args[0] if len(error.args) == 1 else None
        if type(code) is str and code in ERRORS:
            print(code)
            return 2
    except Exception:
        pass
    print("ba11_failed")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
