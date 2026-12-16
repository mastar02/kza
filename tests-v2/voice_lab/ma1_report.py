"""MA1-T. Pair only the registered Brain revisions on one sealed synthetic bank."""

import re
from pathlib import Path

import experiment as exp
import ma1_reserve
import ma1_score
import transition_report as tr
from experiment import require

# None of these identities may be supplied by a report or by a CLI option.
READER = "7a9143f811a0f040c51d2b98a8585d8cb17c7806bf5344b33fac574f0d947aa8"
READ_PLAN = "3d81dc9d23cf0ebe821190e4d6d2d5227e30140bf43a188cc0d458eda301a4c2"
CAPTURE_PIN = "a2f69634330e02345a76625b8befd05326b13db9231bd68c3b0d422fbb30c2c8"
PRODUCER = "cf978ccab90391a565a0cc40e005dbf6cd72cdc0"
SEAL = "2255eb701ac2af6cb9dfc3c653e280316f5cb192c9d9a42a4c0a7623f4805fbd"
BRAINS = {
    "before": "83f0ee2c2a5dfbcfb9681820572c75965d7fc87d",
    "after": "059fb388ae5df662a962dfc0d0dc10d40943809f",
}


def _fixture():
    require(
        all(type(value) is str for value in (CAPTURE_PIN, PRODUCER, SEAL))
        and tr.PIN.fullmatch(CAPTURE_PIN)
        and re.fullmatch("[0-9a-f]{40}", PRODUCER)
        and tr.PIN.fullmatch(SEAL),
        "ma1_unsealed",
    )
    require(
        exp.digest(exp.LAB / "MAC_TRANSFER.md") == ma1_reserve.PROTOCOL
        and exp.digest(exp.LAB / "MA1_READS.md") == READ_PLAN,
        "ma1_protocol",
    )
    expected = exp.LAB / "ma1_reads.py"
    require(
        not expected.is_symlink() and exp.digest(expected) == READER, "ma1_reader_code"
    )
    import ma1_reads as mr

    require(
        type(getattr(mr, "__file__", None)) is str
        and Path(mr.__file__) == expected
        and type(getattr(mr, "MANIFEST", None)) is str
        and tr.PIN.fullmatch(mr.MANIFEST)
        and callable(getattr(mr, "_inputs", None)),
        "ma1_reader",
    )
    return tr.Fixture(
        name="ma1",
        bank="ma1",
        run_prefix="rc47ma1tr",
        reader="ma1-rc47ma1r1",
        producer=PRODUCER,
        capture=("rc47ma1b1", CAPTURE_PIN),
        seal=SEAL,
        manifest=mr.MANIFEST,
        inputs=mr._inputs,
    )


def source():
    base = tr.source()
    local = {
        name: exp.digest(exp.LAB / name)
        for name in (
            "MAC_TRANSFER.md",
            "MA1_READS.md",
            "ma1_report.py",
            "ma1_reads.py",
            "ma1_reserve.py",
            "ma1_score.py",
        )
    }
    require(
        local["MAC_TRANSFER.md"] == ma1_reserve.PROTOCOL
        and local["MA1_READS.md"] == READ_PLAN,
        "ma1_protocol",
    )
    require(local["ma1_reads.py"] == READER, "ma1_reader_code")
    return dict(base, ma1=local)


def run(root, label, homes, verify=None):
    require(
        type(homes) is dict
        and homes.keys() == BRAINS.keys()
        and all(
            type(homes[v]) in (tuple, list)
            and len(homes[v]) == 3
            and homes[v][1] == commit
            for v, commit in BRAINS.items()
        ),
        "ma1_brains",
    )
    return tr._paired(
        root,
        label,
        {v: tuple(homes[v]) for v in BRAINS},
        verify,
        _fixture(),
        source,
        ma1_score.summarize,
        ma1_score.compare,
    )


def main(argv=None):
    return tr._cli(argv, run, "MA1", __doc__)


if __name__ == "__main__":
    raise SystemExit(main())
