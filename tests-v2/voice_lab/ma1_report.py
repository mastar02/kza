"""MA1-T. Pair only the registered Brain revisions on one sealed synthetic bank."""

import re

import experiment as exp
import ma1_reserve
import ma1_score
import transition_report as tr
from experiment import require

# Leave disabled until the supervised capture and neutral reads are sealed.
# None of these identities may be supplied by a report or by a CLI option.
CAPTURE_PIN = ""
PRODUCER = ""
SEAL = ""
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
    import ma1_reads as mr

    require(
        type(getattr(mr, "MANIFEST", None)) is str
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
            "ma1_report.py",
            "ma1_reads.py",
            "ma1_reserve.py",
            "ma1_score.py",
        )
    }
    require(local["MAC_TRANSFER.md"] == ma1_reserve.PROTOCOL, "ma1_protocol")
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
