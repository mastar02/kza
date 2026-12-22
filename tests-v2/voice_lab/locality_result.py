"""RV461. Reconstruct the two CPU affinity arms of the synthetic RT55 replay."""

from pathlib import Path

import experiment as exp
from experiment import require
from hybrid_run import encode, sha
import locality_probe
import parallel_run
import priority_result as prior

PLAN = "734ca71944dc820b5facaa811e6c50c04d7e12236d6f3f0b254c7584ad0d9467"


def bind(bound, limited):
    samples, expected, identity, stamps = prior.bind(bound, 13)
    drivers = [
        Path(locality_probe.__file__),
        Path(prior.__file__),
        Path(__file__),
    ]
    require(
        type(limited) is bool
        and all(not p.is_symlink() and p.resolve().parent == exp.LAB for p in drivers)
        and exp.digest(exp.LAB / "LOCALITY_REVIEW.md") == PLAN,
        "rv461_source",
    )
    files = {p.name: exp.digest(p) for p in drivers}
    return (
        samples,
        expected,
        dict(identity, limited=limited, affinity_plan=PLAN, affinity_files=files),
        stamps,
    )


def augment(saved, audit):
    """Bind the census to the chosen arm, then apply RV416's deadline and vetoes."""
    limited = saved["identity"]["limited"]
    mask = [18, 19, 20, 21] if limited else list(range(48))
    require(
        type(audit) is dict
        and type(limited) is bool
        and audit.get("limited") is limited
        and type(audit.get("mask")) is list
        and all(type(cpu) is int for cpu in audit["mask"])
        and audit["mask"] == mask,
        "rv461_audit",
    )
    census = {k: v for k, v in audit.items() if k not in ("limited", "mask")}
    checked = prior.augment(saved, census)
    return dict(checked, schema="rv461-synthetic-v1", audit=audit)


def pair(contrast, first, second):
    """The caller verified both receipts and their identical identities."""
    result = prior.pair(contrast, first, second)
    common = first["identity"].copy()
    limited = common.pop("limited")
    return dict(result, limited=limited, common=sha(encode(common)))


def compare(root, paths, series, pins):
    """Consume authenticated control 1/2 then local 1/2 in replica order."""
    require(type(pins) is list and len(pins) == 4, "rv461_count")
    arms = []
    for i, limited in enumerate((False, True)):
        raw = parallel_run.run(
            root, paths, series, None, pins[i * 2 : i * 2 + 2], locality=limited
        )
        arms.append(parallel_run.store.record(raw.encode(), "rv461_pair"))
    control, local = arms
    require(
        control["limited"] is False
        and local["limited"] is True
        and control["target"] == local["target"] == 13
        and control["common"] == local["common"],
        "rv461_contrast",
    )
    return prior.effect(control, local, pins)
