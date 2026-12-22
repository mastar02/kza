"""RV416. Combine authenticated synthetic REVIEW observations only."""

from pathlib import Path

import experiment as exp
from experiment import require
from hybrid_run import encode, sha
import native_deadline
import parallel_run
import priority_probe

PLAN = "6ff1c2aecce6b0b2d01b9bbce7e811ea7653f9510b06d6bb4e4da0f4635b0321"
_AUDIT = {"caller_nice", "target_nice", "before", "after", "new"}


def bind(bound, target):
    samples, expected, identity, stamps = bound
    drivers = [Path(m.__file__) for m in (native_deadline, priority_probe)] + [
        Path(__file__)
    ]
    require(
        type(target) is int
        and target in (13, 19)
        and all(not p.is_symlink() and p.resolve().parent == exp.LAB for p in drivers)
        and exp.digest(exp.LAB / "PRIORITY_REVIEW.md") == PLAN,
        "rv416_source",
    )
    extra = {p.name: exp.digest(p) for p in drivers}
    return (
        samples,
        expected,
        dict(identity, nice=target, priority_plan=PLAN, priority_files=extra),
        stamps,
    )


def augment(saved, audit):
    """Only on a newly rebuilt RV394 receipt, never directly on disk data."""
    require(
        type(audit) is dict
        and audit.keys() == _AUDIT
        and all(type(v) is int and v > 0 for v in audit.values())
        and audit["caller_nice"] == 13
        and audit["target_nice"] == saved["identity"]["nice"]
        and audit["before"] + audit["new"] == audit["after"],
        "rv416_audit",
    )
    deadline = native_deadline.report(saved["rows"], saved["native"])
    require(deadline["entered"] > 0, "rv416_empty")
    reasons = saved["report"]["veto"] + deadline["veto"]
    if saved["report"]["overall"]["rv377"]["same"] != 24:
        reasons.append("reference")
    return dict(
        saved,
        schema="rv416-synthetic-v1",
        audit=audit,
        deadline=deadline,
        veto=reasons,
    )


def pair(contrast, first, second):
    """After RV394 verified pins, reference, agenda and common identity."""
    left = first["identity"].copy()
    nice = left.pop("nice")
    reps = first, second
    reasons = sorted({k for r in reps for k in r["veto"]})
    if contrast["counts"]["same"] != 24:
        reasons.append("replicas")
    return dict(
        synthetic_only=True,
        production_authorized_by_report=False,
        common=sha(encode(left)),
        target=nice,
        counts=contrast["counts"],
        veto=reasons,
        replicas=[
            dict(
                audit=r["audit"],
                cost=r["cost"],
                cold=r["report"]["cold"]["delta_ns"],
                warm=r["report"]["warm"]["delta_ns"],
                deadline=r["deadline"],
                veto=r["veto"],
            )
            for r in reps
        ],
    )


def compare(root, paths, series, pins):
    """Pins are control 1, control 2, candidate 1, candidate 2, not run order."""
    require(type(pins) is list and len(pins) == 4, "rv416_count")
    results = []
    for i, target in enumerate((13, 19)):
        raw = parallel_run.run(
            root, paths, series, None, pins[i * 2 : i * 2 + 2], target=target
        )
        results.append(parallel_run.store.record(raw.encode(), "rv416_pair"))
    base, other = results
    require(
        base["target"] == 13
        and other["target"] == 19
        and base["common"] == other["common"],
        "rv416_contrast",
    )
    return effect(base, other, pins)


def effect(base, other, pins):
    """Compare two authenticated pairs in the same forward/reverse order."""
    deltas = []
    for a, b in zip(base["replicas"], other["replicas"], strict=True):
        old, new = a["warm"]["p50"], b["warm"]["p50"]
        deltas.append(None if old is None or new is None else new - old)
    # A warm_delta veto is the phenomenon under study. Any other fault
    # in the reference precludes a clean comparison.
    veto = sorted(set(base["veto"]) - {"warm_delta"})
    veto += ["candidate_" + k for k in other["veto"]]
    if any(change is None or change >= 0 for change in deltas):
        veto.append("no_reduction")
    return dict(
        synthetic_only=True,
        production_authorized_by_report=False,
        control=base,
        candidate=other,
        pins=pins,
        change_ns=deltas,
        veto=veto,
    )
