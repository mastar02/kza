"""HF32-T. Account for a late final ambient drain; never relax wake evidence.

This is an opt-in diagnostic, not a successful full replication. Both
compared observation hashes remain in the report. A divergent wave may
contribute no wake to either trial, even in the opposite arm.
"""

from pathlib import Path
import after_cut_bind as prior
import after_cut_receipts as receipts
import experiment as exp
from experiment import require
from hybrid_run import encode, sha


def _original(row):
    return {k: v for k, v in row["observation"].items() if k != "elapsed_ms"}


def _collapse(obs):
    def clip(c):
        return {k: v for k, v in c.items() if k not in receipts.EXTRA}

    return dict(obs, first=clip(obs["first"]), clips=[clip(c) for c in obs["clips"]])


def _difference(i, a, b):
    """Only the observation point of the last non-command drain may move."""
    changes = []
    for arm, left, right in zip("ab", a, b, strict=True):
        if encode(left) == encode(right):
            continue
        all_obs = (*a, *b)
        require(
            all(
                c["kind"] in ("Ambient", "FollowUp")
                for o in all_obs
                for c in o["clips"]
            ),
            "hf32t_wake",
        )
        x, y = left["clips"], right["clips"]
        require(
            len(x) == len(y) > 0 and x[-1]["kind"] == y[-1]["kind"] == "Ambient",
            "hf32t_tail",
        )
        before, after = x[-1]["after_snapshot"], y[-1]["after_snapshot"]
        require(
            type(before) is type(after) is bool
            and before != after
            and encode(dict(left, clips=[*x[:-1], dict(x[-1], after_snapshot=after)]))
            == encode(right),
            "hf32t_changed",
        )
        changes.append(
            dict(index=i, arm=arm, ordinal=len(x), previous=before, observed=after)
        )
    return changes


def reconcile(legacy, old_pin, folders, arms, report):
    doc, rows = prior._receipt(legacy, old_pin, folders)
    original, projected, changes = [], [], []
    for i, group in enumerate(zip(*rows, *arms, strict=True)):
        require(
            len({r["id"] for r in group}) == 1 and all(r["index"] == i for r in group),
            "hf32t_identity",
        )
        a, b = (
            [_original(r) for r in group[:2]],
            [_collapse(_original(r)) for r in group[2:]],
        )
        changes.extend(_difference(i, a, b))
        original.append((i, *a))
        projected.append((i, *b))
    h = receipts.hf31
    meta = receipts._identity("cut", h.A, h.B)
    previous = sha(encode([meta, original]))
    actual = sha(encode([meta, projected]))
    require(
        len(original) == h.ba.CASES == doc["waves"] == report["waves"]
        and doc["mode"] == "cut"
        and previous == doc["observation_sha256"]
        and actual == report["legacy_observation_sha256"]
        and (previous != actual) == bool(changes),
        "hf32t_checksum",
    )
    return dict(
        legacy_identical=not changes,
        legacy=previous,
        observed=actual,
        quarantined_waves=sorted({d["index"] for d in changes}),
        ambient_drain_changes=changes,
        script=exp.digest(Path(__file__)),
    )
