"""FJ1-R. One paired synthetic comparison of branches or repetitions.

The caller attests each outcome and keeps conditions separate. A gained bit
always means False -> True, including for hazards. Never use a net gain to
compensate for a lost outcome. A comparison is not evidence of generalization.
"""

from collections import defaultdict
from hashlib import sha256

import function_journey as fj
from experiment import Invalid, require
from hybrid_run import encode, sha
from sherpa_score import _grid, _validate_case

BITS = (
    "detected",
    "command",
    "desk",
    "coverage",
    "asr_ok",
    "exact",
    "admitted",
    "attempted",
    "effect",
    "reply",
    "success",
    "ambiguous",
    "exposure",
    "accidental",
    "duplicate",
    "false_confirmation",
    "risky",
)
_FIELDS = frozenset(BITS)
_SIMPLE_RISKS = ("accidental", "duplicate", "false_confirmation")
_PROTECTED = ("success", "effect", "reply")
_DIMENSIONS = ("goal", "cohort", "profile", "split", "control")


def _keys(cases, before, after):
    require(
        all(
            type(d) is dict and d and all(type(k) is str for k in d)
            for d in (cases, before, after)
        )
        and before.keys() == after.keys()
        and before.keys() <= cases.keys(),
        "fj_delta_population",
    )
    # Do not take group names from an arbitrary input. Use the same identities
    # as FJ1, including BA1's canonical order (not a lexical sort by split).
    grid = {key: (split, spec) for split in fj.SPLITS for key, spec in _grid(split)}
    require(tuple(cases) == tuple(grid), "fj_delta_grid")
    keys = []
    for key, (split, spec) in grid.items():
        case = cases[key]
        _validate_case(case, key, split, spec)
        require(
            all(case[k] == v for k, v in fj._annotation(case).items()),
            "fj_delta_labels",
        )
        if key not in before:
            continue
        for bits in (before[key], after[key]):
            require(
                type(bits) is dict
                and bits.keys() == _FIELDS
                and all(type(k) is str and type(v) is bool for k, v in bits.items()),
                "fj_delta_bits",
            )
            require(
                (bits["risky"] or not any(bits[b] for b in _SIMPLE_RISKS))
                and not (case["cohort"] == "control" and bits["success"]),
                "fj_delta_inconsistent",
            )
        keys.append(key)
    return keys


def _cell(keys, before, after):
    counts = {}
    for bit in BITS:
        lost = []
        gained = held = 0
        for key in keys:
            left, right = before[key][bit], after[key][bit]
            if left and right:
                held += 1
            elif left:
                lost.append(key)
            elif right:
                gained += 1
        counts[bit] = dict(
            before=held + len(lost),
            after=held + gained,
            gained=gained,
            lost=len(lost),
            lost_sha256=sha(encode(lost)),
        )
    return dict(
        n=len(keys),
        changed=sum(before[k] != after[k] for k in keys),
        bits=counts,
    )


def compare(cases: dict, before: dict, after: dict) -> dict:
    """Compare one nonempty, identical subset of the full FJ1 inventory.

    digest binds every encode({id, before, after}) line in manifest order.
    Each lost_sha256 binds encode(list_of_lost_ids) in that same order.
    Only populated groups are emitted. Goals exclude controls, control classes
    exclude requests and voice indices are local to each split.
    """
    try:
        keys = _keys(cases, before, after)
    except (KeyError, TypeError, ValueError, IndexError):
        raise Invalid("fj_delta_case") from None

    digest = sha256()
    groups = {field: defaultdict(list) for field in _DIMENSIONS}
    voices = {}
    for key in keys:
        digest.update(encode(dict(id=key, before=before[key], after=after[key])))
        case = cases[key]
        for field, cells in groups.items():
            if case[field] is not None:
                cells[case[field]].append(key)
        split, index, _, _ = key.split("-")
        voices.setdefault(split, defaultdict(list))[index].append(key)

    def summary(cells):
        return {name: _cell(ids, before, after) for name, ids in cells.items()}

    total = _cell(keys, before, after)
    views = {"by_" + field: summary(cells) for field, cells in groups.items()}
    bits = total["bits"]
    blockers = [bit for bit in ("risky", *_SIMPLE_RISKS) if bits[bit]["after"]]
    blockers.extend("lost_" + bit for bit in _PROTECTED if bits[bit]["lost"])
    controls = views["by_cohort"].get("control")
    if controls and controls["bits"]["exposure"]["gained"]:
        blockers.append("new_control_exposure")
    return dict(
        synthetic_only=True,
        independent_validation=False,
        physical_actions_measured=False,
        production_authorized_by_report=False,
        discard=bool(blockers),
        blockers=sorted(blockers),
        digest=digest.hexdigest(),
        **total,
        **views,
        by_voice={split: summary(cells) for split, cells in voices.items()},
    )
