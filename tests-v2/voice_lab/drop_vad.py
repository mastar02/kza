"""FT117-D. Supplement FT97-V with one sealed, repeatable FT104-D BA1 run.

The 24 pins alternate JSONL and receipt log within tune, holdout and guard
for af, bf, br and ar, regardless of submission order. Each native process
restarts receipt numbering. No historical FT97-X stream is read or amended.

'result' retains FT97-X's original counters. Its 'recovered' is a first
secondary publication at an opportunity, including on controls. Control
exposures are recorded separately from requests and confer no credit.
"""

from collections import defaultdict
import os
from pathlib import Path
import sys

import drop_ba1 as audit
import experiment as exp
from experiment import Invalid, require
from hybrid_run import encode, sha
import secondary_contrast as contrast

bank, store, onset = audit.bank, audit.store, audit.onset
# SHA256(encode(source)) over FT104-X's 28 modules at 7bf23391. The new
# driver is sealed separately and cannot change the old receipt's identity.
ANCHOR_SOURCE = "663dcb2a3725346677dcc287d11f6d7603ba88bbffd88180bf856a58314c1e25"


def _snapshot(root, parent, name, baseline, anchor):
    streams, source = audit._snapshot(root / ("ft104d-" + name))
    require(sha(encode(source)) == ANCHOR_SOURCE, "ft117_source")
    witness = onset._sealed(root / ("ft104x-" + name), anchor)
    prior, data = onset._sealed(root / "ft97-ba1", baseline)
    seal = store.record(data, "ft117_reference")["seal"]
    _, frozen, _, pins = onset._input(root, "ba1", bank._pin(seal))
    inputs = onset._snapshot(root, "ba1", parent, pins)
    return (
        witness,
        source | {"drop_vad": exp.digest(exp.LAB / "drop_vad.py")},
        streams,
        prior,
        frozen,
        inputs,
    )


def _compare(slots, native, reference, paired, expected):
    # Recheck the exact streams that will be scored, including receipt-only
    # differences, even though the externally pinned FT104-X also verified.
    proof = audit._report(slots, native, paired)
    require(encode(proof) == encode(expected), "ft117_receipts")
    require(not any(proof["disagreements"].values()), "ft117_repeat")
    runs = {arm: [event for event, _ in records] for arm, records in paired.items()}
    blocks = defaultdict(list)
    result = contrast._report("ba1", slots, native, runs, reference, blocks)
    require(not blocks and result is not None, "ft117_contrast")

    # The two witnesses within each arm now agree. Retain all failures,
    # even equal ones or a change of reason with no change in drop count.
    drops = []
    for i, (case, _, _) in enumerate(slots):
        a, b = paired["af"][i][1], paired["bf"][i][1]
        if a or b:
            drops.append(dict(position=i, request=case["request"], a=a, b=b))
    return dict(
        result=result,
        drops=drops,
        per_arm=proof["per_arm"],
        disagreements=proof["disagreements"],
        request_first_secondary_at_opportunity=result["groups"]["request"]["changes"][
            "recovered"
        ],
        control_exposures_at_opportunity=result["groups"]["control"]["changes"][
            "recovered"
        ],
    )


def run(root: Path, baseline, attempt, anchor, seals, verify=None):
    """Reconstruct both sealed reports. Publish only after all checks pass."""
    name, pins = audit._parts(attempt, seals)
    bank._pin(baseline)
    bank._pin(anchor)
    parent = store.private(root, folder=True)
    out = root / f"ft117-ba1-{attempt}"
    if verify is None:
        require(not os.path.lexists(out), "ft117_exists")
    else:
        prior = onset._sealed(out, bank._pin(verify))
    before = _snapshot(root, parent, name, baseline, anchor)
    require(
        audit.run(root, baseline, attempt, seals, verify=anchor) == anchor,
        "ft117_anchor",
    )
    witness, source = before[:2]
    index = store.record(witness[1], "ft117_index")
    slots, native, reference, _ = contrast._reference(root, "ba1", baseline)
    parts = audit._partitions(slots)
    folder = root / ("ft104d-" + name)
    paired = {arm: audit._stream(folder, pins, arm, slots, parts) for arm in audit.RUNS}
    raw = encode(
        dict(
            schema="nexa-synthetic-ft117d-v1",
            suite="ba1",
            attempt=attempt,
            synthetic_only=True,
            diagnostic_only=True,
            independent_validation=False,
            production_authorized_by_report=False,
            physical_actions_measured=False,
            functional_success_measured=False,
            historical_causes_attributed=False,
            native_receipts_available=False,
            baseline=baseline,
            anchor=anchor,
            streams=pins,
            source=source,
            executable_declared_by_launcher=index["executable_declared_by_launcher"],
            ignored_for_content=list(contrast.capture.TIMER_FIELDS),
            slots=len(slots),
            **_compare(slots, native, reference, paired, index["result"]),
        )
    )
    require(
        len(raw) < store.LIMIT
        and before == _snapshot(root, parent, name, baseline, anchor),
        "ft117_binding",
    )
    seal = sha(raw)
    if verify is None:
        store.store_new(root, out, {onset.SUMMARY: raw})
    else:
        require(
            verify == seal and prior == onset._sealed(out, verify),
            "ft117_verify",
        )
    require(onset._sealed(out, seal)[1] == raw, "ft117_output")
    return seal


class _Parser(exp.Parser):
    def error(self, message):
        raise Invalid("ft117_args")


def main(argv=None):
    try:
        parser = _Parser(description=__doc__, allow_abbrev=False)
        parser.add_argument("root", type=Path)
        parser.add_argument("baseline")
        parser.add_argument("attempt", type=int, choices=(1, 2, 3, 4))
        parser.add_argument("anchor")
        parser.add_argument("seals", nargs=len(audit.NAMES))
        parser.add_argument("--verify", action="append")
        args = parser.parse_args(argv)
        [args.verify] = args.verify or [None]
        print(run(**vars(args)))
        return 0
    except (Invalid, OSError, *contrast.capture.BAD):
        print("ft117_invalid", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
