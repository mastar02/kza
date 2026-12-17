"""SF-W2-H. From two sealed orders of synthetic inferences to isolated TR1 decisions."""

from __future__ import annotations

import argparse
from itertools import product
from pathlib import Path
import sys

import dual_phase_bind as bind
import dual_phase_reads as reads
import paired_house as house
from experiment import Invalid, require
from hybrid_run import encode, sha

CAPTURE = "c948beeb402ac8c5ebd0876661d22ac58e719a5ad192d556ac6619ca93f8f7d8"
READER = "dd7dc0fd5568a06d73861efaada3697232b61a45"
READS = {
    "forward": "dec30dfa4e44912c6b6d7e42242a1e6bddc59d6fd4acbca1e1d9fbaf50facd0b",
    "reverse": "6fa79f0d3e4e34304a24b33bb80f7bf45ced850e2edfc1013cf1211bad8daf7b",
}
COUNTS = {
    "forward": {"single": 337, "dual": 358},
    "reverse": {"single": 333, "dual": 358},
}
DEPS = (
    "dual_phase_house.py",
    "dual_phase_reads.py",
    "dual_phase_events.py",
    "dual_phase_bind.py",
    "dual_phase_score.py",
    "ma1_reads.py",
    "ma1_reserve.py",
    "endpoint_reads.py",
    "transition_diff.py",
    "measure.py",
    "pair_safety_inputs.py",
    "rebind_reads.py",
)


def schedule():
    """First paired condition on/off with no suggestion, then mirror all 24."""
    cells = list(product(bind.tr.INITIALS, bind.proof.MODES, bind.phase.ARMS))
    cells.sort(key=lambda c: c[:2] != ("on_off", "silent"))
    require(len(cells) == len(bind.FILES) == 24 and len(set(cells)) == 24, "sfw2_cells")
    return tuple(
        (f"{order}-{i}-{arm}-{m}.jsonl", f"input-{order}-{arm}.jsonl", i, m)
        for order in bind.phase.ORDERS
        for i, m, arm in (cells if order == "forward" else reversed(cells))
    )


def _safe(report, kind):
    blockers = report["blockers"]
    require(
        report["schema"] == f"nexa-synthetic-dual-phase-{kind}-v1"
        and report["synthetic_only"] is True
        and report["primary_pass"] == "forward"
        and all(
            report[k] is False
            for k in (
                "production_authorized_by_report",
                "independent_validation",
                "physical_actions_measured",
            )
        )
        and type(blockers) is list
        and len(blockers) <= 64
        and all(
            type(k) is str
            and 0 < len(k) <= 64
            and k.isascii()
            and k[0].isalpha()
            and k.islower()
            and all(part.isalnum() for part in k.split("_"))
            for k in blockers
        )
        and blockers == sorted(set(blockers)),
        "sfw2_scope",
    )


def load(root):
    inputs, columns = {}, {}
    capture = None
    for order in bind.phase.ORDERS:
        folder = root / f"sfw2-r1-{order}"
        cases, events, body, record = reads.run(
            root, "rc52sf2n1a", CAPTURE, order, folder, seal=READS[order], reader=READER
        )
        meta = record["capture"]
        require(
            sha(encode(record)) == READS[order]
            and record["order"] == order
            and record["source"]["git"] == READER
            and record["synthetic_only"] is True
            and record["production_authorized_by_report"] is False
            and meta["seal"] == CAPTURE
            and len(cases) == record["signals"] == 640
            and record["unique_pairs"] == 362
            and (capture is None or encode(capture) == encode(meta)),
            "sfw2_acquisition",
        )
        capture = meta
        normalized = inputs[order] = bind.canonical(order, cases, events, body)
        for arm, raw in normalized[2].items():
            require(raw.count(b"\n") == COUNTS[order][arm], "sfw2_count")
            columns[f"input-{order}-{arm}.jsonl"] = raw
    measured = capture["events"]
    _safe(measured, "events")

    def score(after):
        reports = bind.summarize(
            inputs,
            {
                order: {name: after[order + "-" + name] for name in bind.FILES}
                for order in bind.phase.ORDERS
            },
        )
        _safe(reports, "house")
        scope = reports["per_condition"]
        expected = dict(requests=320, actions=288, queries=32, controls=320)
        require(
            type(scope) is dict
            and all(
                type(scope.get(k)) is int and scope[k] == n for k, n in expected.items()
            ),
            "sfw2_population",
        )
        return dict(
            comparison=reports,
            blockers=sorted(set(measured["blockers"]) | set(reports["blockers"])),
        )

    return house.Batch(
        columns,
        schedule(),
        dict(
            capture=CAPTURE,
            reads=READS,
            reader=READER,
            publications=COUNTS,
            events=measured,
            prior_blockers=measured["blockers"],
        ),
        score,
    )


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    modes = p.add_mutually_exclusive_group(required=True)
    modes.add_argument("--brain", type=Path)
    modes.add_argument("--verify")
    p.add_argument("--producer")
    a = p.parse_args(argv)
    try:
        print(
            house.run(
                a.root,
                a.out,
                "sfw2",
                "50",
                lambda: load(a.root),
                DEPS,
                brain=a.brain,
                verify=a.verify,
                producer=a.producer,
            )
        )
    except Invalid:
        print("sfw2_house_failed", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
