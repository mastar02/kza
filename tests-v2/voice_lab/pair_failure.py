"""Diagnosticar dos pedidos sintéticos a partir de recibos fijos, sin inferencia."""

import json
import os
import sys
import tempfile
from pathlib import Path

import experiment as exp
import pair_failure_inputs as inputs
import pair_failure_score as score
import paired_brain
import paired_brain_io as proof
import session_tail_score as session
from ablate_transcript import fingerprint, write_rows
from bridge_proof_inputs import METHODS, check_pins
from experiment import require
from paired_brain import PROFILES
from rebind_reads import same
from session_tail_inputs import ARMS

DESIGN = "7b671e4727ccbebe97f2a627e3b39d87f95300c3"


def _project(method, profile, arm, zone, pair, receipts, view=None):
    events, decisions = pair
    key = zone["id"]
    event = events[key]
    slots = [(key, i) for i in range(len(event["clips"]))]
    rows = [receipts[k] for k in slots]
    if view is None:
        view = session.view(zone, event, rows)
    detail = score.diagnose(zone, event, [decisions[k] for k in slots], rows, view)
    return detail | dict(profile=profile, method=method, arm=arm)


def _prior_views(directory, zones):
    """The paced archive predates the post-state check. Bind slots, not old credits."""
    cases = (
        r for r in proof.lines(directory / "cases.jsonl") if r["treatment"] == "single"
    )
    for profile in PROFILES:
        views = {}
        for key, zone in zones.items():
            row = next(cases)
            require(
                row["profile"] == profile
                and row["id"] == key
                and row["sha256"] == zone["sha256"]
                and set(row["methods"]) == set(METHODS),
                "wrong_paced_wave",
            )
            views[key] = row["methods"]
        yield profile, views
    require(not list(cases), "extra_paced_wave")


def _paced(method, profile, root, zones, pair, pins, views):
    receipts = inputs.receipts(root, method, profile, pair, pins)
    rows = []
    for key, zone in zones.items():
        detail = _project(method, profile, "paced", zone, pair, receipts)
        archived = views[key][method]
        for clip, old in zip(detail["clips"], archived["clips"], strict=True):
            require(
                same(clip["ordinal"], old["clip"])
                and clip["receipt_sha256"] == old["receipt_sha256"]
                and clip["geometry"] == old["shape"],
                "changed_paced_receipt",
            )
        rows.append(detail)
    return rows


def _paired(method, profile, root, zones, arms, pins, archive, coverage, report):
    receipts = {
        arm: inputs.receipts(root / arm, method, profile, arms[arm], pins)
        for arm in ARMS
    }
    cases = list(session.cases(method, profile, zones, arms, receipts))
    for case in cases:
        require(same(case, next(archive)), "different_tail_case")
    require(
        same(
            session.by_gap(session.report, cases, coverage),
            report["profiles"][profile][method],
        ),
        "different_tail_aggregate",
    )
    return {
        arm: [
            _project(
                method,
                profile,
                arm,
                zones[c["id"]],
                arms[arm],
                receipts[arm],
                c["arms"][arm],
            )
            for c in cases
        ]
        for arm in ARMS
    }


def _records(args, zones, paced, paired, pins, profiles):
    if paired:
        root, (methods, coverage, report) = paired
        archive = iter(proof.lines(root / "cases.jsonl"))
    for profile, views in _prior_views(args.brain, zones):
        profiles[profile] = {}
        for m in METHODS:
            rows = _paced(m, profile, args.brain, zones, paced[m], pins, views)
            if paired:
                for row, covered in zip(rows, coverage[m], strict=True):
                    row["tail_exclusion"] = covered["exclusion"]
            result = {"paced": session.by_gap(score.summarize, rows)}
            yield from rows
            if paired:
                sides = _paired(
                    m,
                    profile,
                    root,
                    zones,
                    methods[m],
                    pins,
                    archive,
                    coverage[m],
                    report,
                )
                for arm, data in sides.items():
                    result[arm] = session.by_gap(score.summarize, data)
                    yield from data
                result["late_to_250"] = session.by_gap(
                    score.transitions, sides["250"], sides["late"]
                )
            profiles[profile][m] = result
    if paired:
        require(not list(archive), "extra_tail_case")


def _evaluate(args, work):
    src = inputs.source()
    pins, profiles = {}, {}
    zones, paced, archive, origin = inputs.load_paced(args.brain, args.bank, pins)
    paired = None
    protocol = dict(
        design=DESIGN,
        archive=archive,
        bank_sha256=inputs.prior.BANK,
        manifest_sha256=inputs.bank.MANIFEST,
        zones_sha256=inputs.bank.ZONES,
        treatment="single",
        tail=None,
        methods=list(METHODS),
        profiles=list(PROFILES),
    )
    if args.tail:
        directory, pin = args.tail
        root = Path(directory)
        paired = root, inputs.load_tail(root, pin, zones, paced, archive, origin, pins)
        protocol["tail"] = dict(
            git=inputs.TAIL_GIT,
            run_sha256=pin,
            arms=list(ARMS),
            protocol_sha256=paired[1][2]["protocol_sha256"],
        )
    path = work / "cases.jsonl"
    write_rows(path, _records(args, zones, paced, paired, pins, profiles))
    check_pins(pins)
    require(same(src, inputs.source()), "changed_sources")
    return dict(
        schema="nexa-synthetic-pair-failure-v1",
        scope="synthetic_pairs_only",
        state="complete",
        production_authorized_by_report=False,
        physical_actions_measured=False,
        asr_measured=False,
        service_latency_measured=False,
        rollout_eligible=False,
        source=src,
        protocol=protocol,
        protocol_sha256=fingerprint(protocol),
        cases_sha256=exp.digest(path),
        profiles=profiles,
    )


def run(args):
    paths = [args.output, args.brain, args.bank]
    if args.tail:
        paths.append(Path(args.tail[0]))
    return publish(paths, lambda work: _evaluate(args, work))


def publish(paths, evaluate):
    """Reserve the first path and publish only after checking all inputs."""
    roots = [exp.outside(p) for p in paths]
    require(
        not any(p.is_symlink() for p in paths)
        and not any(
            d.is_relative_to(other)
            for i, d in enumerate(roots)
            for j, other in enumerate(roots)
            if i != j
        ),
        "overlapping_paths",
    )
    dest = roots[0]
    dest.mkdir(mode=0o700)
    reservation = dest.lstat()
    try:
        with tempfile.TemporaryDirectory(
            dir=dest.parent, prefix=".pair-audit-"
        ) as scratch:
            work = Path(scratch) / "result"
            work.mkdir(mode=0o700)
            report = evaluate(work)
            paired_brain.publish(work, dest, reservation, report)
    finally:
        if os.path.samestat(reservation, dest.lstat()):
            dest.rmdir()
    return dict(
        state="complete",
        report_sha256=exp.digest(dest / "run.json"),
        cases_sha256=report["cases_sha256"],
    )


def main(argv=None):
    parser = exp.Parser(description=__doc__, allow_abbrev=False)
    for name in ("brain", "bank", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--tail", nargs=2, metavar=("DIRECTORY", "RUN_SHA256"))
    return execute_cli(run, parser.parse_args(argv))


def execute_cli(reader, args):
    mask = os.umask(0o077)
    try:
        message = reader(args)
    except Exception:
        print("No se pudo verificar la evidencia sintética.", file=sys.stderr)
        return 2
    finally:
        os.umask(mask)
    print(json.dumps(message, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
