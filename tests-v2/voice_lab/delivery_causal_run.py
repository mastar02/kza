"""FT75. Recompute the first-pause table, rechecking the FT73 comparison.

Only synthetic, authenticated, offline traces. The only binary reached
is the typed routing fixture. A second pass never repairs the first.
"""

import os
from pathlib import Path
import sys

import delivery_causal_inputs as inputs
import delivery_causal_table as table
import delivery_causal_votes as votes
import delivery_reach_run as previous
import experiment as exp
from experiment import require
from hybrid_run import encode, sha
import journey_identity as identity
import journey_run as journey
import profile_stage as stage
import transfer_reads as readers
import transfer_router as router

FOLDER = "ft75-causal1"
INDEX, TOTALS = previous.INDEX, previous.TOTALS


def _prior(root, receipt, base):
    folder = root / previous.FOLDER
    stage.private(folder, folder=True)
    raw = stage.locked(folder / INDEX, receipt)
    item = stage.record(raw, "ft75_prior_index")
    require(
        type(item) is dict
        and item.keys() == {"plan", "outputs", "route_count", "routes"}
        and type(item["plan"]) is dict
        and type(item["plan"].get("source")) is dict
        and identity.revision(item["plan"]["source"].get("git"))
        and type(item["outputs"]) is dict
        and item["outputs"].keys() == {TOTALS}
        and identity.digest(item["outputs"][TOTALS])
        and identity.digest(item["routes"])
        and type(item["route_count"]) is int
        and item["route_count"] > 0,
        "ft75_prior_schema",
    )
    # The FT73 worktree is different. All producer paths, inputs, the
    # binary and its code stamps must still agree with that run.
    old_git = item["plan"]["source"]["git"]
    expected = dict(base, source=dict(base["source"], git=old_git))
    require(encode(expected) == encode(item["plan"]), "ft75_prior_plan")
    contents = stage.locked(folder / TOTALS, item["outputs"][TOTALS])
    previous._check(folder, receipt, {INDEX: encode(item), TOTALS: contents})
    return dict(
        receipt=receipt,
        git=old_git,
        totals=item["outputs"][TOTALS],
        routes=item["routes"],
        route_count=item["route_count"],
    )


def _plan(root, receipt, binary, pin, ipa, seals):
    base, stamp = previous._plan(binary, pin, ipa, seals)
    prior = _prior(root, receipt, base)
    modules = (inputs, table, votes, sys.modules[__name__])
    paths = [Path(m.__file__).resolve(strict=True) for m in modules]
    require(
        len(set(paths)) == len(paths)
        and all(p.parent == exp.LAB and p.is_file() for p in paths),
        "ft75_source",
    )
    return dict(
        base,
        schema="nexa-synthetic-ft75-plan-v1",
        prior=prior,
        causal_code={p.name: exp.digest(p) for p in paths},
    ), stamp


def _files(plan, outcomes, totals):
    prior = plan["prior"]
    require(
        len(outcomes) == prior["route_count"]
        and sha(encode(outcomes)) == prior["routes"]
        and totals.get("prior_totals_sha256") == prior["totals"],
        "ft75_reproduction",
    )
    body = encode(totals)
    require(
        totals["schema"] == "nexa-synthetic-ft75-v1"
        and totals["unit"] == "one_wave"
        and totals["profile"] == "pause"
        and totals["synthetic_only"] is True
        and totals["production_authorized_by_report"] is False
        and totals["independent_validation"] is False
        and totals["physical_actions_measured"] is False
        and totals["repeats_are_independent"] is False
        and len(body) < 6 << 20,
        "ft75_claim",
    )
    index = dict(
        plan=plan,
        routes=prior["routes"],
        route_count=prior["route_count"],
        outputs={TOTALS: sha(body)},
    )
    return {INDEX: encode(index), TOTALS: body}


def run(
    root,
    binary,
    pin,
    receipt,
    ipa,
    readers_by_name,
    *,
    preflight=False,
    plan_pin=None,
    verify=None,
):
    require(
        type(preflight) is bool
        and sum((preflight, plan_pin is not None, verify is not None)) == 1
        and identity.digest(pin)
        and identity.digest(receipt)
        and identity.digest(ipa)
        and (plan_pin is None or identity.digest(plan_pin))
        and (verify is None or identity.digest(verify))
        and type(readers_by_name) is dict
        and readers_by_name.keys() == set(readers.NAMES)
        and all(map(identity.digest, readers_by_name.values()))
        and len(set(readers_by_name.values()) | {ipa, receipt, pin})
        == len(readers.NAMES) + 3,
        "ft75_mode",
    )
    seals = {k: readers_by_name[k] for k in readers.NAMES}
    node = stage.private(root, folder=True)
    folder = root / FOLDER
    if verify is not None:
        stage.private(folder, folder=True)
        stage.locked(folder / INDEX, verify)
    elif not preflight:
        require(not os.path.lexists(folder), "ft75_new")
    args = (root, receipt, binary, pin, ipa, seals)
    plan, stamp = _plan(*args)
    digest = sha(encode(plan))
    if plan_pin is not None:
        require(plan_pin == digest, "ft75_preflight")
    data = inputs.load(root, ipa, seals)
    if not preflight:
        outcomes = router.inspect(root, binary, pin, data[-1])
        files = _files(plan, outcomes, table.report(*data, outcomes))
    require(
        _plan(*args) == (plan, stamp)
        and sha(encode(plan)) == digest
        and os.path.samestat(node, stage.private(root, folder=True)),
        "ft75_drift",
    )
    if preflight:
        return digest
    result = sha(files[INDEX])
    if verify is None:
        stage.store_new(root, folder, files)
    else:
        require(result == verify, "ft75_verify")
    previous._check(folder, result, files)
    return result


def main(argv=None):
    parser = exp.Parser(description=__doc__, allow_abbrev=False)
    parser.add_argument("root", type=Path)
    parser.add_argument("binary", type=Path)
    parser.add_argument("router")
    parser.add_argument("ft73")
    parser.add_argument("ipa")
    parser.add_argument(
        "readers", nargs=len(readers.NAMES), help=", ".join(readers.NAMES)
    )
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--preflight", action="store_true")
    group.add_argument("--plan")
    group.add_argument("--verify")
    a = parser.parse_args(argv)
    try:
        with journey._evidence():
            print(
                run(
                    a.root,
                    a.binary,
                    a.router,
                    a.ft73,
                    a.ipa,
                    dict(zip(readers.NAMES, a.readers, strict=True)),
                    preflight=a.preflight,
                    plan_pin=a.plan,
                    verify=a.verify,
                )
            )
        return 0
    except KeyboardInterrupt:
        return 130
    except exp.Invalid:
        print("ft75_invalid", file=sys.stderr)
    except Exception:
        print("ft75_failed", file=sys.stderr)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
