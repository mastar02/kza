"""FT73. Cross sealed synthetic phonetic, ASR and typed routing evidence.

No microphone, live worker, household service or action plan is invoked.
The release-mode test binary reports typed local routes for synthetic
strings. No result from this experiment authorizes a production change.
"""

import os
from pathlib import Path
import sys

import delivery_reach as reach
import delivery_reach_inputs as inputs
import experiment as exp
from experiment import require
from hybrid_run import encode, sha
import journey_identity as identity
import journey_run as journey
import profile_stage as stage
import transfer_reads as readers
import transfer_router as router

FOLDER = "ft73-reach1"
INDEX = "index.json"
TOTALS = "totals.json"


def _plan(binary, pin, ipa, seals):
    git, stamp = router._target(binary, pin)
    source = exp.source()
    modules = (inputs, reach, readers, router, sys.modules[__name__])
    paths = [Path(m.__file__).resolve(strict=True) for m in modules]
    require(
        source["git"] == git
        and all(p.parent == exp.LAB and p.is_file() for p in paths)
        and len(set(paths)) == len(paths),
        "ft73_source",
    )
    return dict(
        schema="nexa-synthetic-ft73-v1",
        source=source,
        code={p.name: exp.digest(p) for p in paths},
        router=pin,
        ipa=ipa,
        readers=seals,
        reader_order=list(readers.NAMES),
        synthetic_only=True,
        independent_validation=False,
        production_authorized_by_report=False,
    ), stamp


def _files(plan, outcomes, totals):
    body = encode(totals)
    require(
        totals["schema"] == "nexa-synthetic-ft73t-v1"
        and totals["unit"] == "one_wave"
        and totals["profile"] == "pause"
        and totals["synthetic_only"] is True
        and totals["production_authorized_by_report"] is False
        and totals["independent_validation"] is False
        and totals["physical_actions_measured"] is False
        and totals["repeats_are_independent"] is False
        and len(body) < 6 << 20,
        "ft73_claim",
    )
    meta = dict(
        plan=plan,
        routes=sha(encode(outcomes)),
        route_count=len(outcomes),
        outputs={TOTALS: sha(body)},
    )
    return {INDEX: encode(meta), TOTALS: body}


def _check(folder, pin, files):
    stage.private(folder, folder=True)
    require({p.name for p in folder.iterdir()} == set(files), "ft73_set")
    require(
        stage.locked(folder / INDEX, pin) == files[INDEX]
        and stage.locked(folder / TOTALS) == files[TOTALS],
        "ft73_check",
    )


def run(
    root,
    binary,
    pin,
    ipa,
    readers_by_name,
    *,
    preflight=False,
    plan_pin=None,
    verify=None,
):
    require(
        type(preflight) is bool
        and (sum((preflight, plan_pin is not None, verify is not None)) == 1)
        and identity.digest(pin)
        and identity.digest(ipa)
        and (plan_pin is None or identity.digest(plan_pin))
        and (verify is None or identity.digest(verify))
        and type(readers_by_name) is dict
        and readers_by_name.keys() == set(readers.NAMES)
        and all(map(identity.digest, readers_by_name.values()))
        and len(set(readers_by_name.values()) | {ipa}) == len(readers.NAMES) + 1,
        "ft73_mode",
    )
    seals = {key: readers_by_name[key] for key in readers.NAMES}
    node = stage.private(root, folder=True)
    folder = root / FOLDER
    if verify is not None:
        stage.private(folder, folder=True)
        stage.locked(folder / INDEX, verify)
    elif not preflight:
        require(not os.path.lexists(folder), "ft73_new")
    args = (binary, pin, ipa, seals)
    plan, stamp = _plan(*args)
    digest = sha(encode(plan))
    if plan_pin is not None:
        require(plan_pin == digest, "ft73_preflight")
    data = inputs.load(root, ipa, seals)
    if not preflight:
        outcomes = router.inspect(root, binary, pin, data[-1])
        totals = reach.report(*data, outcomes)
        files = _files(plan, outcomes, totals)
    require(
        _plan(*args) == (plan, stamp)
        and sha(encode(plan)) == digest
        and os.path.samestat(node, stage.private(root, folder=True)),
        "ft73_drift",
    )
    if preflight:
        return digest
    result = sha(files[INDEX])
    if verify is None:
        stage.store_new(root, folder, files)
    else:
        require(result == verify, "ft73_verify")
    _check(folder, result, files)
    return result


def main(argv=None):
    parser = exp.Parser(description=__doc__, allow_abbrev=False)
    parser.add_argument("root", type=Path)
    parser.add_argument("binary", type=Path)
    parser.add_argument("router")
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
        print("ft73_invalid", file=sys.stderr)
    except Exception:
        print("ft73_failed", file=sys.stderr)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
