"""FT77. Apply the frozen phonetic model and router to the synthetic VD54 bank."""

import os
from pathlib import Path
import resource
import sys

import alternate_inputs as inputs
import alternate_phonetic as evidence
import alternate_table as table
import delivery_ipa as storage
import experiment as exp
from experiment import require
from hybrid_run import encode, sha
import journey_identity as identity
import journey_run as journey
import profile_stage as stage
import transfer_router as router

FOLDER = "ft77-alternate1"
PREVIOUS = "3b99d4103dbee052b422844355e62e64ef1ede4eadc813b353c50ce9081f85ed"
CURRENT = "a30aef4744ff36175dd55dfb29cc9e9a7864e5d4d5fefab83aa1d62208c71453"


def _earlier(binary):
    # The verified FT75 release fixture has the same Cargo filename as
    # the FT77 one. Stage the earlier executable separately, never replace it.
    return exp.ROOT / "target" / "release" / "deps" / binary.name


def _source(root, binary, pin, seals):
    require(pin == CURRENT and binary != _earlier(binary), "ft77_binary")
    head, stamp = router._target(binary, pin)
    prior, previous = router._target(_earlier(binary), PREVIOUS)
    paths = storage.ipa.checked_models(root)
    source = exp.source()
    modules = (
        inputs,
        inputs.historical,
        evidence,
        table,
        table.causal,
        table.causal.readers,
        table.causal.inputs,
        storage,
        storage.phonetic,
        storage.ipa,
        storage.phonetic.ipa,
        storage.edges,
        storage.margins,
        router,
        sys.modules[__name__],
    )
    files = [Path(m.__file__).resolve(strict=True) for m in modules]
    files.append(exp.LAB / "ALTERNATE.md")
    require(
        source["git"] == head == prior
        and len(set(files)) == len(files)
        and all(p.parent == exp.LAB and p.is_file() for p in files),
        "ft77_source",
    )
    plan = dict(
        schema="nexa-synthetic-ft77-plan-v1",
        synthetic_only=True,
        independent_validation=False,
        production_authorized_by_report=False,
        source=source,
        router=pin,
        previous_router=PREVIOUS,
        previous_receipt="25fa47ad039672f99f42179d5455fd68c3ec9422acf032625e68ebce04e4cf84",
        code={p.name: exp.digest(p) for p in files},
        fit=storage.ipa.FIT,
        models=storage.phonetic.ipa.PINS,
        rule=vars(storage.ipa.RULE),
        provider="CPUExecutionProvider",
        threads=2,
        reader_order=list(inputs.NAMES),
        readers=seals,
        order=list(storage.ORDERS),
    )
    return paths, (stamp, previous), plan


def _inventory(root, seals):
    data = inputs.load(root, seals)
    slots, pcm, layout, views, clock, tails, readings = data
    samples = evidence.samples(pcm, layout)
    inventory = dict(
        clips=sha(encode([(x.key, sha(x.pcm), len(x.pcm) // 2) for x in samples])),
        edges=sha(encode(list(layout.items()))),
        slots=sha(encode([(c, order, m, marks) for c, order, m, _, marks in slots])),
        signals=sha(encode([views, clock, tails])),
        asr=sha(encode(readings)),
        n=len(samples),
    )
    return data, samples, inventory


def _outputs(root, binary, pin, data, plan, runs, peak):
    slots, pcm, layout, views, clock, tails, readings = data
    tape = evidence.tape(pcm, layout, runs)
    outputs = {}
    for name, executable, digest in (
        ("ft75", _earlier(binary), PREVIOUS),
        ("ft77", binary, pin),
    ):
        outcomes = router.inspect(root, executable, digest, readings)
        outputs[name] = _table(slots, tape, views, clock, tails, readings, outcomes)
    require(
        outputs["ft75"]["route_count"] == outputs["ft77"]["route_count"] > 0,
        "ft77_routes",
    )
    return storage._files(plan, runs, peak, outputs)


def _table(slots, tape, views, clock, tails, readings, outcomes):
    totals = table.report(slots, tape, views, clock, tails, readings, outcomes)
    require(
        totals["schema"] == "nexa-synthetic-ft77-v1"
        and totals["synthetic_only"] is True
        and all(
            totals[k] is False
            for k in (
                "wake_pulses_measured",
                "production_authorized_by_report",
                "independent_validation",
                "physical_actions_measured",
                "repeats_are_independent",
            )
        ),
        "ft77_scope",
    )
    totals.update(
        route_count=len(outcomes),
        routes=sha(encode(outcomes)),
        ballots=sha(encode(list(tape.items()))),
    )
    return totals


def run(root, binary, pin, readers, *, preflight=False, plan_pin=None, verify=None):
    require(
        type(preflight) is bool
        and sum((preflight, plan_pin is not None, verify is not None)) == 1
        and identity.digest(pin)
        and (plan_pin is None or identity.digest(plan_pin))
        and (verify is None or identity.digest(verify))
        and type(readers) is dict
        and readers.keys() == set(inputs.NAMES)
        and all(map(identity.digest, readers.values()))
        and len(set(readers.values()) | {pin}) == len(inputs.NAMES) + 1,
        "ft77_mode",
    )
    seals = {k: readers[k] for k in inputs.NAMES}
    node = stage.private(root, folder=True)
    folder = root / FOLDER
    if verify is not None:
        stage.private(folder, folder=True)
        stage.locked(folder / storage.INDEX, verify)
    elif not preflight:
        require(not os.path.lexists(folder), "ft77_new")

    identity_args = root, binary, pin, seals
    source = _source(*identity_args)
    data, samples, inventory = _inventory(root, seals)
    paths, _, base = source
    plan = dict(base, inventory=inventory)
    digest = sha(encode(plan))
    if plan_pin is not None:
        require(plan_pin == digest, "ft77_preflight")
        runs = [
            storage.phonetic.pass_once(samples, paths, reverse)
            for reverse in (False, True)
        ]
        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        if sys.platform == "darwin":
            peak = (peak + 1023) // 1024
    if verify is not None:
        runs, peak, _ = storage._restore(folder, verify, plan)
    if not preflight:
        files = _outputs(root, binary, pin, data, plan, runs, peak)

    del data, samples
    require(
        (preflight or _inventory(root, seals)[2] == inventory)
        and _source(*identity_args) == source
        and sha(encode(plan)) == digest
        and os.path.samestat(node, stage.private(root, folder=True)),
        "ft77_drift",
    )
    if preflight:
        return digest
    result = sha(files[storage.INDEX])
    if verify is None:
        stage.store_new(root, folder, files)
    else:
        require(result == verify, "ft77_verify")
    saved = storage._restore(folder, result, plan)
    require(storage._files(plan, *saved) == files, "ft77_check")
    return result


def main(argv=None):
    parser = exp.Parser(description=__doc__, allow_abbrev=False)
    parser.add_argument("root", type=Path)
    parser.add_argument("binary", type=Path)
    parser.add_argument("router")
    parser.add_argument(
        "readers", nargs=len(inputs.NAMES), help=", ".join(inputs.NAMES)
    )
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--preflight", action="store_true")
    group.add_argument("--plan")
    group.add_argument("--verify")
    args = parser.parse_args(argv)
    try:
        with journey._evidence():
            print(
                run(
                    args.root,
                    args.binary,
                    args.router,
                    dict(zip(inputs.NAMES, args.readers, strict=True)),
                    preflight=args.preflight,
                    plan_pin=args.plan,
                    verify=args.verify,
                )
            )
        return 0
    except KeyboardInterrupt:
        return 130
    except exp.Invalid:
        print("ft77_invalid", file=sys.stderr)
    except Exception:
        print("ft77_failed", file=sys.stderr)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
