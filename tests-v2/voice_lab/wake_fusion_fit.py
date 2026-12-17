"""WN14-F. Fit a paired synthetic verifier offline and rebuild its diagnoses."""

import math
import os
from pathlib import Path
import re
import signal
import sys

import experiment as exp
from experiment import require
from hybrid_run import encode, sha
import profile_stage as store
import wake_events_fit as events
import wake_fusion_inputs as inputs
import wake_fusion_model as model
import wake_posterior_fit as posterior

base = events.base
BLOB, REPORT = "fusion.f32le", "fit.json"
PLAN = "999afcc2bc5c6acccb12e2c93c8b841881b6f5c45121b1b3eac533f39e609c02"
MODEL = "8dc5c0e02be6f9f99af67494599072b9d9c9f1056220dd28587f55022b955d3a"
EVENTS = "4e866c1568de87c5da9c0208bb1de40823b9e554a755bad64ff16ffd6d25cdb8"


def source():
    previous = events.source()
    require(
        sha(encode(previous)) == EVENTS
        and sha(encode(inputs.source()))
        == "dc48c8e9c26df5bcd0fad4eb3e583cfc4e24b8d8d9dcfc2d75e4b8ecc7980712"
        and exp.digest(exp.LAB / "WAKE_FUSION.md") == PLAN
        and exp.digest(exp.LAB / "wake_fusion_model.py") == MODEL
        and model.char is posterior.model
        and model.turbo is events.wn8.model
        and model.paths is events.model
        and model.labels is events.labels
        and (model.SIZE, model.SEED, model.BATCH, model.EPOCHS)
        == (528776, 2026121714, 32, 18)
        and model.LABELS == ("on", "off", "reject")
        and model.RULES == ("direction", "events", "both")
        and base.data.CUT == 0.99,
        "wn14f_protocol",
    )
    return dict(
        plan=PLAN,
        network=MODEL,
        events=previous,
        posterior=posterior.source(),
        inputs=inputs.source(),
        fit=exp.digest(Path(__file__)),
    )


def directory(root, i):
    require(type(i) is int and i in (1, 2), "wn14f_replica")
    store.private(root, folder=True)
    return root / f"wn14-fit{i}"


def files(root, i, pin):
    folder = directory(root, i)
    store.private(folder, folder=True)
    require({f.name for f in folder.iterdir()} == {REPORT, BLOB}, "wn14f_files")
    raw = store.locked(folder / REPORT, base.pin(pin))
    report = store.record(raw, "wn14f_format")
    weights = store.locked(folder / BLOB, base.pin(report["weights"]))
    require(len(weights) == model.SIZE, "wn14f_size")
    return {REPORT: raw, BLOB: weights}


def _record(producer, runner, seals, raw, history, diagnostic):
    require(
        type(producer) is str
        and re.fullmatch("[a-f0-9]{40}", producer)
        and type(seals) is dict
        and set(seals) == {"turbo", "ctc", "paired"}
        and all(base.pin(pin) for pin in seals.values())
        and len(set(seals.values())) == 3
        and type(raw) is bytes
        and len(raw) == model.SIZE
        and type(history) is list
        and len(history) == model.EPOCHS
        and all(
            type(loss) is list
            and len(loss) == 2
            and all(type(t) is float and t >= 0.0 and math.isfinite(t) for t in loss)
            for loss in history
        )
        and type(diagnostic) is dict
        and set(diagnostic) == set(model.RULES),
        "wn14f_record",
    )
    return encode(
        dict(
            schema="nexa-synthetic-wn14-fit-v1",
            synthetic_only=True,
            production_authorized=False,
            independent_validation=False,
            physical_actions_measured=False,
            producer=producer,
            source=runner,
            versions=base.base.VERSIONS,
            threads=2,
            inputs=dict(
                purpose="fit",
                agenda=events.AGENDA,
                seals=seals,
                bank=events.front.BANK,
                inventory=events.front.INVENTORY,
                sequences_sha256=events.labels.SEQUENCES,
                diagnostics_sha256=events.DIAGNOSTICS,
                train=7344,
                held=540,
            ),
            seed=model.SEED,
            batch=model.BATCH,
            epochs=model.EPOCHS,
            labels=model.LABELS,
            tokens=model.labels.TOKENS,
            primary="both",
            threshold=base.data.CUT,
            ctc_factor=0.5,
            weights=sha(raw),
            objective=history,
            diagnostic=diagnostic,
        )
    )


def _restore(torch, split, raw):
    net = model.restore(torch, raw)
    require(model.dump(net[1], net[0]) == raw, "wn14f_reload")
    # Evaluate each diagnostic pair once. WN5's scorer must traverse the
    # same object at every position for all three summaries.
    readings = [(x, model.classify(torch, *net, x)) for x, _ in split.held]
    require(len(readings) == 540, "wn14f_held")

    def measure(rule):
        sequence = iter(readings)

        def judge(x):
            current = next(sequence, None)
            require(current is not None and x is current[0], "wn14f_order")
            return current[1][rule]

        result = base.data.diagnostic(split, judge)
        require(
            next(sequence, None) is None
            and result["total"]["closed"] == result["total"]["n"] == 540
            and result["total"]["eligible"] == 144,
            "wn14f_diagnostic",
        )
        return result

    return net, {key: measure(key) for key in model.RULES}


def _unchanged(root, runner, git):
    inputs.unchanged(root, "fit")
    require(runner == source() and git == exp.source(), "wn14f_changed")


def run(torch, root, i):
    folder = directory(root, i)
    require(not os.path.lexists(folder), "wn14f_occupied")
    git, runner = exp.source(), source()
    split, seals = inputs.training(root, i)
    train, held = events._targets(split)
    print("WN14 usable", len(train), len(held), file=sys.stderr, flush=True)
    raw, history = model.learn(torch, train, held, progress=base.base.progress)
    _, diagnostic = _restore(torch, split, raw)
    record = _record(git["git"], runner, seals, raw, history, diagnostic)
    _unchanged(root, runner, git)
    pack = {REPORT: record, BLOB: raw}
    pin = sha(record)
    store.store_new(root, folder, pack)
    require(files(root, i, pin) == pack, "wn14f_published")
    return pin


def verified(torch, root, pin, producer, *, replica=1):
    directory(root, replica)
    git, runner = exp.source(), source()
    first, second = (files(root, i, pin) for i in (1, 2))
    require(first == second, "wn14f_replicas")
    split, seals = inputs.training(root, replica)
    events._targets(split)
    model_pair, diagnostic = _restore(torch, split, first[BLOB])
    history = store.record(first[REPORT], "wn14f_report")["objective"]
    require(
        first[REPORT]
        == _record(producer, runner, seals, first[BLOB], history, diagnostic),
        "wn14f_rebuild",
    )
    _unchanged(root, runner, git)
    require(first == files(root, 1, pin) == files(root, 2, pin), "wn14f_drift")
    return model_pair, split.exposures, split.windows


def main(argv=None):
    parser = exp.Parser(description=__doc__, allow_abbrev=False)
    parser.add_argument("root", type=Path)
    parser.add_argument("--producer")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--replica", type=int, choices=(1, 2))
    group.add_argument("--verify")
    args = parser.parse_args(argv)
    os.umask(0o077)
    try:
        require((args.verify is None) == (args.producer is None), "wn14f_args")
        torch = base.base.runtime()
        if args.verify is not None:
            verified(torch, args.root, args.verify, args.producer)
            print(args.verify)
        else:
            print(run(torch, args.root, args.replica))
    except KeyboardInterrupt:
        print("wn14f_interrupted", file=sys.stderr)
        return 130
    except Exception as exc:
        safe = isinstance(exc, exp.Invalid) and re.fullmatch(
            r"wn(?:6|8|9|12|14)[a-z]?_[a-z0-9_]{1,32}", str(exc)
        )
        print(str(exc) if safe else "wn14f_failed", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, exp.terminate)
    sys.exit(main())
