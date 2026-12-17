"""Shared writer and independent verifier for pinned TR1-P comparisons.

Only pinned synthetic suites can submit a previously authenticated plan. Each
suite binds the recipe, the recordings and the scoring policy. This module
checks the exact schedule, launch results and late changes before publication.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re
import subprocess
import sys
from typing import Callable

import experiment as exp
import frozen_transitions as frozen
import profile_stage as stage
from experiment import Invalid, require
from fresh_bank import publish
from hybrid_run import encode, sha
from ma1_score import ERRORS

INDEX = "index.json"
SUITES = {"ba16": "51", "sfw2": "50", "ba22": "52", "ba23": "52f"}
NAME = r"[a-z0-9][a-z0-9_-]{0,63}"
FILE = re.compile(NAME + r"\.jsonl")
PIN = re.compile("[0-9a-f]{64}")
CORE = (
    "paired_house.py",
    "frozen_transitions.py",
    "experiment.py",
    "profile_stage.py",
    "profile_execute.py",
    "fresh_bank.py",
    "boundary_proof.py",
    "endpoint_report.py",
    "hybrid_run.py",
    "ma1_score.py",
    "transition_score.py",
)


@dataclass(frozen=True)
class Batch:
    columns: dict[str, bytes]
    schedule: tuple[tuple[str, str, str, str], ...]
    metadata: dict
    score: Callable[[dict[str, bytes]], dict]


def _path(name):
    return type(name) is str and FILE.fullmatch(name)


def _context(suite, version, batch, dependencies, producer):
    require(
        type(batch) is Batch
        and type(batch.columns) is dict
        and 1 <= len(batch.columns) <= 4
        and all(
            _path(k) and type(v) is bytes and 0 < len(v) <= stage.LIMIT
            for k, v in batch.columns.items()
        )
        and type(batch.metadata) is dict
        and batch.metadata
        and callable(batch.score)
        and type(batch.schedule) is tuple
        and 1 <= len(batch.schedule) <= 72,
        "pair_columns",
    )
    outputs = set()
    used = set()
    for step in batch.schedule:
        require(type(step) is tuple and len(step) == 4, "pair_step")
        name, src, initial, mode = step
        require(
            _path(name)
            and name not in batch.columns
            and name not in outputs
            and _path(src)
            and src in batch.columns
            and type(initial) is str
            and initial in frozen.tr.INITIALS
            and type(mode) is str
            and mode in frozen.proof.MODES,
            "pair_schedule",
        )
        outputs.add(name)
        used.add(src)
    require(used == batch.columns.keys(), "pair_unused")
    require(
        type(dependencies) is tuple
        and dependencies
        and all(
            type(n) is str and re.fullmatch(r"[a-z0-9_]+\.py", n) for n in dependencies
        ),
        "pair_modules",
    )
    source = exp.source()
    if producer is not None:
        source["git"] = producer
    return dict(
        schema="nexa-synthetic-paired-house-v1",
        suite=suite,
        version=version,
        simulation=frozen.identity(version),
        synthetic_only=True,
        independent_validation=False,
        physical_actions_measured=False,
        production_authorized_by_report=False,
        source=source,
        dependencies={
            n: exp.digest(exp.LAB / n) for n in sorted(set(CORE + dependencies))
        },
        schedule=batch.schedule,
        evidence=batch.metadata,
        input_sha256={k: sha(v) for k, v in batch.columns.items()},
    )


def _contents(folder, pins, indexed):
    expected = set(pins) | ({INDEX} if indexed else set())
    stage.private(folder, folder=True)
    require({p.name for p in folder.iterdir()} == expected, "pair_files")
    for name, pin in pins.items():
        stage.locked(folder / name, pin)


def _launch(folder, brain, version, context):
    outputs = {}
    for j, (name, src, initial, mode) in enumerate(context["schedule"], 1):
        raw_pin = frozen.execute(
            brain,
            version,
            folder / src,
            folder / name,
            context["input_sha256"][src],
            initial,
            mode,
        )
        require(type(raw_pin) is str and PIN.fullmatch(raw_pin), "pair_result")
        stage.locked(folder / name, raw_pin)
        outputs[name] = raw_pin
        if j % 12 == 0:
            print("paired_house", j, file=sys.stderr, flush=True)
    return outputs


def run(
    root: Path,
    out: Path,
    suite,
    version,
    load,
    dependencies,
    *,
    brain=None,
    verify=None,
    producer=None,
):
    """Verify reruns scoring, never calls the simulation or modifies artifacts.

    producer can authenticate an older reader only if the external seal, all
    dependencies and the complete original report still reproduce exactly.
    """
    try:
        require(
            type(suite) is str
            and suite in SUITES
            and type(version) is str
            and version == SUITES[suite]
            and (brain is None) != (verify is None)
            and (verify is None or type(verify) is str and PIN.fullmatch(verify))
            and (
                producer is None
                or (
                    verify is not None
                    and type(producer) is str
                    and re.fullmatch("[0-9a-f]{40}", producer)
                )
            )
            and out.parent == root
            and re.fullmatch(NAME, out.name),
            "pair_mode",
        )
        stage.private(root, folder=True)

        def prepare():
            batch = load()
            return batch, _context(suite, version, batch, dependencies, producer)

        batch, context = prepare()
        frozen_context = encode(context)

        def inspect(folder, pins, previous=None):
            names = {r[0] for r in batch.schedule}
            require(
                type(pins) is dict
                and pins.keys() == names
                and all(type(h) is str and PIN.fullmatch(h) for h in pins.values()),
                "pair_seals",
            )
            bodies = {
                k: stage.locked(folder / k, pins[k]) for k, _, _, _ in batch.schedule
            }
            outcome = batch.score(bodies)
            require(type(outcome) is dict and outcome, "pair_outcome")
            data = encode(dict(**context, output_sha256=pins, outcome=outcome))
            require(
                {k: sha(body) for k, body in bodies.items()} == pins
                and encode(prepare()[1]) == frozen_context
                and encode(_context(suite, version, batch, dependencies, producer))
                == frozen_context
                and encode(dict(**context, output_sha256=pins, outcome=outcome))
                == data,
                "pair_drift",
            )
            require(len(data) < stage.LIMIT, "pair_size")
            inventory = context["input_sha256"] | pins
            _contents(folder, inventory, previous is not None)
            if previous is None:
                publish(folder / INDEX, data)
            else:
                require(previous == data, "pair_replay")
            require(stage.locked(folder / INDEX) == data, "pair_index")
            _contents(folder, inventory, True)
            return data

        if verify is None:
            with stage.pending(root, out) as folder:
                for k, body in batch.columns.items():
                    publish(folder / k, body)
                data = inspect(folder, _launch(folder, brain, version, context))
        else:
            stage.private(out, folder=True)
            previous = stage.locked(out / INDEX, verify)
            pins = stage.record(previous, "pair_record")["output_sha256"]
            data = inspect(out, pins, previous)
        require(stage.locked(out / INDEX) == data, "pair_commit")
        return sha(data)
    except (*ERRORS, subprocess.SubprocessError, RuntimeError):
        raise Invalid("paired_house") from None
