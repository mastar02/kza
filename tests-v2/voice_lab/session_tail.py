"""Simular Brain en sesión con lectura al fin del WAV o a 250 ms de la recepción."""

import argparse
import os
import signal
import sys
import tempfile
from pathlib import Path

import experiment as exp
import paced_tail as tail
import paired_brain as paired
import session_brain as session
import session_tail_inputs as inputs
import session_tail_score as score
from ablate_transcript import fingerprint, write_rows
from bridge_proof_inputs import METHODS, check_pins
from experiment import require
from paired_brain_io import CONCURRENCY
from session_tail_inputs import ARMS

PREREGISTRATION = "e082bb8347df4d79ccf5ee2fc182c3cf3d9cbb41"


def source():
    state = session.source()
    capture = tail.source()
    require(state["git"] == capture["git"], "changed_checkout")
    state["runners"].update(capture["runners"])
    for name in (
        "session_tail.py",
        "session_tail_inputs.py",
        "session_tail_score.py",
        "SESSION_TAIL.md",
        "paced_brain_inputs.py",
    ):
        state["runners"]["tests-v2/voice_lab/" + name] = exp.digest(exp.LAB / name)
    return state


def execute(brain, args, native, extra, work):
    before = source()
    zones, methods, population, pins, protocol = inputs.load(brain, args, native, extra)
    protocol.update(
        preregistration=PREREGISTRATION,
        native_only=list(METHODS),
        mock_profiles=paired.PROFILES,
        treatment="single",
        arms=list(ARMS),
        concurrency=CONCURRENCY,
        serial_per_wave=True,
        clock="maximum_native_crop_end_ceil_ms",
        invocation_bound_ms=2000,
        follow_up_links=False,
        stt_reads_per_delivery=1,
        pcm_transport="zeros_of_verified_crop_length",
        pairing="complete_wave_per_method",
        not_compared=["shadow_ms", "command_tail"],
    )
    records, steps = [], []
    runs = {arm: dict(steps=[], artifacts={}) for arm in ARMS}
    for arm, run in runs.items():
        directory = work / arm
        directory.mkdir(mode=0o700)
        for m in METHODS:
            path = directory / f"{m}.decisions.jsonl"
            write_rows(path, methods[m][arm][1].values())
            run["artifacts"][path.name] = exp.digest(path)
    coverage = {
        m: score.by_gap(score.coverage, list(population[m].values())) for m in METHODS
    }
    profiles = {}
    for profile in paired.PROFILES:
        profiles[profile] = {}
        for m, arms in methods.items():
            receipts = {}
            for arm, (events, decisions) in arms.items():
                if not decisions:
                    receipts[arm] = {}
                    continue
                run = runs[arm]
                rows, again = session.simulate(
                    run, work / arm, m, profile, "single", events, decisions
                )
                require(not again and list(rows) == list(decisions), "wrong_deliveries")
                steps.append(run["steps"][-1] | {"arm": arm})
                receipts[arm] = rows
            cases = list(score.cases(m, profile, zones, arms, receipts))
            profiles[profile][m] = score.by_gap(
                score.report, cases, list(population[m].values())
            )
            records.extend(cases)
    artifacts = {}
    for arm, run in runs.items():
        d = work / arm
        require(
            not d.is_symlink()
            and {p.name for p in d.iterdir()} == set(run["artifacts"]),
            "unexpected_arm_artifacts",
        )
        artifacts.update({f"{arm}/{k}": v for k, v in run["artifacts"].items()})
    write_rows(work / "cases.jsonl", records)
    write_rows(
        work / "coverage.jsonl",
        (r for rows in population.values() for r in rows.values()),
    )
    for name in ("cases.jsonl", "coverage.jsonl"):
        artifacts[name] = exp.digest(work / name)
    require(
        {p.name for p in work.iterdir()} == {*ARMS, "cases.jsonl", "coverage.jsonl"},
        "unexpected_artifacts",
    )
    check_pins({work / name: sha for name, sha in artifacts.items()})
    check_pins(pins)
    require(source() == before, "changed_source")
    return dict(
        source=before,
        protocol=protocol,
        protocol_sha256=fingerprint(protocol),
        steps=steps,
        coverage=coverage,
        profiles=profiles,
        artifacts=artifacts,
    )


def produce(brain, args, native, extra, output, staging):
    reservation = output.lstat()
    base = dict(
        schema="nexa-synthetic-session-tail-v1",
        scope="synthetic_pairs_only",
        production_authorized_by_report=False,
        physical_actions_measured=False,
        service_latency_measured=False,
        asr_measured=False,
        continuous_playback_measured=False,
    )
    try:
        work = staging / "results"
        work.mkdir(mode=0o700)
        result = execute(brain, args, native, extra, work)
        paired.publish(work, output, reservation, base | result | {"state": "complete"})
        return 0
    except Exception as error:
        conflict = isinstance(error, exp.Invalid) and error.args == (
            "conflicting_tail",
        )
        failure = staging / "failure"
        failure.mkdir(mode=0o700)
        paired.publish(
            failure,
            output,
            reservation,
            dict(
                base,
                state="error",
                error="conflicting_tail"
                if conflict
                else "inconsistent_evidence_or_run",
            ),
        )
        return 2


def main(argv=None):
    parser = exp.Parser(description=__doc__, allow_abbrev=False)
    parser.add_argument("brain", type=Path, help="Corrida fijada de PACED_BRAIN")
    parser.add_argument(
        "capture",
        nargs=argparse.REMAINDER,
        help="Argumentos de paced_tail.py con destino nuevo",
    )
    ns = parser.parse_args(argv)
    args = tail.arguments(ns.capture)
    mask = os.umask(0o077)
    try:
        native, extra, output = inputs.prepare(ns.brain, args)
        with tempfile.TemporaryDirectory(
            dir=output.parent, prefix=".session-tail-"
        ) as d:
            code = produce(ns.brain, args, native, extra, output, Path(d))
        print("error" if code else "complete")
        return code
    except (exp.Invalid, OSError, ValueError, TypeError):
        print("No se pudo reservar o publicar el informe.", file=sys.stderr)
        return 2
    finally:
        os.umask(mask)


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, exp.terminate)
    raise SystemExit(main())
