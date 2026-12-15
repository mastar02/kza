"""Comparar pedidos sintéticos aislados, en sesión y con reentrega del mismo ID."""

import os
import signal
import sys
import tempfile
from pathlib import Path

import experiment as exp
import flow_pairs_bank as bank
import measure
import paired_brain as prior
import session_inputs as inputs
import session_receipts as receipts
import session_score as score
from ablate_transcript import fingerprint, write_rows
from bridge_proof_inputs import METHODS, check_pins
from experiment import require
from paired_brain_io import CONCURRENCY

SCHEMA = "nexa-synthetic-session-brain-v1"
PREREGISTRATION = "01d36603f775e42eec5822f2effc34996571c2a2"
RUST = "session::synthetic_voice_sessions"


def source():
    state = prior.source()
    for file in (
        "crates/nexa-brain/tests/support/session.rs",
        "crates/nexa-brain/tests/voice_lab/session.rs",
        "crates/nexa-brain/tests/voice_lab/session/audit.rs",
        "crates/nexa-brain/tests/voice_lab/session/observe.rs",
        "crates/nexa-brain/tests/voice_lab/session/tests.rs",
        "crates/nexa-proto/proto/nexa/v1/audio.proto",
        "tests-v2/voice_lab/session_brain.py",
        "tests-v2/voice_lab/session_inputs.py",
        "tests-v2/voice_lab/session_score.py",
        "tests-v2/voice_lab/session_receipts.py",
        "tests-v2/voice_lab/SESSION_BRAIN.md",
    ):
        state["runners"][file] = exp.digest(exp.ROOT / file)
    return state


def simulate(run, work, method, profile, arm, events, decisions):
    if arm == "isolated":
        rows = prior.simulate(run, work, method, profile, events, decisions)
        run["steps"][-1].update(treatment=arm)
        return rows, {}
    require(arm in ("single", "repeat") and method in METHODS, "closed_session_grid")
    path = work / f"{method}.decisions.jsonl"
    dest = work / f"{method}.{profile}.{arm}.receipts.jsonl"
    sha = run["artifacts"][path.name]
    require(exp.digest(path) == sha and not path.is_symlink(), "changed_session_input")
    env = dict(
        NEXA_LAB_DECISIONS=str(path),
        NEXA_LAB_RECEIPTS=str(dest),
        NEXA_LAB_POLICY=method,
        NEXA_LAB_TREATMENT=arm,
        NEXA_LAB_CONCURRENCY=str(CONCURRENCY),
    )
    suggestion = prior.PROFILES[profile]
    if suggestion:
        env["NEXA_LAB_SUGGESTION"] = suggestion
    cmd = [
        "cargo",
        "test",
        "--locked",
        "--offline",
        "-p",
        "nexa-brain",
        "--test",
        "voice_lab",
        "--",
        "--ignored",
        "--exact",
        RUST,
    ]
    exp.stage(run, RUST, cmd, dest, env)
    require(exp.digest(path) == sha and not path.is_symlink(), "changed_session_input")
    rows, replays = receipts.load(dest, decisions, sha, suggestion, method, arm)
    require(exp.digest(dest) == run["artifacts"][dest.name], "changed_session_output")
    tail, _ = measure.command_tail(events, decisions, rows)
    run["steps"][-1].update(
        method=method,
        profile=profile,
        treatment=arm,
        clips=len(rows),
        redeliveries=len(replays),
        max_in_flight=max((r["max_in_flight"] for r in rows.values()), default=None),
        llm_calls=sum(r["llm_calls"] for r in rows.values())
        + sum(r["llm_calls"] for r in replays.values()),
        command_tail=tail,
    )
    print(method, profile, arm, len(rows), len(replays), flush=True)
    return rows, replays


def execute(args, work):
    before = source()
    zones, methods, history, pins, old = inputs.load(args, work)
    protocol = dict(
        preregistration=PREREGISTRATION,
        historical=dict(
            source=old["source"],
            run_sha256=inputs.PAIRED,
            protocol=old["protocol"],
            protocol_sha256=old["protocol_sha256"],
            artifacts=old["artifacts"],
        ),
        bank_run_sha256=inputs.BANK,
        native_only=list(METHODS),
        mock_profiles=prior.PROFILES,
        treatments=list(score.ARMS[1:]),
        concurrency=CONCURRENCY,
        serial_per_wave=True,
        clock="maximum_native_crop_end_ceil_ms",
        invocation_bound_ms=2000,
        follow_up_links=False,
        stt_reads_per_delivery=1,
        pcm_transport="zeros_of_verified_crop_length",
    )
    run = dict(
        steps=[],
        artifacts={
            k: sha
            for k, sha in old["artifacts"].items()
            if k.endswith(".decisions.jsonl")
        },
    )
    profiles = {}
    records = []
    for profile in prior.PROFILES:
        data = {}
        for arm in score.ARMS:
            if arm == "historical":
                result = {k: (v, {}) for k, v in history[profile].items()}
            else:
                result = {
                    k: simulate(run, work, k, profile, arm, *methods[k])
                    for k in METHODS
                }
            data[arm] = list(score.cases(zones, methods, result, profile))
            records.extend(row | {"treatment": arm} for row in data[arm])
        profiles[profile] = dict(
            overall=score.report(data),
            by_gap={
                str(g): score.report(
                    {
                        k: [r for r in rows if r["gap_frames"] == g]
                        for k, rows in data.items()
                    }
                )
                for g in bank.GAPS
            },
        )
    write_rows(work / "cases.jsonl", records)
    run["artifacts"]["cases.jsonl"] = exp.digest(work / "cases.jsonl")
    require(before == source(), "changed_source")
    check_pins(pins)
    require(
        {p.name for p in work.iterdir()} == set(run["artifacts"]),
        "unexpected_artifacts",
    )
    check_pins({work / k: v for k, v in run["artifacts"].items()})
    return dict(
        source=before,
        protocol=protocol,
        protocol_sha256=fingerprint(protocol),
        profiles=profiles,
        steps=run["steps"],
        artifacts=run["artifacts"],
    )


def produce(args, output, staging):
    reservation = output.lstat()
    base = dict(
        schema=SCHEMA,
        scope="synthetic_pairs_only",
        production_authorized_by_report=False,
        physical_actions_measured=False,
        service_latency_measured=False,
        asr_measured=False,
        continuous_playback_measured=False,
    )
    phase = "evaluation"
    try:
        work = staging / "results"
        work.mkdir(mode=0o700)
        result = execute(args, work)
        phase = "publication"
        prior.publish(work, output, reservation, base | result | {"state": "complete"})
        return 0
    except Exception:
        # Nothing from a child process or an input file enters an error report.
        failure = staging / "failure"
        failure.mkdir(mode=0o700)
        prior.publish(
            failure,
            output,
            reservation,
            base | {"state": "error", "error_stage": phase},
        )
        return 2


def main(argv=None):
    parser = exp.Parser(description=__doc__, allow_abbrev=False)
    parser.add_argument("output", type=Path)
    for name in ("paired", "bank"):
        parser.add_argument(
            "--" + name, required=True, nargs=2, metavar=("DIR", "SHA256")
        )
    args = parser.parse_args(argv)
    mask = os.umask(0o077)
    try:
        output = inputs.prepare(args)
        with tempfile.TemporaryDirectory(
            dir=output.parent, prefix=".sessions-"
        ) as temp:
            code = produce(args, output, Path(temp))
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
