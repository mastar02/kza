"""Comparar recortes causales de voz con tres capturas nativas de pares sintéticos."""

import json
import os
import struct
import sys
import tempfile
import wave
from pathlib import Path

import causal_cover_cache as cache
import experiment as exp
import flow_pairs
import flow_pairs_bank as bank
import flow_pairs_inputs as inputs
import speech_islands_report as report
import speech_islands_stream as online
from ablate_transcript import fingerprint, write_rows
from bridge_proof_inputs import METHODS, check_pins
from experiment import Invalid, require

SCHEMA = "nexa-synthetic-speech-islands-v1"
PREREGISTRATION = "095310b8f6d2114df6cc9d80ef76ba68c4812bc2"


def source():
    state = inputs.source()
    for name in (
        "speech_islands.py",
        "speech_islands_report.py",
        "speech_islands_stream.py",
        "SPEECH_ISLANDS.md",
    ):
        state["runners"]["tests-v2/voice_lab/" + name] = exp.digest(exp.LAB / name)
    return state


def segment(signal, scores):
    """No access to case labels, native events or end-of-input markers."""
    stream = online.Stream()
    decisions = []
    for sound, row in zip(signal, scores, strict=True):
        result = stream.step(
            sound, *(cache.probability(row[k]) for k in ("primary", "bank", "probe"))
        )
        if result is not None:
            decisions.append(result)
    return decisions, stream.acoustic.diagnostics()


def evaluate(args, source):
    streams, labels, pins, protocol = inputs.load(args, source)
    # load() already verified the archive and its three matched traces.
    # Derive actual frame observations with the same PCM and bit checks.
    records = cache.envelope(Path(args.cache[0]), protocol)
    rows = []
    for key, record in zip(streams["current"], records, strict=True):
        native = {k: streams[k][key] for k in METHODS}
        path = Path(args.bank[0]) / (key + ".wav")
        signal = [
            online.Acoustic(v, r)
            for v, r in cache.observe(path, record, native["current"], native["h90"])
        ]
        decisions, stats = segment(signal, record["scores"])
        # First use of annotation data after all irreversible decisions.
        rows.append(report.row(labels[key], native, signal, decisions, stats))
    require(
        len(rows) == bank.TOTAL
        and all(
            sum(r["gap_frames"] == g for r in rows) == bank.PAIRS for g in bank.GAPS
        ),
        "wrong_grid",
    )
    return rows, pins, protocol


def frozen(rows, name):
    """Only the fields needed by recognize.bank(..., capture) in frozen mode."""
    for row in rows:
        clips = []
        previous = 0
        for crop in row["methods"][name]["clips"]:
            start, end = crop["start"], crop["end"]
            require(
                previous <= start < end <= row["frames"] * bank.FRAME
                and not start % bank.FRAME
                and not end % bank.FRAME
                and end - start <= online.MAX_LENGTH * bank.FRAME,
                "invalid_candidate",
            )
            previous = end
            clips.append(dict(start=start, end=end))
        yield dict(id=row["id"], sha256=row["sha256"], clips=clips)


def execute(args, work):
    before = source()
    rows, pins, protocol = evaluate(args, before)
    protocol.update(
        preregistration=PREREGISTRATION,
        rule=online.RULE,
        advisory_lookahead_frames=report.TAIL,
        native_followups_observed=False,
    )
    result = dict(
        overall=report.summary(rows),
        by_gap={
            str(g): report.summary([r for r in rows if r["gap_frames"] == g])
            for g in bank.GAPS
        },
    )
    write_rows(work / "cases.jsonl", rows)
    digests = {}
    for name in report.CANDIDATES:
        path = work / (name + ".jsonl")
        write_rows(path, frozen(rows, name))
        digests[name] = exp.digest(path)
    check_pins(pins)
    require(source() == before, "changed_source")
    return dict(
        source=before,
        protocol=protocol,
        protocol_sha256=fingerprint(protocol),
        cases_sha256=exp.digest(work / "cases.jsonl"),
        crops_sha256=digests,
        result=result,
    )


def arguments(argv):
    parser = exp.Parser(description=__doc__, allow_abbrev=False)
    parser.add_argument("output", type=Path)
    for split in ("tune", "guard"):
        parser.add_argument("--" + split, type=Path, required=True)
    for item in ("bank", "cache"):
        parser.add_argument(
            "--" + item, required=True, nargs=2, metavar=(item.upper(), "SHA256")
        )
    for item in METHODS:
        parser.add_argument(
            "--" + item,
            required=True,
            nargs=3,
            metavar=("CAPTURE", "SHA256", "SIDECAR_SHA256"),
        )
    parser.set_defaults(mode="analyze")
    return parser.parse_args(argv)


def main(argv=None):
    args = arguments(argv)
    mask = os.umask(0o077)
    try:
        try:
            output = flow_pairs.prepare(args)
        except (Invalid, OSError, ValueError):
            print(
                "Se requieren insumos separados y un destino nuevo fuera de Git.",
                file=sys.stderr,
            )
            return 2
        run = dict(
            schema=SCHEMA,
            scope="synthetic_pairs_only",
            state="error",
            production_authorized_by_report=False,
            actions_measured=False,
            native_candidate_publication=False,
            asr_measured=False,
            service_latency_measured=False,
        )
        try:
            with tempfile.TemporaryDirectory(dir=output) as temp:
                work = Path(temp)
                result = execute(args, work)
                for path in work.iterdir():
                    path.rename(output / path.name)
            run.update(result, state="complete")
        except Invalid as err:
            run["error"] = err.args[0]
        except (
            ValueError,
            OSError,
            TypeError,
            KeyError,
            IndexError,
            AttributeError,
            OverflowError,
            EOFError,
            wave.Error,
            struct.error,
        ):
            run["error"] = "invalid_or_missing_evidence"
        with (output / "run.json").open("x", encoding="utf8") as handle:
            json.dump(run, handle, indent=2, sort_keys=True, allow_nan=False)
        print(run["state"], run.get("error", ""))
        return 0 if run["state"] == "complete" else 2
    finally:
        os.umask(mask)


if __name__ == "__main__":
    sys.exit(main())
