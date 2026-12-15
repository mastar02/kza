"""Medir cambios del veto de continuación en recortes sintéticos a 80 ms."""

import os
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

import experiment as exp
import flow_pairs
import flow_pairs_analysis as flow
import flow_pairs_bank as bank
import flow_pairs_inputs as pairs
import island_reads_inputs as files
import paced_tail_score as score
from ablate_transcript import fingerprint
from bridge_proof_inputs import METHODS, check_pins
from experiment import require
from measure import TAIL_STATES
from paired_brain import publish
from paired_brain_io import lines
from rebind_reads import same

PREREGISTRATION = "10e733edb693ae2f7acac44e95485f77d66b6937"
ORIGIN = "a8716aeec7cf6ec8fb78f3af611f3b5c92cac24f"
PRIOR = "069caee3a2e5ef16bb5f0d6ebde11bf226f8214f38c216cfbede1f61297d6b00"
CASES = "6dc66536f5a5465c5c5009f516ea4cf9348d408573348a57d02a8ee18bead14b"
BANK = "9685586d99c446bd5c276bec1c11f9b905c68a5b2206c984740888ee8699a512"
CACHE = "5993dd541b13ab696db18cf366fa00f1ccc54da513bf1bc412b5fdf6af87217c"
# Declared acquisition revision. The signed files do not embed a Git identity.
ACQUISITION = dict(
    git="716efcd371e94df57fd0105f3786d04c410e1111",
    runners={
        "crates/nexa-audiod/tests/voice_lab.rs": "e79c5591e57b9b6b6ebe6532f7979244ec56799b5d4118be6092cf5479be2947",
        "crates/nexa-audiod/tests/voice_lab/early_tail.rs": "b994ab1c4ce92a1b8ab5397ef3feab98b7d742eb10470c33e327ec22080d4982",
        "crates/nexa-audiod/tests/voice_lab/inference_cache.rs": "4b3ea37c5f7c327e045be4ab9196b1d9c02e6b867b5c6e17fb26c5ccc86f4bfd",
    },
    report_flag="NEXA_LAB_TAIL_REPORT=1",
)


def source():
    state = pairs.source()
    for name in (
        "paced_tail.py",
        "paced_tail_score.py",
        "PACED_TAIL.md",
        "paired_brain.py",
        "paired_brain_io.py",
        "island_reads_inputs.py",
    ):
        state["runners"]["tests-v2/voice_lab/" + name] = exp.digest(exp.LAB / name)
    return state


def observations(row, event):
    require(
        type(row) is dict
        and row.keys() == {"id", "sha256", "clips"}
        and row["id"] == event["id"]
        and row["sha256"] == event["sha256"]
        and type(row["clips"]) is list
        and len(row["clips"]) == len(event["clips"]),
        "tail_wave",
    )
    out = []
    for clip, native in zip(row["clips"], event["clips"], strict=True):
        require(
            type(clip) is dict
            and clip.keys() == {*score.BOUNDS, "reads"}
            and all(type(clip[k]) is int and clip[k] == native[k] for k in score.BOUNDS)
            and type(clip["reads"]) is list
            and len(clip["reads"]) == len(score.DELAYS),
            "tail_slot",
        )
        for r, delay in zip(clip["reads"], score.DELAYS, strict=True):
            require(
                type(r) is dict
                and r.keys() == {"delay_ms", "started_us", "elapsed_us", "state"}
                and type(r["delay_ms"]) is type(delay)
                and r["delay_ms"] == delay
                and type(r["started_us"]) is type(r["elapsed_us"]) is int
                and r["started_us"] >= (delay or 0) * 1000
                and r["elapsed_us"] >= 0
                and r["started_us"] + r["elapsed_us"] < 2**64
                and r["state"] in TAIL_STATES,
                "tail_query",
            )
        require(clip["reads"][-1]["state"] == native["command_tail"], "late_mismatch")
        out.append(clip["reads"])
    return out


def arguments(argv):
    parser = exp.Parser(description=__doc__, allow_abbrev=False)
    parser.add_argument("output", type=Path)
    for name in ("prior", "bank", "cache", "tune", "guard"):
        parser.add_argument("--" + name, type=Path, required=True)
    for method in METHODS:
        parser.add_argument(
            "--" + method,
            nargs=5,
            required=True,
            metavar=("CAPTURE", "CAPTURE_SHA", "SIDECAR_SHA", "TAIL_JSONL", "TAIL_SHA"),
        )
    return parser.parse_args(argv)


def prepare(args):
    native = SimpleNamespace(
        mode="analyze",
        output=args.output,
        tune=args.tune,
        guard=args.guard,
        bank=(args.bank, BANK),
        cache=(args.cache, CACHE),
        **{m: getattr(args, m)[:3] for m in METHODS},
    )
    extra = {args.prior / "run.json": PRIOR, args.prior / "cases.jsonl": CASES}
    for m in METHODS:
        capture, _, _, tail, sha = getattr(args, m)
        require(Path(tail) == Path(capture + ".tails.jsonl"), "wrong_tail_path")
        files.merge_pins(extra, [(Path(tail), sha)])
    dest = exp.outside(args.output)
    require(
        all(
            not p.is_symlink()
            and not dest.is_relative_to(exp.outside(p))
            and not p.resolve().is_relative_to(dest)
            for p in [args.prior, *extra]
        ),
        "overlap",
    )
    return native, extra, flow_pairs.prepare(native)


def history(root, current):
    run = files.read_object(root / "run.json")
    p = run["protocol"]
    require(
        run["schema"] == "nexa-synthetic-flow-analyze-v1"
        and run["state"] == "complete"
        and run["scope"] == "synthetic_pairs_only"
        and run["actions_measured"] is False
        and run["production_authorized_by_report"] is False
        and run["service_latency_measured"] is False
        and all(
            s["git"] == ORIGIN and s["dirty"] is False
            for s in (run["source"], p["source"])
        )
        and run["cases_sha256"] == CASES
        and run["protocol_sha256"] == fingerprint(p)
        and p["clock"] == current["clock"] == "paced"
        and p["includes_followups"] is False
        and p["timing_scope"] == "synthetic_source_enqueue_only"
        and p["pipeline_wall_bound"] == "aggregate_only"
        and p["service_latency_measured"] is False
        and all(
            same(p[k], current[k])
            for k in ("bank", "bank_run_sha256", "cache_sha256", "stored")
        )
        and all(
            same(p[m]["policy"], current[m]["policy"])
            and same(p[m]["source_clock"]["period_us"], pairs.PERIOD_US)
            for m in METHODS
        ),
        "wrong_reference",
    )
    rows = list(lines(root / "cases.jsonl"))
    require(
        same(
            run["result"],
            dict(
                overall=flow.summarize(rows),
                by_gap={
                    str(g): flow.summarize([r for r in rows if r["gap_frames"] == g])
                    for g in bank.GAPS
                },
            ),
        ),
        "changed_reference",
    )
    return rows, p


def window_bound(path, pins, observations):
    # The cache timer contains the whole WAV. Both the last source tick and
    # every response relative to receipt bound that duration from below.
    # They overlap, so take one maximum per WAV, then use only the signed sum.
    side = pairs.read_side(path, pins)
    require("follow_report" not in side, "unexpected_followups")
    minimum = 0
    for clock, (key, crops) in zip(
        side["source_clock"]["cases"], observations.items(), strict=True
    ):
        require(clock["id"] == key, "clock_order")
        late = clock["late_us"]
        last_tick = len(late) * pairs.PERIOD_US + late[-1]
        response = max(
            (r["started_us"] + r["elapsed_us"] for crop in crops for r in crop),
            default=0,
        )
        minimum += max(last_tick, response)
    require(side["pipeline_wall_sum_ms"] >= minimum / 1000, "impossible_query_time")
    return minimum


def evaluate(args, native, extra):
    before = source()
    check_pins(extra)
    streams, zones, pins, p = pairs.load(native, before)
    files.merge_pins(pins, extra.items())
    sources, registered = bank.sources(args.tune, args.guard)
    require(same(registered, p["bank"]["inputs"]), "different_source_banks")
    for root in (args.tune, args.guard):
        files.merge_pins(
            pins,
            [(root / "manifest.jsonl", registered[root.name]["manifest_sha256"])]
            + [
                (root / (key + ".wav"), row["sha256"])
                for key, row in sources.items()
                if row["split"] == root.name
            ],
        )
    old, previous = history(args.prior, p)
    cases = flow.evaluate(streams, zones)
    readings = {}
    for m in METHODS:
        path, _, _, tail, sha = getattr(args, m)
        p[m]["tail_sha256"] = sha
        readings[m] = {}
        # Reparse the pinned capture with duplicate-field rejection too.
        for raw, event, row in zip(
            lines(Path(path)), streams[m].values(), lines(Path(tail)), strict=True
        ):
            require(same(raw, event), "capture_row")
            readings[m][event["id"]] = observations(row, event)
        p[m]["min_pipeline_with_queries_us"] = window_bound(
            Path(path), pins, readings[m]
        )
    result = score.analyze(old, cases, readings, previous, p)
    p.update(
        preregistration=PREREGISTRATION,
        prior_run_sha256=PRIOR,
        prior_cases_sha256=CASES,
        prior_protocol_sha256=fingerprint(previous),
        prior_git=ORIGIN,
        acquisition=ACQUISITION,
        acquisition_git_embedded=False,
        delay_ms=score.DELAYS,
        primary_delay_ms=250,
        retain_us=score.RETAIN_US,
        includes_followups=False,
        timing_scope="subscriber_reception_to_local_tail_query",
    )
    check_pins(pins)
    require(before == source(), "changed_source")
    return dict(
        source=before, protocol=p, protocol_sha256=fingerprint(p), result=result
    )


def main(argv=None):
    args = arguments(argv)
    mask = os.umask(0o077)
    try:
        native, extra, output = prepare(args)
        reservation = output.lstat()
        run = dict(
            schema="nexa-synthetic-paced-tail-v1",
            scope="synthetic_pairs_only",
            state="error",
            actions_measured=False,
            service_latency_measured=False,
            production_authorized_by_report=False,
        )
        with tempfile.TemporaryDirectory(dir=output.parent, prefix=".tail-") as staging:
            work = Path(staging) / "results"
            work.mkdir(mode=0o700)
            try:
                result = evaluate(args, native, extra)
                run.update(state="complete", **result)
            except Exception:
                # No raw inputs, paths, traces or model output in the error report.
                run["error"] = "inconsistent_or_missing_evidence"
            publish(work, output, reservation, run)
        print(run["state"])
        return 0 if run["state"] == "complete" else 2
    except (exp.Invalid, ValueError, OSError, TypeError):
        print("No se pudo reservar o publicar el informe.", file=sys.stderr)
        return 2
    finally:
        os.umask(mask)


if __name__ == "__main__":
    raise SystemExit(main())
