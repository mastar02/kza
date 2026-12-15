"""Bind only the registered paced publications to their own neutral Turbo reads."""

import re
from pathlib import Path
from types import SimpleNamespace

import experiment as exp
import flow_pairs_analysis as flow
import flow_pairs_bank as bank
import flow_pairs_inputs as pairs
import island_reads_inputs as frozen
import island_reads_score as lexical
import measure
import paired_brain_io as proof
import recognize
from ablate_transcript import fingerprint
from bridge_proof_inputs import METHODS, check_pins
from experiment import require
from rebind_reads import ADAPTERS, same, timing
from session_inputs import BANK

ORIGIN = "a8716aeec7cf6ec8fb78f3af611f3b5c92cac24f"
FLOW = "069caee3a2e5ef16bb5f0d6ebde11bf226f8214f38c216cfbede1f61297d6b00"
CASES = "6dc66536f5a5465c5c5009f516ea4cf9348d408573348a57d02a8ee18bead14b"
CACHE = "5993dd541b13ab696db18cf366fa00f1ccc54da513bf1bc412b5fdf6af87217c"
RUNNER = "433bd632c39d80255dbe9bc15746db165bdadb87cbe21a3461512fc6bbfaf89a"


def external(args):
    yield args.flow / "run.json", FLOW
    yield args.flow / "cases.jsonl", CASES
    for name in METHODS:
        _, path, rows, meta = getattr(args, name)
        yield Path(path), rows
        yield Path(path).with_suffix(".meta.json"), meta


def prepare(args):
    paths = [args.tune, args.guard, args.bank, args.cache, args.flow]
    paths.extend(p for p, _ in external(args))
    for name in METHODS:
        path = getattr(args, name)[0]
        paths.extend((Path(path), Path(path + ".cache.json")))
    output = exp.outside(args.output)
    require(
        not args.output.is_symlink()
        and len({p.resolve() for p in paths}) == len(paths)
        and all(
            not p.is_symlink()
            and not output.is_relative_to(exp.outside(p))
            and not p.resolve().is_relative_to(output)
            for p in paths
        ),
        "overlapping_inputs",
    )
    output.mkdir(mode=0o700)
    return output


def recover(args):
    extra = {}
    frozen.merge_pins(extra, external(args))
    check_pins(extra)
    run = frozen.read_object(args.flow / "run.json")
    p = run["protocol"]
    require(
        run["schema"] == "nexa-synthetic-flow-analyze-v1"
        and run["state"] == "complete"
        and run["scope"] == "synthetic_pairs_only"
        and run["actions_measured"] is False
        and run["production_authorized_by_report"] is False
        and run["service_latency_measured"] is False
        and run["cases_sha256"] == CASES
        and run["protocol_sha256"] == fingerprint(p)
        and all(
            s["git"] == ORIGIN and s["dirty"] is False
            for s in (run["source"], p["source"])
        )
        and p["clock"] == "paced"
        and p["includes_followups"] is False
        and p["timing_scope"] == "synthetic_source_enqueue_only"
        and p["pipeline_wall_bound"] == "aggregate_only"
        and p["service_latency_measured"] is False,
        "wrong_paced_flow",
    )
    # Historical acquisition and the current Brain legitimately have different
    # commits. The cache adapter and the geometry evaluators must still agree.
    current = pairs.source()
    require(
        all(
            p["source"]["runners"][file] == sha
            for file, sha in current["runners"].items()
            if file in ADAPTERS or file.startswith("tests-v2/voice_lab/flow_pairs")
        ),
        "changed_capture_evaluator",
    )
    config = SimpleNamespace(
        tune=args.tune,
        guard=args.guard,
        bank=(args.bank, BANK),
        cache=(args.cache, CACHE),
        **{
            k: (getattr(args, k)[0], p[k]["capture_sha256"], p[k]["sidecar_sha256"])
            for k in METHODS
        },
    )
    streams, zones, pins, core = pairs.load(config, current)
    frozen.merge_pins(pins, extra.items())
    cases = flow.evaluate(streams, zones)
    require(
        core["clock"] == "paced"
        and all(same(v, p[k]) for k, v in core.items())
        and same(cases, list(proof.lines(args.flow / "cases.jsonl")))
        and same(
            run["result"],
            dict(
                overall=flow.summarize(cases),
                by_gap={
                    str(g): flow.summarize([r for r in cases if r["gap_frames"] == g])
                    for g in bank.GAPS
                },
            ),
        ),
        "different_paced_trace",
    )
    return streams, zones, pins, cases, p


def metadata(meta, count, capture):
    # frozen.metadata() requires the accelerated study's Git. Never substitute
    # that identity, even temporarily, for the one recorded by recognize.py.
    packages = meta["packages"]
    require(
        set(meta) == frozen.META
        and meta["git"] == ORIGIN
        and meta["runner"] == RUNNER == exp.digest(exp.LAB / "recognize.py")
        and meta["manifest"] == pairs.MANIFEST
        and meta["capture"] == capture
        and meta["mode"] == "frozen"
        and meta["device"] == "cuda"
        and same(meta["options"], frozen.OPTIONS)
        and same(meta["rows"], count)
        and timing(meta["load_ms"])
        and timing(meta["rss_sample_max_mib"])
        and (meta["gpu_sample_max_mib"] is None or timing(meta["gpu_sample_max_mib"]))
        and set(packages) == frozen.PACKAGES
        and all(
            re.fullmatch(r"[0-9][A-Za-z0-9.!_+-]{0,63}", x) for x in packages.values()
        ),
        "wrong_neutral_read",
    )
    return packages


def positions(cases, sources, name, words):
    # Keep lexical evidence separate from Rust inputs and receipt scoring.
    for case in cases:
        view = case["methods"][name]
        yield (
            case["gap_frames"],
            {
                pos: lexical.position(
                    sources[case["sources"][i]],
                    view["positions"][pos],
                    [
                        words[case["id"], j]
                        for j, c in enumerate(view["clips"])
                        if c["overlap"][i]
                    ],
                )
                for i, pos in enumerate(flow.POSITIONS)
            },
        )


def summarize(scores, gap=None):
    groups = {p: (p,) for p in flow.POSITIONS} | {"total": flow.POSITIONS}
    return {
        name: {
            k: lexical.group(
                [r[p] for g, r in rows if gap is None or g == gap for p in keys]
            )
            for k, keys in groups.items()
        }
        for name, rows in scores.items()
    }


def load(args):
    streams, zones, pins, cases, p = recover(args)
    sources, registered = bank.sources(args.tune, args.guard)
    require(same(registered, p["bank"]["inputs"]), "different_source_banks")
    # Recheck both original source banks at publication, not only the joined WAVs.
    for root in (args.tune, args.guard):
        frozen.merge_pins(
            pins,
            [
                (root / "manifest.jsonl", registered[root.name]["manifest_sha256"]),
                *(
                    (root / (key + ".wav"), row["sha256"])
                    for key, row in sources.items()
                    if row["split"] == root.name
                ),
            ],
        )
    manifest = recognize.indexed(args.bank / "manifest.jsonl")
    methods, scores, bindings = {}, {}, {}
    versions = None
    for name in METHODS:
        _, path, sha, meta_sha = getattr(args, name)
        rows = frozen.read_slots(Path(path))
        meta = frozen.read_object(Path(path).with_suffix(".meta.json"))
        capture = p[name]["capture_sha256"]
        packages = metadata(meta, len(rows), capture)
        require(versions is None or versions == packages, "different_packages")
        versions = packages
        exp.verify_crops(args.bank, manifest, streams[name], rows)
        words = {key: measure.words(r["reads"][0]["text"]) for key, r in rows.items()}
        bindings[name] = dict(
            capture_sha256=capture,
            sidecar_sha256=p[name]["sidecar_sha256"],
            reads_sha256=sha,
            meta_sha256=meta_sha,
            slots=len(rows),
        )
        decisions = proof.bind(name, streams[name], rows, words, bindings[name])
        measure.command_tail(streams[name], decisions, None)
        methods[name] = streams[name], decisions
        scores[name] = list(positions(cases, sources, name, words))
    check_pins(pins)
    protocol = dict(
        source_git=ORIGIN,
        runner_sha256=RUNNER,
        flow=p,
        flow_run_sha256=FLOW,
        flow_cases_sha256=CASES,
        methods=bindings,
        packages=versions,
        options=frozen.OPTIONS,
        weights_verified_by_postanalysis=False,
        loaded_worker_verified_by_postanalysis=False,
    )
    lexical_report = dict(
        overall=summarize(scores),
        by_gap={str(g): summarize(scores, g) for g in bank.GAPS},
    )
    return zones, methods, pins, protocol, lexical_report
