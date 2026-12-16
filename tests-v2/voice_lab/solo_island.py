"""Run or audit SI1 on authenticated synthetic banks with an unchanged decoder."""

from __future__ import annotations

import json
import os
import shutil
import sys
import tempfile
import wave
from pathlib import Path
from types import SimpleNamespace

import experiment as exp
import island_reads_inputs as frozen
import nbest
import phase_repeat_inputs as strict
import rebind_reads as binder
import speech_islands_stream as online
from corpus import FRAME
from experiment import Invalid, require

PLAN = "b3b3e2cfd56407b285593212ae6fd75214efb865"
TURBO = {
    "files": 5,
    "sha256": "7a2d0810311d16a0a3ccb06a42f2f034bbb6afe64d6aae2ec8aafe19a28044cf",
}
RUNNERS = {
    nbest.WORKER: "ee713963ff591c8045cc2bcaf015b442a67085c8f2bb4954516eb1520ab2024d",
    "tests-v2/voice_lab/recognize.py": "433bd632c39d80255dbe9bc15746db165bdadb87cbe21a3461512fc6bbfaf89a",
}
FILES = ("segments.jsonl", "reads.jsonl", "reads.meta.json")


def encoded(value):
    return (
        json.dumps(value, sort_keys=True, allow_nan=False, separators=(",", ":")) + "\n"
    ).encode()


def source():
    src = exp.source()
    for name, pin in RUNNERS.items():
        require(src["runners"].get(name) == pin, "si1_runner")
    for filename in (
        "solo_island.py",
        "solo_island_score.py",
        "solo_island_inputs.py",
        "speech_islands.py",
        "speech_islands_stream.py",
        "causal_cover_cache.py",
        "SOLO_ISLAND.md",
        "SOLO_ISLAND_INPUTS.md",
        "SOLO_ISLAND_SCORE.md",
    ):
        src["runners"]["tests-v2/voice_lab/" + filename] = exp.digest(
            exp.LAB / filename
        )
    return src


def weights(root):
    spec = SimpleNamespace(assets=root / "assets", mode="frozen", engine="turbo")
    files = exp.artifact_files(spec, {})
    require(all(p.resolve() == p for p in files.values()), "si1_model_path")
    stamps = exp.stamps(files)
    require(
        exp.fingerprint(files) == {nbest.MODEL: TURBO} and exp.stamps(files) == stamps,
        "si1_weights",
    )
    return stamps


def segments(cases, decisions):
    require(list(cases) == list(decisions), "si1_decision_keys")
    for key, case in cases.items():
        previous = 0
        clips = []
        for d in decisions[key]:
            c = d.cut
            require(
                all(
                    type(t) is int
                    for t in (c.start, c.end, c.onset, c.decided, c.quiet_before)
                ),
                "si1_interval",
            )
            start, end = c.start * FRAME, c.end * FRAME
            require(
                previous <= start < end <= c.decided * FRAME <= case["samples"]
                and end - start <= online.MAX_LENGTH * FRAME
                and c.start <= c.onset < c.end,
                "si1_interval",
            )
            previous = end
            clips.append({"start": start, "end": end})
        yield {"id": key, "sha256": case["sha256"], "clips": clips}


def invoke(bank, directory, root):
    require(os.environ.get("CUDA_VISIBLE_DEVICES") == "0", "si1_gpu")
    env = dict(
        os.environ,
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
        PYTHONPATH=str(exp.ROOT / "workers/nexa-ml/src"),
    )
    argv = [
        sys.executable,
        "-B",
        str(exp.LAB / "recognize.py"),
        str(bank),
        str(root / "assets"),
        str(directory / "reads.jsonl"),
        "--capture",
        str(directory / "segments.jsonl"),
        "--frozen",
        "--engine",
        "turbo",
        "--precision",
        "float16",
        "--beam",
        "5",
        "--device",
        "cuda",
        "--cpu-threads",
        "2",
    ]
    require(exp.invoke(argv, env) == 0, "si1_recognize")


def verified_reads(directory, bank, cases, views, split, source_id, packages):
    rows = frozen.read_slots(directory / "reads.jsonl")
    info = frozen.read_object(directory / "reads.meta.json")
    require(
        isinstance(info, dict)
        and set(info) == frozen.META
        and info["git"] == source_id
        and info["runner"] == RUNNERS["tests-v2/voice_lab/recognize.py"]
        and info["capture"] == exp.digest(directory / "segments.jsonl")
        and info["manifest"] == binder.BANKS[split]
        and info["device"] == "cuda"
        and info["mode"] == "frozen"
        and binder.same(info["options"], frozen.OPTIONS)
        and binder.same(info["packages"], packages)
        and type(info["rows"]) is int
        and info["rows"] == len(rows)
        and binder.timing(info["load_ms"])
        and binder.timing(info["rss_sample_max_mib"])
        and (
            info["gpu_sample_max_mib"] is None
            or binder.timing(info["gpu_sample_max_mib"])
        ),
        "si1_metadata",
    )
    exp.verify_crops(bank, cases, {v["id"]: v for v in views}, rows)
    return rows, info


def inventory(directory):
    require({p.name for p in directory.iterdir()} == set(FILES), "si1_unexpected_file")
    pins = {}
    for name in FILES:
        p = directory / name
        require(
            p.resolve() == p and p.is_file() and p.stat().st_nlink == 1, "si1_artifact"
        )
        pins[name] = exp.digest(p)
    return pins


def evaluate(root, split, directory, source_id, previous):
    import solo_island_inputs as inputs
    import solo_island_score as score

    bank = root / split
    cases, runs, decisions = inputs.load(root, split)
    views = list(segments(cases, decisions))
    data = b"".join(map(encoded, views))
    cap = directory / "segments.jsonl"
    if previous is None:
        directory.mkdir()
        with cap.open("xb") as f:
            f.write(data)
        invoke(bank, directory, root)
    pins = inventory(directory)
    if previous is not None:
        require(previous["pins"] == pins, "si1_evidence")
    require(cap.read_bytes() == data, "si1_regeneration")
    versions = runs["cur"].link["decoder_packages"]
    require(
        binder.same(versions, runs["h90"].link["decoder_packages"]), "si1_baselines"
    )
    rows, meta = verified_reads(
        directory, bank, cases, views, split, source_id, versions
    )
    result = score.summarize(cases, runs, decisions, rows)
    require(
        inventory(directory) == pins
        and exp.digest(bank / "manifest.jsonl") == binder.BANKS[split],
        "si1_changed",
    )
    return dict(pins=pins, meta=meta, scores=result)


def run(root, output, expected):
    require(
        root.is_absolute()
        and root == exp.outside(root)
        and root.is_dir()
        and output.is_absolute()
        and output == exp.outside(output)
        and output.parent == root
        and output.name.startswith("si1-"),
        "si1_location",
    )
    report = output / "report.json"
    prior = None
    if expected is not None:
        require(
            report.resolve() == report
            and report.is_file()
            and report.stat().st_nlink == 1
            and exp.digest(report) == expected,
            "si1_report",
        )
        prior = strict.parse(report.read_text(encoding="utf8"))
        require(
            {p.name for p in output.iterdir()} == set(nbest.SPLITS) | {"report.json"},
            "si1_inventory",
        )
    else:
        require(not output.exists(), "si1_destination")
    src = source()
    model = weights(root) if prior is None else None
    work = Path(tempfile.mkdtemp(prefix=".si1-", dir=root)) if prior is None else output
    try:
        groups = {}
        for split in nbest.SPLITS:
            groups[split] = evaluate(
                root,
                split,
                work / split,
                src["git"],
                None if prior is None else prior["groups"][split],
            )
            print("checked", split, groups[split]["meta"]["rows"], flush=True)
        result = dict(
            schema="nexa-synthetic-si1-v1",
            source=src,
            protocol=PLAN,
            rule=online.RULE,
            groups=groups,
            model=TURBO,
            synthetic_only=True,
            production_authorized_by_report=False,
        )
        require(source() == src, "si1_source_changed")
        if prior is None:
            require(weights(root) == model, "si1_model_changed")
            with (work / "report.json").open("xb") as f:
                f.write(encoded(result))
            require(not output.exists(), "si1_destination")
            work.rename(output)
            work = None
        else:
            require(
                encoded(result) == report.read_bytes()
                and exp.digest(report) == expected,
                "si1_regression",
            )
        print(exp.digest(report))
    finally:
        if prior is None and work is not None and work.exists():
            shutil.rmtree(work)


def main(argv=None):
    os.umask(0o077)
    parser = exp.Parser(description=__doc__, allow_abbrev=False)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--verify", metavar="SHA256")
    args = parser.parse_args(argv)
    try:
        run(args.root, args.output, args.verify)
    except Invalid as exc:
        # Deliberately avoid printing free-form data from nested readers.
        known = (
            "si1_runner",
            "si1_model_path",
            "si1_weights",
            "si1_decision_keys",
            "si1_interval",
            "si1_gpu",
            "si1_recognize",
            "si1_metadata",
            "si1_unexpected_file",
            "si1_artifact",
            "si1_evidence",
            "si1_regeneration",
            "si1_baselines",
            "si1_changed",
            "si1_location",
            "si1_report",
            "si1_inventory",
            "si1_destination",
            "si1_source_changed",
            "si1_model_changed",
            "si1_regression",
            "frozen_clip_order",
            "frozen_crop_mismatch",
            "frozen_pcm_mismatch",
        )
        reason = next((k for k in known if exc.args == (k,)), "invalid_input")
        print("SI1 rechazado", reason, file=sys.stderr)
        return 2
    except (
        ValueError,
        RuntimeError,
        AttributeError,
        TypeError,
        OSError,
        EOFError,
        IndexError,
        KeyError,
        OverflowError,
        ImportError,
        wave.Error,
    ):
        print("SI1 rechazado", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
