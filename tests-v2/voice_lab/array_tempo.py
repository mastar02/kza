"""PR5-A. Measure CPU tempo views once and verify their four-room replay offline."""

from __future__ import annotations

import hashlib
import json
import os
import re
import struct
import subprocess
import sys
import tempfile
from collections import Counter, defaultdict
from pathlib import Path

import array_lab as lab
import array_onnx as engine
import experiment as exp
from array_delay_native import records, unique
from array_validation_plan import ORT, VAD
from experiment import require
from rebind_reads import THRESHOLD

PROTOCOL = "1eb6c4ea16cb0c45bca9302c2d44483e705b05f9"
PROFILES = ("clear", "gain", "tie", "quiet")
EXTRA = struct.unpack("<f", struct.pack("<f", 0.55))[0]
FILES = ("plan.json", "trace.jsonl", "links.jsonl", "proof.json")
TEST = "measured::tempo::run::synthetic_array_tempo"


def canonical(data):
    return (
        json.dumps(data, sort_keys=True, allow_nan=False, separators=(",", ":")) + "\n"
    ).encode()


def plan(cases):
    samples, trials = [], []
    for voice in range(3):
        for number in (*range(19), *range(53, 58)):
            key = f"tune-{voice}-{number:03}-0"
            row = cases[key]
            require(
                row["id"] == key
                and row["profile"] == "near"
                and row["request"] is (number < 17)
                and row["named"] is (number < 17 or number >= 56)
                and row["onset"] >= 16 * lab.FRAME
                and row["end"] + 66 * lab.FRAME <= row["samples"],
                "unexpected_tune_slot",
            )
            samples.append(
                {k: row[k] for k in ("id", "sha256", "onset", "end", "samples")}
            )
            order = sorted(range(4), key=lambda role: lab.fixed(f"{key}/{role}"))
            for name in PROFILES:
                trials.append(
                    dict(
                        sample=len(samples) - 1,
                        profile=name,
                        rotation=0,
                        order=order,
                        seed=lab.fixed(key),
                    )
                )
    return dict(
        samples=samples, trials=trials, profiles={p: lab.PROFILES[p] for p in PROFILES}
    )


def _sha(key):
    return isinstance(key, str) and engine.SHA.fullmatch(key)


def _scores(lane, count):
    require(
        type(lane) is dict
        and set(lane) == {"frames_sha256", "scores"}
        and _sha(lane["frames_sha256"])
        and type(lane["scores"]) is list
        and len(lane["scores"]) == count,
        "view_clock",
    )
    return [engine.probability(v) for v in lane["scores"]]


def _timing(scores, threshold):
    high = [v >= threshold for v in scores]
    edges = [i for i, v in enumerate(high) if v and (i == 0 or not high[i - 1])]
    return dict(first=edges[0] if edges else None, rises=len(edges), high=sum(high))


def analyze(row):
    require(
        type(row) is dict
        and set(row) == {"pcm_sha256", "primary", "tempo11", "tempo12", "vad", "extra"}
        and _sha(row["pcm_sha256"])
        and type(row["vad"]) is list
        and type(row["extra"]) is list
        and 0 < len(row["vad"]) == len(row["extra"]),
        "trajectory",
    )
    frames = len(row["vad"])
    primary = _scores(row["primary"], frames)
    views = {r: _scores(row[f"tempo{r}"], frames * r // 10) for r in (11, 12)}
    extra = [engine.probability(v) for v in row["extra"]]
    for n, bits in enumerate(row["extra"]):
        peak = max(
            0.0,
            *(
                v
                for r, lane in views.items()
                for v in lane[n * r // 10 : (n + 1) * r // 10]
            ),
        )
        require(struct.pack("<I", bits) == struct.pack("<f", peak), "wrong_tempo_peak")
    return dict(
        frames=frames,
        vad_high=sum(engine.probability(x) >= 0.5 for x in row["vad"]),
        primary=_timing(primary, THRESHOLD),
        extra=_timing(extra, EXTRA),
        tempo11=_timing(views[11], EXTRA),
        tempo12=_timing(views[12], EXTRA),
    )


def _category(p, x):
    return ("both" if x else "primary_only") if p else ("tempo_only" if x else "none")


def summarize(grid, traces, links):
    # Insertion order is part of the cache contract. The same mixture in
    # several rooms (especially tie) still contributes once per room.
    used = {}
    aliases = {}
    groups = defaultdict(Counter)
    frames = 0
    for i, (t, link) in enumerate(zip(grid["trials"], links, strict=True)):
        require(
            type(link) is dict
            and set(link) == {"index", "pcm_sha256"}
            and type(link["index"]) is int
            and link["index"] == i
            and type(link["pcm_sha256"]) is list
            and len(link["pcm_sha256"]) == 4,
            "link",
        )
        sample = grid["samples"][t["sample"]]
        n = sample["samples"] // lab.FRAME
        label = "request" if int(sample["id"].split("-")[2]) < 17 else "control"
        group = groups[t["profile"] + "_" + label]
        group["scenes"] += 1
        primaries = extras = 0
        for role, key in enumerate(link["pcm_sha256"]):
            require(
                _sha(key) and key in traces and traces[key]["frames"] == n,
                "unknown_trace",
            )
            identity = engine.identity(t, role, n)
            require(aliases.setdefault(identity, key) == key, "different_mix")
            used[key] = None
            frames += n
            p = traces[key]["primary"]["first"]
            x = traces[key]["extra"]["first"]
            group["channels"] += 1
            group["channel_" + _category(p is not None, x is not None)] += 1
            if p is not None and x is not None:
                group[
                    "primary_first"
                    if p < x
                    else "tempo_first"
                    if x < p
                    else "same_frame"
                ] += 1
            primaries += int(p is not None)
            extras += int(x is not None)
        group["scene_" + _category(primaries, extras)] += 1
        group["multi_tempo_no_primary"] += int(primaries == 0 and extras > 1)
    require(list(used) == list(traces), "unused_or_reordered_trace")
    for counts in groups.values():
        for group in ("scene", "channel"):
            for label in ("primary_only", "tempo_only", "none", "both"):
                counts.setdefault(f"{group}_{label}", 0)
        for label in ("primary_first", "tempo_first", "same_frame"):
            counts.setdefault(label, 0)
    return dict(
        groups=dict(groups),
        frames=frames,
        distinct=len(used),
        scenes=len(grid["trials"]),
    )


def _source():
    # Elections can move after measurement. The inference adapters, mixer,
    # cache and analysis code must remain byte-identical to reuse the rows.
    head = exp.source()["git"]
    crate = lab.RUST.parents[1]
    runner = lab.RUST.with_suffix("") / "measured"
    files = [
        lab.RUST,
        runner.with_suffix(".rs"),
        runner / "tempo.rs",
        runner / "tempo/run.rs",
        exp.ROOT / "Cargo.lock",
        exp.ROOT / "Cargo.toml",
        crate / "Cargo.toml",
        *(
            crate / "src" / name
            for name in (
                "wake_bank.rs",
                "traits.rs",
                "dsp.rs",
                "hw/onnx/mod.rs",
                "hw/onnx/wake.rs",
                "hw/onnx/wake/private.rs",
            )
        ),
        *(
            exp.LAB / name
            for name in (
                "array_tempo.py",
                "array_lab.py",
                "array_onnx.py",
                "array_delay_native.py",
                "array_validation_plan.py",
                "experiment.py",
                "corpus.py",
                "rebind_reads.py",
                "initial_ctc.py",
                "ctc_crops.py",
            )
        ),
    ]
    return dict(
        git=head,
        files={p.relative_to(exp.ROOT).as_posix(): exp.digest(p) for p in files},
    )


def _paths(root, out):
    require(
        root.is_absolute()
        and root == exp.outside(root)
        and root.is_dir()
        and out.parent == root
        and re.fullmatch("rc[0-9]+pr5[a-z0-9-]+", out.name)
        and exp.outside(out) == out,
        "location",
    )


def _environment(root):
    cases, bank, pins = engine.verify(
        root / "tune",
        root / "assets/models",
        root / "assets/lib/libonnxruntime.so",
        VAD,
        ORT,
    )
    return plan(cases), bank, pins, _source()


def _regular(path):
    require(
        path.is_file()
        and not path.is_symlink()
        and path.stat().st_nlink == 1
        and path.stat().st_mode & 0o777 == 0o600,
        "unsafe_artifact",
    )
    return path


def _inventory(out, sealed):
    require(
        out.is_dir()
        and not out.is_symlink()
        and out.stat().st_mode & 0o777 == 0o700
        and {p.name for p in out.iterdir()}
        == set(FILES) | ({"run.json"} if sealed else set()),
        "inventory",
    )
    return {f: exp.digest(_regular(out / f)) for f in FILES}


def _launch(root, out, proof, files=None):
    cmd = lab.CARGO.copy()
    i = cmd.index("--test")
    cmd[i:i] = ["--features", "voice-lab" if files else "hardware,voice-lab"]
    cmd[cmd.index("synthetic_array_election")] = TEST
    env = exp.environment()
    env.update(
        NEXA_TEMPO_ROOT=str(root),
        NEXA_TEMPO_OUT=str(out),
        NEXA_TEMPO_PROOF_DIR=str(proof),
        NEXA_TEMPO_PLAN_SHA256=files["plan.json"]
        if files
        else exp.digest(out / "plan.json"),
        NEXA_TEMPO_MODE="replay" if files else "measure",
    )
    if files:
        env.update(
            NEXA_TEMPO_TRACE_SHA256=files["trace.jsonl"],
            NEXA_TEMPO_LINKS_SHA256=files["links.jsonl"],
        )
    else:
        env["ORT_DYLIB_PATH"] = str(root / "assets/lib/libonnxruntime.so")
    require(exp.invoke(cmd, env) == 0, "native_failed")
    return exp.digest(_regular(proof / "proof.json"))


def _inspect(out, state, sealed):
    grid, bank, pins, source = state
    files = _inventory(out, sealed)
    require((out / "plan.json").read_bytes() == canonical(grid), "plan_changed")
    traces = {}
    for row in records(out / "trace.jsonl"):
        scores = analyze(row)
        key = row["pcm_sha256"]
        require(key not in traces, "duplicate_trace")
        traces[key] = scores
    links = list(records(out / "links.jsonl"))
    metrics = summarize(grid, traces, links)
    proof = dict(
        plan_sha256=files["plan.json"],
        links_sha256=files["links.jsonl"],
        trace_sha256=files["trace.jsonl"],
        **{k: metrics[k] for k in ("frames", "distinct", "scenes")},
    )
    require(
        (out / "proof.json").read_bytes() == canonical(proof), "incomplete_consumption"
    )
    require(files == _inventory(out, sealed), "input_changed")
    report = dict(
        schema="nexa-synthetic-array-tempo-v1",
        preregistration=PROTOCOL,
        source=source,
        files=files,
        bank=bank,
        models=pins,
        summary=metrics,
        provider="cpu",
        verifier="empty_text",
        primary_f32=THRESHOLD,
        extra_f32=EXTRA,
        frame_ms=80,
        asr_measured=False,
        actions_measured=False,
        rollout_eligible=False,
    )
    return grid, traces, links, report


def _write(path, value):
    with path.open("xb") as artifact:
        os.fchmod(artifact.fileno(), 0o600)
        artifact.write(canonical(value))


def run(root: Path, out: Path):
    _paths(root, out)
    require(not out.exists() and not out.is_symlink(), "new_output_required")
    state = _environment(root)
    out.mkdir(mode=0o700)
    _write(out / "plan.json", state[0])
    _launch(root, out, out)
    *_, report = _inspect(out, state, False)
    require(state == _environment(root), "environment_changed")
    _write(out / "run.json", report)
    return exp.digest(_regular(out / "run.json"))


def load_verified(root: Path, out: Path, seal: str):
    """Return plan, score timings by PCM, ordered links and sealed report. No inference."""
    _paths(root, out)
    require(_sha(seal) and exp.digest(_regular(out / "run.json")) == seal, "seal")
    stored = json.loads((out / "run.json").read_bytes(), object_pairs_hook=unique)
    state = _environment(root)
    original = stored["source"]["git"]
    require(
        type(original) is str and re.fullmatch("[0-9a-f]{40}", original), "producer_git"
    )
    producer = (*state[:-1], state[-1] | {"git": original})
    grid, traces, links, report = _inspect(out, producer, True)
    require(
        hashlib.sha256(canonical(report)).hexdigest() == seal
        and exp.digest(out / "run.json") == seal,
        "stale_run",
    )
    return grid, traces, links, report


def replay(root: Path, out: Path, seal: str):
    *_, report = load_verified(root, out, seal)
    files = report["files"]
    with tempfile.TemporaryDirectory(prefix="pr5-check-", dir=root) as tmp:
        require(
            _launch(root, out, Path(tmp), files) == files["proof.json"],
            "replay_changed",
        )
    load_verified(root, out, seal)


def main(argv=None):
    parser = exp.Parser(description=__doc__, allow_abbrev=False)
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--verify", metavar="SHA256")
    mode.add_argument("--replay", metavar="SHA256")
    args = parser.parse_args(argv)
    try:
        if args.replay is not None:
            replay(args.root, args.out, args.replay)
        elif args.verify is not None:
            load_verified(args.root, args.out, args.verify)
        else:
            print(run(args.root, args.out))
    except (
        exp.Invalid,
        OSError,
        ValueError,
        KeyError,
        TypeError,
        subprocess.SubprocessError,
    ):
        print("PR5-A: invalid inputs or incomplete run", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
