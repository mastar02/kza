"""Verificación CTC local del nombre inicial en WAV sintéticos íntegros."""

from __future__ import annotations

import hashlib
import io
import json
import math
import os
import platform
import resource
import signal
import time
import wave
from collections import defaultdict
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import experiment
import measure
from experiment import Invalid, require

BANKS = {
    "tune": "c315012268bfa3b014e7b42d47a7cb5fdcb8eb1d76ed1c1765dd8e04694778da",
    "guard": "c1b3df9278ca225cbcd10097857fd03c091d2142f2427bb300ac518f861dbf07",
}
PINS = {
    "char": {
        "model_int8.onnx": "1eb8a34dd7373b48b57c924db5c5a54c3bbf58f5cc8e9cf2631820e01e393244",
        "vocab.json": "f73651195659898d08dbeda085d13b249701b83a6731a96213597457cf6cf53f",
    },
    "ipa": {
        "model_quantized.onnx": "4a37c09cf848075f9d35e7b9e28418615a1514066009000b5bca9e338313c7bf",
        "vocab.json": "d732ab2456c0c017930001dc9af0b41b3b93d25b2eb9740bf9d925508d7d87d0",
    },
}
GRID = (
    1e-8,
    1e-6,
    1e-5,
    1e-4,
    1e-3,
    0.005,
    0.01,
    0.025,
    0.05,
    0.1,
    0.2,
    0.3,
    0.4,
    0.5,
    0.6,
    0.7,
    0.8,
    0.9,
    0.95,
    0.99,
)
DECOYS = ("alexa", "nexo", "nexus", "nexas", "next", "neza", "anexa")
OTHER = ("negation_before_name", "later_mention", "other")
BLANK = 0
ACCEPT = -1


class Prefix:
    """DFA for initial Nexa. No restarts, token dropping or search inside speech."""

    def __init__(self, kind, vocab):
        require(vocab.get("<pad>") == BLANK and kind in PINS, "invalid_tokens")
        self.edges = defaultdict(dict)
        self.end = None

        def edge(src, letters, dst):
            for letter in letters:
                self.edges[src][vocab[letter]] = dst

        edge(0, "n", 1)
        if kind == "char":
            edge(0, "|", 0)
            edge(1, "eé", 2)
            edge(2, "x", 4)
            edge(2, "ck", 3)
            edge(3, "s", 4)
            edge(4, "aá", 5)
            edge(5, "|", ACCEPT)
            self.end = 5  # Exact word ending at the end of the WAV also counts.
        else:
            # The IPA vocabulary has no word boundary.
            edge(1, "eɛ", 2)
            edge(2, "kɡɣ", 3)
            edge(3, "sz", 4)
            edge(4, "aɑɐ", ACCEPT)
        self.columns = sorted({BLANK, *(k for d in self.edges.values() for k in d)})

    def greedy(self, path):
        state, last = 0, BLANK
        for token in path:
            if token != BLANK and token != last:
                state = self.edges[state].get(token)
                if state is None or state == ACCEPT:
                    return state == ACCEPT
            last = token
        return state == self.end

    def posterior(self, frames):
        """Sum probability of all first matches under the CTC collapse rule.

        Unrelated tokens remove paths. Never renormalize the selected columns.
        An accepted prefix has arbitrary continuations of total probability one.
        """
        pending = {(0, BLANK): 1.0}
        accepted = 0.0
        for frame in frames:
            following = defaultdict(float)
            for (state, last), mass in pending.items():
                following[state, BLANK] += mass * frame.get(BLANK, 0)
                if last != BLANK:
                    following[state, last] += mass * frame.get(last, 0)
                for token, dst in self.edges[state].items():
                    if token == last:
                        continue
                    step = mass * frame.get(token, 0)
                    if dst == ACCEPT:
                        accepted += step
                    else:
                        following[dst, token] += step
            pending = {k: v for k, v in following.items() if v > 0}
            if not pending:
                break
        score = accepted + sum(p for (s, _), p in pending.items() if s == self.end)
        require(0 <= score <= 1 + 1e-9, "invalid_posterior")
        return min(score, 1.0)


def checked_bytes(path, sha):
    require(path.resolve() == path and path.is_file(), "invalid_file")
    raw = path.read_bytes()
    require(hashlib.sha256(raw).hexdigest() == sha, "hash_mismatch")
    return raw


def read_pcm(path, sha):
    with wave.open(io.BytesIO(checked_bytes(path, sha)), "rb") as f:
        require(
            (f.getframerate(), f.getsampwidth(), f.getnchannels()) == (16000, 2, 1),
            "invalid_format",
        )
        pcm = f.readframes(f.getnframes())
        require(len(pcm) == 2 * f.getnframes() >= 800, "invalid_length")
        return pcm


def steps(samples):
    # Both pinned encoders have stride 320 and receptive field 400.
    return (samples - 400) // 320 + 1


class Engine:
    def __init__(self, kind, paths, threads, run):
        weights, tokens = PINS[kind]
        vocab = json.loads(checked_bytes(paths[tokens], PINS[kind][tokens]))
        self.width = {"char": 41, "ipa": 392}[kind]
        require(set(vocab.values()) == set(range(self.width)), "invalid_vocab")
        self.prefix = Prefix(kind, vocab)
        model = checked_bytes(paths[weights], PINS[kind][weights])

        import numpy as np
        import onnxruntime as ort

        self.np = np
        ort.disable_telemetry_events()
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = threads
        opts.inter_op_num_threads = 1
        opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        opts.log_severity_level = 4
        self.session = ort.InferenceSession(
            model, sess_options=opts, providers=["CPUExecutionProvider"]
        )
        inputs, outputs = self.session.get_inputs(), self.session.get_outputs()
        require(
            self.session.get_providers() == ["CPUExecutionProvider"]
            and len(inputs) == len(outputs) == 1
            and inputs[0].name == "input_values"
            and len(inputs[0].shape) == 2
            and outputs[0].name == "logits"
            and len(outputs[0].shape) == 3
            and outputs[0].shape[-1] == self.width
            and inputs[0].type == outputs[0].type == "tensor(float)",
            "invalid_model_api",
        )
        run["runtime"] = {
            "numpy": np.__version__,
            "onnxruntime": ort.__version__,
            "provider": "CPUExecutionProvider",
            "threads": threads,
            "python": platform.python_version(),
            "arch": platform.machine(),
        }

    def __call__(self, pcm):
        np = self.np
        x = np.frombuffer(pcm, dtype="<i2").astype(np.float32) / 32768.0
        x = (x - x.mean()) / np.sqrt(x.var() + np.float32(1e-7))
        (logits,) = self.session.run(["logits"], {"input_values": x[None, :]})
        require(
            logits.shape == (1, steps(len(x)), self.width)
            and np.isfinite(logits).all(),
            "invalid_logits",
        )
        y = logits[0].astype(np.float64)
        path = y.argmax(axis=1)
        y -= y.max(axis=1, keepdims=True)
        np.exp(y, out=y)
        y /= y.sum(axis=1, keepdims=True)
        cols = self.prefix.columns
        frames = (dict(zip(cols, row, strict=True)) for row in y[:, cols].tolist())
        return self.prefix.posterior(frames), self.prefix.greedy(path.tolist())


def group(text):
    tokens = measure.words(text)
    if "nexa" in tokens:
        leading = tokens[: tokens.index("nexa")]
        return "negation_before_name" if "no" in leading else "later_mention"
    if tokens and tokens[0] in DECOYS:
        return tokens[0]
    return "other"


@dataclass(frozen=True)
class Trial:
    split: str
    named: bool
    request: bool
    control: str | None
    profile: str
    score: float
    greedy: bool


def counts(rows, decision):
    def rate(subset):
        return measure.rate(sum(decision(r) for r in subset), len(subset))

    return {
        "name_recall": rate([r for r in rows if r.named]),
        "request_recall": rate([r for r in rows if r.request]),
        "named_controls": rate([r for r in rows if r.named and not r.request]),
        "false_initial_name": rate([r for r in rows if not r.named]),
    }


def metrics(rows, decision):
    return {
        **counts(rows, decision),
        "false_by_group": {
            name: counts([r for r in rows if r.control == name], decision)[
                "false_initial_name"
            ]
            for name in (*DECOYS, *OTHER)
        },
        "by_profile": {
            p: counts([r for r in rows if r.profile == p], decision)
            for p in sorted({r.profile for r in rows})
        },
    }


def tune(rows):
    require(rows and all(r.split == "tune" for r in rows), "not_tune")
    grid = []
    for cutoff in GRID:
        named = sum(r.named and r.score >= cutoff for r in rows)
        false = sum(not r.named and r.score >= cutoff for r in rows)
        grid.append({"cutoff": cutoff, "named_hits": named, "false_hits": false})
    eligible = [r for r in grid if r["named_hits"]]
    best = min(
        eligible,
        key=lambda r: (r["false_hits"], -r["named_hits"], -r["cutoff"]),
        default=None,
    )
    return {"sweep": grid, "selected": best}


def score_bank(path, cases, engine):
    elapsed = []
    rows = []
    samples = 0
    cpu = time.process_time()
    for key, case in sorted(cases.items()):
        pcm = read_pcm(path / (key + ".wav"), case["sha256"])
        samples += len(pcm) // 2
        start = time.perf_counter()
        score, greedy = engine(pcm)
        elapsed.append(1000 * (time.perf_counter() - start))
        require(
            math.isfinite(score) and 0 <= score <= 1 and type(greedy) is bool,
            "invalid_result",
        )
        control = None if case["named"] else group(case["text"])
        rows.append(
            Trial(
                case["split"],
                case["named"],
                case["request"],
                control,
                case["profile"],
                score,
                greedy,
            )
        )
    return rows, {
        "inference_ms": measure.percentiles(elapsed),
        "sum_inference_ms": round(sum(elapsed), 2),
        "audio_ms": round(samples / 16, 2),
        "rtf": round(16 * sum(elapsed) / samples, 5),
        "cpu_seconds_including_io": round(time.process_time() - cpu, 3),
    }


def validate(root, split):
    require(split in BANKS, "unknown_bank")
    path = root / split
    manifest = path / "manifest.jsonl"
    require(
        manifest.resolve() == manifest and experiment.digest(manifest) == BANKS[split],
        "unknown_manifest",
    )
    cases, info = experiment.validate_bank(path)
    require(
        info["split"] == split and info["manifest_sha256"] == BANKS[split], "wrong_bank"
    )
    return cases, info


def source():
    info = experiment.source()
    info["runners"]["tests-v2/voice_lab/initial_ctc.py"] = experiment.digest(
        Path(__file__)
    )
    return info


def run_check(args, run):
    root = experiment.outside(args.banks)
    assets = experiment.outside(args.assets)
    run.update(
        source=source(), model=args.model, artifacts=PINS[args.model], stage="bank"
    )
    banks = {s: validate(root, s) for s in BANKS}
    run["banks"] = {s: b[1] for s, b in banks.items()}
    paths = {name: assets / args.model / name for name in PINS[args.model]}
    snapshot = experiment.stamps(paths)
    run["stage"] = "model"
    start = time.perf_counter()
    engine = Engine(args.model, paths, args.threads, run)
    run["load_ms"] = round(1000 * (time.perf_counter() - start), 2)
    results = {}
    for split in ("tune", "guard"):
        run["stage"] = split
        rows, timing = score_bank(root / split, banks[split][0], engine)
        if split == "tune":
            run["fit"] = tune(rows)
        selected = run["fit"]["selected"]
        results[split] = {
            **timing,
            "greedy": metrics(rows, lambda r: r.greedy),
            "posterior": metrics(rows, lambda r: r.score >= selected["cutoff"])
            if selected
            else None,
        }
    require(
        source() == run["source"]
        and experiment.stamps(paths) == snapshot
        and all(validate(root, s)[1] == run["banks"][s] for s in BANKS),
        "changed_during_run",
    )
    run["results"] = results
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    run["peak_rss_mib"] = round(
        rss / (1024**2 if platform.system() == "Darwin" else 1024), 2
    )


def main(argv=None):
    parser = experiment.Parser(description=__doc__, allow_abbrev=False)
    parser.add_argument("banks", type=Path)
    parser.add_argument("assets", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--model", choices=PINS, required=True)
    parser.add_argument("--threads", type=int, choices=(1, 2, 4), default=2)
    args = parser.parse_args(argv)
    try:
        args.output = experiment.outside(args.output)
        for model in PINS:
            require(
                not args.output.is_relative_to(experiment.outside(args.assets) / model),
                "output_in_models",
            )
        for split in BANKS:
            require(
                not args.output.is_relative_to(experiment.outside(args.banks) / split),
                "output_in_bank",
            )
        args.output.mkdir(mode=0o700)
    except (OSError, Invalid):
        parser.error("invalid_output")
    run = {
        "schema": "nexa-initial-ctc-v1",
        "started_utc": datetime.now(UTC).isoformat(),
        "stage": "setup",
        "status": "failed",
        "synthetic_only": True,
    }
    try:
        run_check(args, run)
        run.update(stage="done", status="completed")
    except Invalid as e:
        run["reason"] = str(e)
    except KeyboardInterrupt:
        run["reason"] = "interrupted"
    except Exception:
        run["reason"] = "invalid_or_unavailable_input"
    run["ended_utc"] = datetime.now(UTC).isoformat()
    with (args.output / "run.json").open("x") as f:
        json.dump(run, f, sort_keys=True, indent=2, allow_nan=False)
    print(run["status"], run["stage"], run.get("reason", ""))
    return 0 if run["status"] == "completed" else 2


if __name__ == "__main__":
    os.umask(0o077)
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    signal.signal(signal.SIGTERM, experiment.terminate)
    raise SystemExit(main())
