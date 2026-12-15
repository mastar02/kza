"""Verificación IPA del nombre en recortes sintéticos de una captura nativa v2."""

from __future__ import annotations

import hashlib
import itertools
import json
import math
import os
import signal
import struct
import time
from collections import defaultdict
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path

import experiment
import initial_ctc as ctc
import measure
import name_controls as controls
import recognize
from experiment import Invalid, require

BANKS = {
    **ctc.BANKS,
    "holdout": "ad400c763e6d2f5cc6a01317599c561d5547d952b5348172f25b8420a6cc3140",
}
# Both generations of the native v2 experiment. The older one predates settle_ms.
RUNNERS = {
    "df93a4b9e29aae41e983ec754e1ae8e9103cb57cacced5ff1806cebf127ae2d4": "5246ffaff6be0f38850de34756c5294fe3459416859af137457d9b8028c39bd5",
    "3d21a9a8848fe8baa35c47fa8c2389d9b838e585bdb46adf94dd010f53ded610": "0119c546882f7d668377618072d7021e0e014786406f66b92593e2f297995abc",
}
PINS = ctc.PINS["ipa"]
BASE = 0.025
GAPS = (0, 2, 4, 6, 8)  # Number of CTC blanks after the vowel, 20 ms per step.
VOWEL_STEPS = 5
QUIET_STEPS = 12


def first_gap(power):
    """Stop admitting *new* initial n alignments after a separated sound."""
    levels = sorted(power)
    require(bool(levels), "short_signal")
    threshold = max(
        32**2, 9 * levels[len(levels) // 10], 0.0025 * levels[9 * len(levels) // 10]
    )
    active = silent = 0
    heard = False
    for i, level in enumerate(power):
        if level > threshold:
            active += 1
            heard |= active >= 2
            silent = 0
        else:
            active = 0
            silent += 1
            if heard and silent >= QUIET_STEPS:
                return i + 1
    return len(power)


class Rivals(ctc.Prefix):
    """Disjoint rival starts, without allowing a restart inside the phrase."""

    def __init__(self, vocab):
        self.edges = defaultdict(dict)
        self.end = None

        def add(src, chars, dst):
            for c in chars:
                if c in vocab:
                    self.edges[src][vocab[c]] = dst

        add(0, "n", 1)
        add(1, "eɛ", 2)
        add(2, "kɡɣ", 3)
        add(3, "sz", 4)
        add(4, "oɔuʊt", ctc.ACCEPT)  # Nexo, Nexus, Next
        add(4, "ijɪ", 5)  # Nexia
        add(2, "szt", 5)  # Neza, Neta
        add(0, "aɑɐ", 6)
        add(6, "ln", 7)  # Alexa, Anexa
        add(7, "eɛ", 8)
        add(8, "kɡɣ", 9)
        add(9, "sz", 5)
        add(5, "aɑɐ", ctc.ACCEPT)


def endings(prefix, frames, limit):
    """First arrivals at the final vowel by frame and raw terminal token."""
    pending = {(0, ctc.BLANK): 1.0}
    for i, frame in enumerate(frames):
        accepted = defaultdict(float)
        following = defaultdict(float)
        for (state, last), mass in pending.items():
            following[state, ctc.BLANK] += mass * frame.get(ctc.BLANK, 0)
            if last != ctc.BLANK:
                following[state, last] += mass * frame.get(last, 0)
            if state == 0 and i >= limit:
                continue
            for token, dst in prefix.edges[state].items():
                if token == last:
                    continue
                step = mass * frame.get(token, 0)
                if dst == ctc.ACCEPT:
                    accepted[token] += step
                else:
                    following[dst, token] += step
        pending = {key: p for key, p in following.items() if p > 0}
        yield accepted


def vowel_soon(frames, i, token, vowels):
    """Conditional mass for s + vowel. Collapse s repeats before blank removal."""
    held, blank, vowel = 1.0, 0.0, 0.0
    for frame in frames[i + 1 : i + 1 + VOWEL_STEPS]:
        vowel += (held + blank) * sum(frame.get(v, 0) for v in vowels)
        blank = (held + blank) * frame.get(ctc.BLANK, 0)
        held *= frame.get(token, 0)
    return min(vowel, 1.0)


@dataclass(frozen=True)
class Evidence:
    base: float
    anchored: float
    rival: float
    coda: tuple[float, ...]


class Boundary(ctc.Prefix):
    """Reuse the original ONNX input, softmax and greedy decoder unchanged."""

    def __init__(self, vocab):
        super().__init__("ipa", vocab)
        self.rivals = Rivals(vocab)
        self.vowels = tuple(vocab[c] for c in "aɑɐeɛiɪoɔuʊə" if c in vocab)
        self.sibilants = tuple(vocab[c] for c in "szʃ" if c in vocab)
        self.columns = sorted(
            set(self.columns)
            .union(self.vowels, self.sibilants)
            .union(*(d.keys() for d in self.rivals.edges.values()))
        )
        self.limit = None

    def posterior(self, frames):
        frames = list(frames)
        base = super().posterior(frames)
        rival = self.rivals.posterior(frames)
        require(self.limit is not None, "missing_signal_limit")
        # Final /a/ may span several identical CTC labels. Each path contributes
        # only at its last such label before blanks and the next sibilant.
        held = {}
        anchored = 0.0
        trailing_s = {}
        masses = [0.0] * (max(GAPS) + 1)
        for t, hits in enumerate(endings(self, frames, self.limit)):
            anchored += sum(hits.values())
            for token in set(held).union(hits):
                held[token] = held.get(token, 0) * frames[t].get(token, 0) + hits.get(
                    token, 0
                )
            mass = sum(held.values())
            for gap in range(min(len(masses), len(frames) - t - 1)):
                if mass <= 0:
                    break
                i = t + gap + 1
                if i not in trailing_s:
                    trailing_s[i] = sum(
                        frames[i][token]
                        * (1 - vowel_soon(frames, i, token, self.vowels))
                        for token in self.sibilants
                        if frames[i].get(token, 0) > 0
                    )
                masses[gap] += mass * trailing_s[i]
                mass *= frames[i].get(ctc.BLANK, 0)
        coda = tuple(math.fsum(masses[: g + 1]) for g in GAPS)
        require(
            0 <= coda[-1] <= anchored + 1e-9 and 0 <= anchored <= base + 1e-9,
            "invalid_boundary_mass",
        )
        return Evidence(base, anchored, rival, coda)


class Engine:
    def __init__(self, paths, threads, run):
        self.model = ctc.Engine("ipa", paths, threads, run)
        vocab = json.loads(ctc.checked_bytes(paths["vocab.json"], PINS["vocab.json"]))
        self.model.prefix = Boundary(vocab)

    def __call__(self, pcm):
        np = self.model.np
        x = np.frombuffer(pcm, dtype="<i2")
        # Match the stride of the convolutional frontend. Never trim speech.
        power = np.square(
            x[: len(x) // 320 * 320].reshape(-1, 320), dtype=np.float64
        ).mean(axis=1)
        self.model.prefix.limit = first_gap(power.tolist())
        evidence, _ = self.model(pcm)
        return evidence


@dataclass(frozen=True)
class Rule:
    cutoff: float
    gap: int
    margin: float

    def __call__(self, e):
        rival_s = e.coda[GAPS.index(self.gap)]
        kept = e.anchored - rival_s
        return kept >= self.cutoff and kept > self.margin * (e.rival + rival_s)


def baseline(e):
    return e.base >= BASE


@dataclass(frozen=True)
class Trial:
    split: str
    request: bool
    named: bool
    group: str
    profile: str
    clips: tuple[Evidence, ...]
    cut: tuple[bool, ...]


def fit(full, native):
    """Calibrate on complete requests and first actual crops from tune only."""
    require(
        full
        and native
        and len(full) == len(native)
        and all(
            len(a.clips) == 1
            and (a.request, a.named, a.group, a.profile)
            == (b.request, b.named, b.group, b.profile)
            for a, b in zip(full, native, strict=True)
        )
        and all(row.split == "tune" for row in (*full, *native)),
        "not_tune",
    )

    def examples(rows):
        positive = [r.clips[0] for r in rows if r.request and r.clips]
        negative = [r.clips[0] for r in rows if not r.named and r.clips]
        return positive, negative

    pairs = examples(full), examples(native)
    require(bool(pairs[0][0]), "no_tune_requests")
    sweep = []
    eligible = []
    for args in itertools.product(
        (0.005, 0.01, BASE, 0.05, 0.1), GAPS, (0.25, 0.5, 1.0, 2.0, 4.0)
    ):
        rule = Rule(*args)
        metrics = []
        for pos, neg in pairs:
            lost = sum(baseline(e) and not rule(e) for e in pos)
            false = sum(rule(e) for e in neg)
            hits = sum(rule(e) for e in pos)
            metrics.append({"hits": hits, "lost": lost, "false": false})
        sweep.append({**asdict(rule), "full": metrics[0], "native": metrics[1]})
        if all(
            m["lost"] == 0 and m["false"] <= sum(map(baseline, pair[1]))
            for m, pair in zip(metrics, pairs, strict=True)
        ):
            priority = (
                sum(m["false"] for m in metrics),
                -sum(m["hits"] for m in metrics),
                -rule.margin,
                -rule.gap,
                -rule.cutoff,
            )
            eligible.append((priority, rule))
    best = min(eligible, key=lambda pair: pair[0])[1] if eligible else None
    return {"selected": asdict(best) if best else None, "sweep": sweep}


def summarize(rows, decision):
    def rate(group):
        return measure.rate(
            sum(bool(t.clips) and decision(t.clips[0]) for t in group), len(group)
        )

    requests = [t for t in rows if t.request]
    negatives = [t for t in rows if not t.named]
    controls = [t for t in rows if t.named and not t.request]
    return {
        "request_first_all": rate(requests),
        "request_first_published": rate([r for r in requests if r.clips]),
        "request_not_published": sum(not r.clips for r in requests),
        "named_nonorders": rate(controls),
        "false_initial_all": rate(negatives),
        "false_initial_published": rate([r for r in negatives if r.clips]),
        "false_any_clip": measure.rate(
            sum(any(map(decision, r.clips)) for r in negatives), len(negatives)
        ),
        "extra_clip_hits": sum(sum(map(decision, t.clips[1:])) for t in rows),
        "false_by_group": {
            g: rate([t for t in negatives if t.group == g])
            for g in (*ctc.DECOYS, *ctc.OTHER)
        },
        "first_marked_cut": rate([r for r in rows if r.cut and r.cut[0]]),
        "requests_by_profile": {
            p: rate([r for r in requests if r.profile == p])
            for p in sorted({r.profile for r in rows})
        },
    }


def runner_pin(prior):
    runners = prior["source"]["runners"]
    runner = runners["tests-v2/voice_lab/experiment.py"]
    require(
        runner in RUNNERS
        and RUNNERS[runner] == runners["tests-v2/voice_lab/measure.py"]
        and all(
            runners["tests-v2/voice_lab/" + name]
            == experiment.digest(experiment.LAB / name)
            for name in ("recognize.py", "corpus.py")
        ),
        "unknown_native_runner",
    )
    return runner


def crop_rows(bank, cases, events):
    """Reconstruct the exact simulator PCM from the pinned WAV and the native window."""
    for key, case in cases.items():
        event = events[key]
        require(event["sha256"] == case["sha256"], "changed_wave")
        pcm = (
            ctc.read_pcm(bank / (key + ".wav"), case["sha256"])
            if event["clips"]
            else b""
        )
        crops = []
        for clip in event["clips"]:
            start, end = clip["start"], clip["end"]
            require(
                type(start) is int
                and type(end) is int
                and 0 <= start < end <= case["samples"]
                and end - start >= 400
                and type(clip.get("leading_speech_cut", False)) is bool,
                "invalid_crop",
            )
            part = pcm[2 * start : 2 * end]
            require(len(part) == 2 * (end - start), "short_pcm")
            crops.append(part)
        yield (
            key,
            case,
            tuple(crops),
            tuple(c.get("leading_speech_cut", False) for c in event["clips"]),
        )


def crop_digest(bank, cases, events):
    rows = {}
    for key, case, crops, _ in crop_rows(bank, cases, events):
        for i, part in enumerate(crops):
            clip = events[key]["clips"][i]
            rows[key, i] = {
                "sha256": case["sha256"],
                "start": clip["start"],
                "end": clip["end"],
                "samples": len(part) // 2,
                "pcm_f32le_sha256": recognize.pcm_digest(
                    x / 32768 for (x,) in struct.iter_unpack("<h", part)
                ),
            }
    experiment.verify_crops(bank, cases, events, rows)
    return hashlib.sha256(
        json.dumps(list(rows.items()), sort_keys=True).encode()
    ).hexdigest()


def native(root, split, arg):
    require(split in BANKS, "unsupported_split")
    bank = root / split
    ctc.checked_bytes(bank / "manifest.jsonl", BANKS[split])
    cases, meta = experiment.validate_bank(bank)
    require(
        meta["split"] == split and meta["manifest_sha256"] == BANKS[split], "wrong_bank"
    )
    path, pin = arg
    index = Path(path).absolute()
    require(
        index.name == "run.json" and index == experiment.outside(index),
        "invalid_reference",
    )
    prior = json.loads(ctc.checked_bytes(index, pin))
    runner = runner_pin(prior)
    ref = experiment.frozen_reference(index.with_name("report.json"), cases, meta)
    require(ref["run_sha256"] == pin, "changed_native_run")
    capture = index.with_name("capture.jsonl")
    events = recognize.indexed(capture)
    require(
        experiment.digest(capture) == ref["capture_sha256"]
        and list(cases) == list(events),
        "changed_capture",
    )
    info = {
        **ref,
        "experiment_sha256": runner,
        "manifest_sha256": BANKS[split],
        "pcm_set_sha256": crop_digest(bank, cases, events),
        "policy_sha256": hashlib.sha256(
            json.dumps(
                [prior["capture"], prior["models"], prior["source"]["git"]],
                sort_keys=True,
                allow_nan=False,
            ).encode()
        ).hexdigest(),
    }
    return (cases, events), info


def verified(args):
    native_sets = {}
    refs = {}
    for split in BANKS:
        native_sets[split], refs[split] = native(
            args.banks, split, getattr(args, split)
        )
    require(
        len({r["policy_sha256"] for r in refs.values()}) == 1,
        "different_native_policies",
    )
    path, pin = args.controls
    hashes = controls.load_bank(path, pin)
    for v, t, stem in controls.grid():
        controls.read_pack(path, hashes, v, t, stem)
    return native_sets, hashes, {**refs, "controls_manifest_sha256": pin}


class Batch:
    def __init__(self, engine):
        self.engine = engine
        self.elapsed = []
        self.cpu = []
        self.audio = 0
        self.inputs = hashlib.sha256()

    def score(self, pcm):
        self.inputs.update(len(pcm).to_bytes(8, "little"))
        self.inputs.update(pcm)
        self.audio += len(pcm) / 32
        cpu = time.process_time()
        start = time.perf_counter()
        evidence = self.engine(pcm)
        self.elapsed.append((time.perf_counter() - start) * 1000)
        self.cpu.append((time.process_time() - cpu) * 1000)
        return evidence

    def report(self):
        return {
            "pcm16_sequence_sha256": self.inputs.hexdigest(),
            "inference_ms": measure.percentiles(self.elapsed),
            "cpu_ms": measure.percentiles(self.cpu),
            "audio_ms": self.audio,
            "sum_inference_ms": round(sum(self.elapsed), 2),
            "rtf": round(sum(self.elapsed) / self.audio, 5) if self.audio else None,
        }


def score_rows(engine, path, dataset, full=False):
    cases, events = dataset
    if full:
        source = (
            (key, c, (ctc.read_pcm(path / (key + ".wav"), c["sha256"]),), (False,))
            for key, c in cases.items()
        )
    else:
        source = crop_rows(path, cases, events)
    batch = Batch(engine)
    rows = []
    for _, case, crops, cut in source:
        scores = tuple(batch.score(pcm) for pcm in crops)
        group = "" if case["named"] else ctc.group(case["text"])
        rows.append(
            Trial(
                case["split"],
                case["request"],
                case["named"],
                group,
                case["profile"],
                scores,
                cut,
            )
        )
    return rows, batch.report()


def differences(scores, key, values):
    original = scores.setdefault(key, values)
    return sum(a != b for a, b in zip(original, values, strict=True))


def score_controls(engine, path, hashes, rules, scores):
    rows = []
    batch = Batch(engine)
    for v, t, stem in controls.grid():
        data = controls.read_pack(path, hashes, v, t, stem)
        twin = None
        for key, tag, view in controls.layout():
            score = batch.score(data[key])
            if key == controls.POSITIVE:
                twin = score
            elif view == "removed":
                require(
                    twin is not None
                    and all(rule(score) == rule(twin) for rule in rules.values()),
                    "inconsistent_twins",
                )
            rows.append((tag, view, score))
    result = batch.report()
    for name, rule in rules.items():
        metrics = controls.summarize(rows, rule)
        metrics["twin_name_hit"] = metrics.pop("whole_name_recall")
        metrics["decision_differences_vs_first_profile"] = differences(
            scores, ("controls", name), tuple(rule(value) for _, _, value in rows)
        )
        result[name] = metrics
    return result


def source():
    info = controls.source()
    info["runners"]["tests-v2/voice_lab/ctc_crops.py"] = experiment.digest(
        Path(__file__)
    )
    return info


def run_check(args, run):
    run.update(source=source(), stage="evidence", artifacts=PINS)
    datasets, hashes, run["inputs"] = verified(args)
    paths = {name: args.assets / "ipa" / name for name in PINS}
    for name, path in paths.items():
        ctc.checked_bytes(path, PINS[name])
    snapshot = experiment.stamps(paths)
    run["stage"] = "model"
    run["profiles"] = {}
    scores = {}
    digests = {}
    for threads in args.threads:
        profile = {}
        started = time.perf_counter()
        engine = Engine(paths, threads, profile)
        profile["load_ms"] = round((time.perf_counter() - started) * 1000, 2)
        run["stage"] = "calibration"
        full, full_ms = score_rows(
            engine, args.banks / "tune", datasets["tune"], full=True
        )
        native_tune, native_ms = score_rows(
            engine, args.banks / "tune", datasets["tune"]
        )
        if "fit" not in run:
            # Freeze once, before the first guard, holdout or control inference.
            run["fit"] = fit(full, native_tune)
            run["fit"]["threads"] = threads
        rules = {
            "ipa_025": baseline,
            "prior_only": lambda e: e.anchored >= BASE,
            "prior_rivals": lambda e: e.anchored >= BASE and e.anchored > e.rival,
            "prior_coda": Rule(BASE, 6, 0.0),
            "boundary_fixed": Rule(BASE, 6, 1.0),
        }
        if run["fit"]["selected"]:
            rules["calibrated"] = Rule(**run["fit"]["selected"])
        run["stage"] = "evaluation"
        for name in ("full_tune", "tune", "guard", "holdout"):
            if name == "full_tune":
                rows, timing = full, full_ms
            elif name == "tune":
                rows, timing = native_tune, native_ms
            else:
                rows, timing = score_rows(engine, args.banks / name, datasets[name])
            profile[name] = {
                **timing,
                **{r: summarize(rows, d) for r, d in rules.items()},
            }
            for r, d in rules.items():
                values = tuple(d(s) for t in rows for s in t.clips)
                profile[name][r]["decision_differences_vs_first_profile"] = differences(
                    scores, (name, r), values
                )
        profile["controls"] = score_controls(
            engine, args.controls[0], hashes, rules, scores
        )
        for name in ("full_tune", "tune", "guard", "holdout", "controls"):
            pin = profile[name]["pcm16_sequence_sha256"]
            require(digests.setdefault(name, pin) == pin, "different_profile_audio")
        run["profiles"][str(threads)] = profile
        del engine
    run["stage"] = "validation"
    require(
        run["inputs"] == verified(args)[2]
        and run["source"] == source()
        and snapshot == experiment.stamps(paths)
        and all(experiment.digest(path) == PINS[name] for name, path in paths.items()),
        "changed_during_run",
    )


def main(argv=None):
    parser = experiment.Parser(description=__doc__, allow_abbrev=False)
    for name in ("banks", "assets", "output"):
        parser.add_argument(name, type=Path)
    for split in BANKS:
        parser.add_argument(
            "--" + split, nargs=2, metavar=("RUN_JSON", "SHA256"), required=True
        )
    parser.add_argument(
        "--controls", nargs=2, metavar=("DIR", "MANIFEST_SHA256"), required=True
    )
    parser.add_argument(
        "--threads", type=int, nargs=2, choices=(1, 2, 4), default=(1, 2)
    )
    args = parser.parse_args(argv)
    try:
        require(args.threads[0] != args.threads[1], "duplicate_profile")
        args.banks = experiment.outside(args.banks)
        args.assets = experiment.outside(args.assets)
        args.output = experiment.outside(args.output)
        args.controls = (
            experiment.outside(Path(args.controls[0])),
            controls.sha(args.controls[1]),
        )
        inputs = [args.assets / "ipa", args.controls[0]]
        for split in BANKS:
            path, pin = getattr(args, split)
            inputs.extend([args.banks / split, experiment.outside(Path(path)).parent])
            controls.sha(pin)
        require(not any(args.output.is_relative_to(p) for p in inputs), "nested_output")
        args.output.mkdir(mode=0o700)
    except Exception:
        parser.error("invalid_options")
    run = {
        "schema": "nexa-ctc-crops-v1",
        "started_utc": datetime.now(UTC).isoformat(),
        "stage": "setup",
        "status": "failed",
        "synthetic_only": True,
        "production_authorized_by_report": False,
    }
    try:
        run_check(args, run)
        run.update(stage="done", status="completed")
    except Invalid as error:
        run["reason"] = str(error)
    except KeyboardInterrupt:
        run["reason"] = "interrupted"
    except Exception:
        run["reason"] = "invalid_or_unavailable_input"
    if run["status"] != "completed":
        run.pop("fit", None)
        run.pop("profiles", None)
    run["ended_utc"] = datetime.now(UTC).isoformat()
    controls.dump(args.output / "run.json", run)
    print(run["status"], run["stage"], run.get("reason", ""))
    return 0 if run["status"] == "completed" else 2


if __name__ == "__main__":
    os.umask(0o077)
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    signal.signal(signal.SIGTERM, experiment.terminate)
    raise SystemExit(main())
