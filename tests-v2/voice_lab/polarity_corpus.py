"""Generate or verify the registered synthetic-only VP1-D training set."""

import hashlib
import os
import re
import signal
import stat
import sys
import tempfile
from collections import defaultdict
from importlib.metadata import version
from itertools import groupby
from pathlib import Path

import corpus
import experiment as exp
import measure
import name_controls
import off_contrast_bank as contrast
import phase_repeat_inputs as strict
import polarity_corpus_text as text
from experiment import Invalid, require
from nbest import fingerprint

REGISTRATION = "d61f91e9422e9bfdafdb49e43541c0a4cd039a40"
PLAN = "0a45d46921c6d3b5c4c8735808608e3e588b10f478444f8506d999da2fe1bf5e"
VOICES = "27bc88cbed95e2f555c0d1f3d26d340318bdeeafcf3958b83162544d15068fbd"
READERS = "3d00c5347d8956791ead1b24c4a6cf6ce16c5e37d258367e243b14074c9334dd"
PINS = {"piper-tts": "1.9.1", "onnxruntime": "1.32.0", "numpy": "2.5.5"}
HZ = 16_000
LOW, HIGH = 12_800, 112_000
MARGIN = 240 * 16
SCHEMA = "nexa-synthetic-polarity-training-v1"
Clip = tuple[str, str, int, str, bytes]


def source() -> dict:
    """Pin just the producer, allowing an independent downstream reader commit."""
    plan = (
        (exp.LAB / "POLARITY_CORPUS.md")
        .read_bytes()
        .partition("\n## Ejecución reproducible".encode())[0]
    )
    dependencies = (
        "corpus",
        "measure",
        "experiment",
        "name_controls",
        "off_contrast_bank",
        "wake_contrast",
        "nbest",
        "phase_repeat_inputs",
    )
    runners = {k + ".py": corpus.digest(exp.LAB / (k + ".py")) for k in dependencies}
    require(
        hashlib.sha256(plan).hexdigest() == PLAN
        and fingerprint(runners) == READERS
        and fingerprint(name_controls.voice_hashes()) == VOICES
        and corpus.HZ == HZ,
        "source_drift",
    )
    for name in ("polarity_corpus.py", "polarity_corpus_text.py"):
        runners[name] = corpus.digest(exp.LAB / name)
    return dict(registration=REGISTRATION, plan_sha256=PLAN, runners=runners)


def producer() -> dict:
    commit = exp.version(["git", "rev-parse", "--verify", "HEAD"])
    require(
        re.fullmatch("[a-f0-9]{40}", commit)
        and not exp.version(["git", "status", "--porcelain", "--untracked-files=all"]),
        "dirty_checkout",
    )
    return dict(git=commit, versions={p: version(p) for p in (*PINS, "scipy")})


def check_producer(meta: dict) -> None:
    versions = meta["versions"]
    require(
        meta.keys() == {"git", "versions"}
        and re.fullmatch("[a-f0-9]{40}", meta["git"])
        and versions.keys() == {*PINS, "scipy"}
        and all(versions[k] == v for k, v in PINS.items())
        and re.fullmatch(r"\d+\.\d+\.\d+[a-zA-Z0-9.+-]*", versions["scipy"]),
        "unexpected_producer",
    )


def voice_assets(root: Path) -> tuple[dict, dict]:
    """No enumeration of unrelated voices, even if the directory contains them."""
    pins = name_controls.voice_hashes()
    paths = {k: root / k for k in pins}
    stamps = exp.stamps(paths)
    require(
        all(
            p.resolve() == p and p.is_file() and corpus.digest(p) == pins[k]
            for k, p in paths.items()
        )
        and stamps == exp.stamps(paths),
        "wrong_voice",
    )
    return paths, stamps


def speech(line: text.Sentence, pause_ms: int, synth):
    import numpy as np

    def render(phrase):
        samples = synth(phrase)
        require(
            samples.ndim == 1
            and len(samples) >= 320
            and np.isfinite(samples).all()
            and np.max(np.abs(samples)) > 0.002,
            "invalid_speech",
        )
        return samples

    if pause_ms:
        left, right = line.parts()
        spoken = np.concatenate(
            (render(left), np.zeros(pause_ms * 16, dtype="f4"), render(right))
        )
    else:
        spoken = render(line.text)
    require(LOW <= len(spoken) + 2 * MARGIN <= HIGH, "duration_out_of_range")
    return spoken


def mix(example: text.Example, spoken) -> bytes:
    import numpy as np

    signal, marks = corpus.mix(
        spoken, None, example.seed, example.profile, example.pause_ms
    )
    start, end = marks["onset"], marks["end"]
    require(
        signal.ndim == 1
        and start >= MARGIN
        and end + MARGIN <= len(signal)
        and end - start == len(spoken)
        and marks["pause_ms"] == example.pause_ms,
        "missing_margin",
    )
    # Manufacturing marks only. Do not search for a voiced onset or adapt by label.
    segment = signal[start - MARGIN : end + MARGIN]
    require(
        LOW <= len(segment) <= HIGH
        and np.isfinite(segment).all()
        and np.max(np.abs(segment)) <= 1,
        "invalid_mix",
    )
    return np.clip(np.rint(segment * 32768), -32768, 32767).astype("<i2").tobytes()


def record(example: text.Example, raw: bytes) -> dict:
    require(
        2 * LOW <= len(raw) <= 2 * HIGH and len(raw) % 2 == 0 and any(raw),
        "invalid_pcm",
    )
    return example.identity() | dict(
        samples=len(raw) // 2,
        pcm_s16le_sha256=hashlib.sha256(raw).hexdigest(),
    )


def summary(records: list[dict]) -> dict:
    groups = defaultdict(list)
    digests = set()
    pairs = {}
    for row in records:
        digests.add(row["pcm_s16le_sha256"])
        groups[row["label"] + "_" + row["profile"]].append(row["samples"] / 16)
        pair = row["phrase"], row["voice"], row["label"]
        require(
            pairs.setdefault(pair, row["samples"]) == row["samples"],
            "changed_mix_length",
        )
    require(len(digests) == text.ROWS == len(records), "duplicate_or_missing_audio")
    return {
        k: dict(min_ms=min(v), max_ms=max(v), **measure.percentiles(v))
        for k, v in groups.items()
    }


def report(meta, src, checks, records):
    check_producer(meta)
    return dict(
        schema=SCHEMA,
        scope="synthetic_training_only",
        production_authorized=False,
        state="complete",
        producer=meta,
        source=src,
        inventory=checks,
        voices=name_controls.voice_hashes(),
        speakers=text.VOICES,
        signal=dict(hz=HZ, encoding="S16LE", channels=1, margin_samples=MARGIN),
        duration_ms=summary(records),
        rows=sorted(records, key=lambda r: r["id"]),
    )


def checked(path: Path, pin: str, maximum: int) -> bytes:
    info = path.lstat()
    require(
        stat.S_ISREG(info.st_mode)
        and info.st_nlink == 1
        and 0 < info.st_size <= maximum
        and re.fullmatch("[0-9a-f]{64}", pin),
        "unexpected_file",
    )
    data = path.read_bytes()
    require(
        len(data) == info.st_size and hashlib.sha256(data).hexdigest() == pin,
        "wrong_pin",
    )
    return data


def check_tree(bank: Path, names: set[str]) -> None:
    require(
        bank.resolve() == bank
        and bank.is_dir()
        and {p.name for p in bank.iterdir()} == names
        and all(not (bank / name).is_symlink() for name in names),
        "unexpected_files",
    )


def _verify(bank: Path, run_sha: str) -> list[Clip]:
    require(not bank.is_symlink(), "linked_bank")
    bank = exp.outside(bank)
    path = bank / "run.json"
    saved = strict.parse(checked(path, run_sha, 4_000_000).decode("utf8"))
    src = source()
    check_producer(saved["producer"])
    examples, checks = text.grid()
    names = {e.key + ".s16le" for e in examples} | {"run.json"}
    require(
        saved["schema"] == SCHEMA
        and saved["state"] == "complete"
        and fingerprint(saved["source"]) == fingerprint(src)
        and fingerprint(saved["inventory"]) == fingerprint(checks)
        and isinstance(saved["rows"], list)
        and len(saved["rows"]) == len(examples),
        "wrong_inventory",
    )
    check_tree(bank, names)
    files = {n: bank / n for n in names}
    before = exp.stamps(files)
    records = []
    clips = []
    ordered = sorted(examples, key=lambda e: e.key)
    for e, r in zip(ordered, saved["rows"], strict=True):
        require(r["id"] == e.key, "wrong_order")
        raw = checked(files[e.key + ".s16le"], r["pcm_s16le_sha256"], HIGH * 2)
        records.append(record(e, raw))
        clips.append((e.key, e.line.label, e.voice, e.line.phrase, raw))
    check_tree(bank, names)
    require(
        fingerprint(report(saved["producer"], src, checks, records))
        == fingerprint(saved)
        and source() == src
        and exp.stamps(files) == before
        and corpus.digest(path) == run_sha,
        "changed_bank",
    )
    return clips


def verified(bank: Path, run_sha: str) -> list[Clip]:
    """Check the whole pinned bank first. Return (id, label, voice, phrase, S16LE)."""
    try:
        return _verify(bank, run_sha)
    except (
        OSError,
        ValueError,
        TypeError,
        KeyError,
        AttributeError,
        OverflowError,
    ):
        raise Invalid("invalid_bank") from None


def synthesize(work: Path, paths: dict, examples: tuple, progress: dict) -> list[dict]:
    import onnxruntime as ort

    ort.disable_telemetry_events()
    records = []
    for v, labels in groupby(examples, key=lambda e: e.voice):
        progress["stage"] = f"voice_{v}"
        synth = contrast.voice(paths, text.VOICES[v])
        for line, pair in groupby(labels, key=lambda e: e.line):
            progress["stage"] = f"synthesis_{v}_{line.phrase}_{line.label}"
            near, far = pair
            require(
                (near.profile, far.profile) == text.PROFILES
                and near.pause_ms == far.pause_ms,
                "bad_profiles",
            )
            spoken = speech(line, near.pause_ms, synth)
            for e in (near, far):
                raw = mix(e, spoken)
                records.append(record(e, raw))
                with (work / (e.key + ".s16le")).open("xb") as out:
                    out.write(raw)
            if len(records) % 240 == 0:
                print("synthetic", len(records), flush=True)
        del synth
    return records


def generate(voices: Path, output: Path, progress: dict) -> str:
    require(not voices.is_symlink() and not output.is_symlink(), "linked_root")
    voices, output = exp.outside(voices), exp.outside(output)
    require(
        not output.is_relative_to(voices)
        and not voices.is_relative_to(output)
        and not output.exists(),
        "invalid_output",
    )
    progress["stage"] = "inventory"
    src, meta = source(), producer()
    check_producer(meta)
    examples, checks = text.grid()
    progress["stage"] = "voices"
    paths, stamps = voice_assets(voices)
    with tempfile.TemporaryDirectory(dir=output.parent, prefix=".vp1d-") as tmp:
        work = Path(tmp) / "bank"
        work.mkdir(mode=0o700)
        progress["stage"] = "synthesis"
        records = synthesize(work, paths, examples, progress)
        progress["stage"] = "seal"
        require(
            (paths, stamps) == voice_assets(voices)
            and src == source()
            and meta == producer(),
            "producer_changed",
        )
        log = work / "run.json"
        name_controls.dump(log, report(meta, src, checks, records))
        pin = corpus.digest(log)
        progress["stage"] = "verify"
        require(len(verified(work, pin)) == text.ROWS, "incomplete_bank")
        progress["stage"] = "publish"
        # Reserve only at publication. A competing run cannot be overwritten.
        output.mkdir(mode=0o700)
        work.rename(output)
    return pin


def main(argv=None) -> int:
    parser = exp.Parser(description=__doc__, allow_abbrev=False)
    sub = parser.add_subparsers(required=True, dest="mode")
    create = sub.add_parser("generate", allow_abbrev=False)
    create.add_argument("voices", type=Path)
    create.add_argument("bank", type=Path)
    check = sub.add_parser("verify", allow_abbrev=False)
    check.add_argument("bank", type=Path)
    check.add_argument("run_sha")
    args = parser.parse_args(argv)
    env, mask = os.environ.copy(), os.umask(0o077)
    progress = {"stage": "environment"}
    try:
        safe = exp.environment()
        os.environ.clear()
        os.environ.update(safe)
        if args.mode == "generate":
            progress["stage"] = "paths"
            pin = generate(args.voices, args.bank, progress)
            print("complete", text.ROWS, pin)
        else:
            progress["stage"] = "verify"
            count = len(verified(args.bank, args.run_sha))
            print("verified", count, args.run_sha)
        return 0
    except (Exception, KeyboardInterrupt):
        print("error", progress["stage"], file=sys.stderr)
        return 2
    finally:
        os.environ.clear()
        os.environ.update(env)
        os.umask(mask)


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, exp.terminate)
    sys.exit(main())
