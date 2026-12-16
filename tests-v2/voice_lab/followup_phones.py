"""OF8-P. Replay exact OF6 synthetic stimuli and generate fixed paired controls."""

from __future__ import annotations

from contextlib import redirect_stderr, redirect_stdout
from importlib import metadata
import inspect
import os
from pathlib import Path
import re
import stat

import numpy as np

import corpus
import experiment as exp
import followup_audio as of
import followup_phones_compare as compare
import followup_phones_signal as sig
import name_controls
import polarity_corpus as vp
from boundary_audit import read
from experiment import require
from fresh_bank import publish
from hybrid_run import encode, sha
from phase_repeat_inputs import parse

PROTOCOL = "0294db79c4ec40321964b3fd2c6522c85d7b668a"
PLAN = "cd48e0c6c5493bdcfce2e3482b359e306be5f11cd04ffb0c5f6a5c005136c8a0"
FILES = (
    "followup_phones.py",
    "followup_phones_signal.py",
    "followup_phones_compare.py",
    "FOLLOWUP_PHONES.md",
    "voice_synthesis.py",
    "followup_audio.py",
    "experiment.py",
    "corpus.py",
    "hybrid_run.py",
    "phase_repeat_inputs.py",
    "boundary_audit.py",
    "speaker_reads.py",
    "speaker_reserve.py",
    "fresh_bank.py",
    "endpoint_reads.py",
    "name_controls.py",
    "polarity_corpus.py",
    "rebind_reads.py",
)
TUNE = of.ep.BANKS["tune"]
PATTERN = r"of8-phones-[a-z0-9-]{1,48}"
SHAPE = {"report.json", "bank"}
LIMIT = 2**21
SCHEMA = "nexa-of8-phones-v1"


def _source(git):
    live = exp.source()["git"]
    if git is None:
        git = live
    require(
        type(git) is str
        and re.fullmatch("[0-9a-f]{40}", git)
        and exp.version(["git", "rev-parse", "--verify", git + "^{commit}"]) == git,
        "of8_git",
    )
    if git != live:
        paths = ["tests-v2/voice_lab/" + p for p in FILES]
        require(
            not exp.version(["git", "diff", "--name-only", git, live, "--", *paths]),
            "of8_revision",
        )
    pins = {name: corpus.digest(exp.LAB / name) for name in FILES}
    require(pins["FOLLOWUP_PHONES.md"] == PLAN, "of8_plan")
    return dict(git=git, files=pins, registration=PROTOCOL)


def _inputs(root, git=None):
    bank = root / "tune"
    require(
        exp.outside(root) == root
        and bank.resolve() == bank
        and sha(read(bank / "manifest.jsonl", LIMIT)) == TUNE,
        "of8_tune",
    )
    cases, meta = exp.validate_bank(bank)
    require(
        meta == dict(manifest_sha256=TUNE, cases=348, split="tune")
        and {p.name for p in bank.iterdir()}
        == {"manifest.jsonl", *(k + ".wav" for k in cases)}
        and tuple(corpus.VOICES["tune"]) == name_controls.SPEAKERS,
        "of8_grid",
    )
    picked = {k: cases[k] for k in of.KEYS}
    for key, case in picked.items():
        v, item = map(int, key.split("-")[1:3])
        require(
            case["profile"] == "near"
            and case["onset"] == 30 * corpus.FRAME
            and case["pause_ms"] == 0
            and case["seed"] == (v + 1) * 10000 + item * 100
            and case["named"] == case["text"].startswith("Nexa, "),
            "of8_profile",
        )
    voice_dir = root / "assets/voices"
    require(exp.outside(voice_dir) == voice_dir, "of8_voices")
    paths, stamps = vp.voice_assets(voice_dir)
    require(
        set(paths) == set(name_controls.voice_hashes()) and len(paths) == 6,
        "of8_voice_grid",
    )
    source = _source(git)
    return picked, paths, stamps, source


def _runtime():
    import onnxruntime as ort
    import soundfile as sf
    from piper_tts import PiperVoice

    require(os.environ.get("CUDA_VISIBLE_DEVICES") == "", "of8_cpu")
    ort.disable_telemetry_events()
    return dict(
        packages={k: metadata.version(k) for k in (*vp.PINS, "scipy", "soundfile")},
        piper=corpus.digest(Path(inspect.getfile(PiperVoice))),
        libsndfile=sf.__libsndfile_version__,
    )


def _texts(cases):
    return {item: cases[f"tune-0-{i:03}-0"]["text"] for i, item in of.ITEMS.items()}


def _identity(key):
    _, voice, i, _ = key.split("-")
    return int(voice), of.ITEMS[int(i)]


def _generate(cases, paths):
    runtime = _runtime()
    texts = sig.parts(_texts(cases).values())
    notes, mixes, waves = {}, {}, {}
    for v, recipe in enumerate(corpus.VOICES["tune"]):
        pcm, notes[str(v)] = sig.synthesize(paths[recipe[0] + ".onnx"], recipe, texts)
        for key, case in cases.items():
            if _identity(key)[0] != v:
                continue
            views = sig.variants(pcm, case["text"])
            rendered, mixes[key] = sig.paired_mix(views, case)
            for arm, raw in rendered.items():
                waves[key + "-" + arm] = raw
    require(_runtime() == runtime, "of8_environment")
    return waves, dict(observed=notes, mixing=mixes, runtime=runtime)


def _int(n, lo, hi):
    return type(n) is int and lo <= n <= hi


def _hash(pin):
    return type(pin) is str and re.fullmatch(of.ep.DIGEST, pin)


def _active(mark, n):
    return (
        type(mark) is list
        and len(mark) == 2
        and _int(mark[0], 0, n - 1)
        and _int(mark[1], mark[0] + 1, n)
    )


def _observations(row, cfg, speed, texts):
    require(
        row.keys() == {"hz", "parts"}
        and row["hz"] == cfg["audio"]["sample_rate"]
        and row["parts"].keys() == set(texts),
        "of8_parts",
    )
    mapping = cfg["phoneme_id_map"]
    for note in row["parts"].values():
        n = note["samples"]
        require(
            note.keys() == {"samples", "pcm", "active", "chunks"}
            and _int(n, 1, 30 * corpus.HZ)
            and _hash(note["pcm"])
            and _active(note["active"], n)
            and type(note["chunks"]) is list
            and 1 <= len(note["chunks"]) <= 16,
            "of8_part",
        )
        for c in note["chunks"]:
            phones = c["phonemes"]
            require(
                c.keys()
                == set(
                    "phonemes ids effective_ids ids_agree unmapped empty_mapping stress pause spaces scales speaker_input graph_samples samples active pcm".split()
                )
                and type(phones) is list
                and phones
                and all(type(p) is str for p in phones)
                and _hash(c["pcm"])
                and _int(c["samples"], 1, row["hz"] * 60)
                and _int(c["graph_samples"], 1, row["hz"] * 60)
                and (c["active"] is None or _active(c["active"], c["samples"]))
                and type(c["speaker_input"]) is bool
                and all(
                    type(c[k]) is list
                    and c[k]
                    and all(_int(i, 0, 2**31 - 1) for i in c[k])
                    for k in ("ids", "effective_ids")
                )
                and c["ids_agree"] is (c["ids"] == c["effective_ids"])
                and c["scales"] == [0.0, float(np.float32(speed)), 0.0],
                "of8_symbols",
            )
            tags = dict(
                unmapped=[i for i, p in enumerate(phones) if p not in mapping],
                empty_mapping=[
                    i for i, p in enumerate(phones) if p in mapping and not mapping[p]
                ],
                stress=[i for i, p in enumerate(phones) if p in compare.STRESS],
                pause=[i for i, p in enumerate(phones) if p in compare.PUNCT],
                spaces=[i for i, p in enumerate(phones) if p.isspace()],
            )
            require(encode({k: c[k] for k in tags}) == encode(tags), "of8_mapping")


def _metadata(cases, paths, receipt):
    notes, mixes, runtime = (receipt[k] for k in ("observed", "mixing", "runtime"))
    require(
        receipt.keys() == {"observed", "mixing", "runtime"}
        and notes.keys() == {"0", "1", "2"}
        and mixes.keys() == cases.keys()
        and runtime.keys() == {"packages", "piper", "libsndfile"}
        and _hash(runtime["piper"])
        and type(runtime["libsndfile"]) is str
        and runtime["packages"].keys() == {*vp.PINS, "scipy", "soundfile"}
        and all(runtime["packages"][k] == v for k, v in vp.PINS.items())
        and all(type(v) is str and v for v in runtime["packages"].values()),
        "of8_metadata",
    )
    texts = _texts(cases)
    for v, (name, _, speed) in enumerate(corpus.VOICES["tune"]):
        cfg = parse(paths[name + ".onnx.json"].read_bytes())
        _observations(notes[str(v)], cfg, speed, sig.parts(texts.values()))
    return compare.analyze(notes, texts)


def _case_rows(root, key, case, waves, receipt):
    voice, item = _identity(key)
    mix = receipt["mixing"][key]
    parts = receipt["observed"][str(voice)]["parts"]
    text = case["text"]
    active = case["named"]
    onset = case["onset"]
    reference = read(root / "tune" / (key + ".wav"), LIMIT)
    require(
        sha(reference) == case["sha256"] and waves[key + "-original"] == reference,
        "of8_reference",
    )
    original = of.ep.pcm(reference, case)
    rows = []
    for arm, phrase in sig.alternatives(text).items():
        identifier = key + "-" + arm
        raw = waves[identifier]
        if active and arm == "split240":
            n = (
                parts[sig.NAME]["samples"]
                + sig.GAP
                + parts[sig.alternatives(text)["body"]]["samples"]
            )
        else:
            n = parts[phrase]["samples"]
        end = onset + n
        row = dict(
            id=identifier,
            source=key,
            condition=arm,
            item=item,
            voice=voice,
            text=phrase,
            applicable=active,
            samples=sig.count(end),
            onset=onset,
            end=end,
            sha256=sha(raw),
        )
        pcm = of.ep.pcm(raw, row)
        stop = min(len(pcm), len(original))
        tail = max(end, case["end"])
        require(
            (active or raw == reference)
            and (arm != "original" or end == case["end"])
            and np.array_equal(pcm[:onset], original[:onset])
            and np.array_equal(pcm[tail:stop], original[tail:stop]),
            "of8_background",
        )
        rows.append(row)
    sizes = [r["samples"] for r in rows]
    require(
        mix.keys()
        == set(
            "seed gain noise_gain noise_samples noise_f64 common_samples common_f64 clipped".split()
        )
        and mix["seed"] == case["seed"]
        and all(
            type(mix[k]) is float and np.isfinite(mix[k]) and mix[k] > 0
            for k in ("gain", "noise_gain")
        )
        and mix["noise_samples"] == max(sizes)
        and mix["common_samples"] == min(sizes)
        and _hash(mix["noise_f64"])
        and _hash(mix["common_f64"])
        and mix["clipped"].keys() == set(sig.CONDITIONS)
        and all(_int(mix["clipped"][r["condition"]], 0, r["samples"]) for r in rows)
        and mix["clipped"]["original"] == case["clipped"],
        "of8_mixing",
    )
    return rows


def _report(root, inputs, waves, receipt):
    cases, paths, _, source = inputs
    analysis = _metadata(cases, paths, receipt)
    require(waves.keys() == set(_names()), "of8_inventory")
    rows = [
        row
        for key, case in cases.items()
        for row in _case_rows(root, key, case, waves, receipt)
    ]
    manifest = b"".join(map(encode, rows))
    report = dict(
        schema=SCHEMA,
        synthetic_only=True,
        production_authorized_by_report=False,
        source=source,
        tune=TUNE,
        voices=name_controls.voice_hashes(),
        manifest=sha(manifest),
        receipt=receipt,
        analysis=analysis,
        rows=len(rows),
    )
    return rows, manifest, encode(report)


def _names():
    return tuple(k + "-" + arm for k in of.KEYS for arm in sig.CONDITIONS)


def _files(out):
    bank = out / "bank"
    dirs = [of.ks.ks._directory(p) for p in (out, bank)]
    names = _names()
    require(
        len(names) == len(set(names)) == 48
        and {p.name for p in out.iterdir()} == SHAPE
        and {p.name for p in bank.iterdir()}
        == {"manifest.jsonl", *(k + ".wav" for k in names)},
        "of8_inventory",
    )

    def private(path):
        require(stat.S_IMODE(path.lstat().st_mode) == 0o600, "of8_file")
        return read(path, LIMIT)

    files = (
        {k: private(bank / (k + ".wav")) for k in names},
        private(bank / "manifest.jsonl"),
        private(out / "report.json"),
    )
    require([of.ks.ks._directory(p) for p in (out, bank)] == dirs, "of8_directory")
    return files


def _run(root, out, seal, regenerate):
    if seal is not None:
        require(_hash(seal), "of8_seal")
    with of.ks._destination(root, out, seal, PATTERN):
        git = None
        if seal is not None:
            waves, manifest, body = _files(out)
            require(sha(body) == seal, "of8_pin")
            report = parse(body)
            git = report["source"]["git"]
        inputs = _inputs(root, git)
        if seal is None:
            waves, receipt = _generate(*inputs[:2])
        else:
            receipt = report["receipt"]
            if regenerate:
                again, replay = _generate(*inputs[:2])
                require(
                    again == waves and encode(replay) == encode(receipt), "of8_rerender"
                )
        rows, table, data = _report(root, inputs, waves, receipt)
        require(
            len(data) <= LIMIT
            and len(table) <= LIMIT
            and all(len(v) <= LIMIT for v in waves.values()),
            "of8_sizes",
        )
        require(_inputs(root, git) == inputs, "of8_drift")
        if seal is None:
            out.mkdir(mode=0o700)
            bank = out / "bank"
            bank.mkdir(mode=0o700)
            for k, raw in waves.items():
                publish(bank / (k + ".wav"), raw)
            publish(bank / "manifest.jsonl", table)
            publish(out / "report.json", data)
        else:
            require(table == manifest and data == body, "of8_receipt")
        require(_files(out) == (waves, table, data), "of8_recheck")
        return rows, parse(data)


def load_verified(root: Path, out: Path, seal: str):
    """Verify on disk including original provenance. Never import or invoke Piper."""
    require(_hash(seal), "of8_seal")
    return _run(root, out, seal, False)


def main(argv=None):
    parser = exp.Parser(description=__doc__, allow_abbrev=False)
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--verify", metavar="REPORT_SHA256")
    args = parser.parse_args(argv)
    try:
        with (
            open(os.devnull, "w") as sink,
            redirect_stdout(sink),
            redirect_stderr(sink),
        ):
            _, report = _run(args.root, args.out, args.verify, True)
        print(sha(encode(report)))
        return 0
    except exp.Invalid as exc:
        print(
            "OF8-P rejected",
            str(exc) if re.fullmatch("[a-z0-9_]{1,48}", str(exc)) else "invalid",
        )
    except Exception:
        print("OF8-P rejected")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
