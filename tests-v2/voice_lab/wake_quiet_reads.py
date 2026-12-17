"""WE4-R. Necessary lexical conditions on a single hypothetical BA15 crop."""

from io import BytesIO
import math
import os
from pathlib import Path
import subprocess
import wave

import numpy as np

import addressed_inputs as ai
import addressed_probe as probe
import addressed_run as acquisition
import boundary_reads as turbo
import endpoint_reads as ep
import experiment as exp
from experiment import require
from hybrid_run import encode, sha
import measure
import profile_stage as stage
from rearm_proof_inputs import signal
import tdt_engine as tdt
import wake_quiet_probe as gate

PLAN = "d86d9187c9fbc40622891b1597e08bc3e9e7239b5f20fc27567056b1f00f2b76"
REPLAY = "d34572bde6409f910d731030455588c00a03543d54c7c7b5aceeda2c82bb3bdb"
VERIFIER = "981a60149ebe434b1fa553a9b8d02ca1bb9065a4a08113df30141b3c380b1453"
ENGINE = "085ae7294bb52a36f5dfc793d03000b631c509f1"
NAME = "tune-we4"
STEP = 1280
BOUNDS = (25, 49, 65)
LITERAL = ["nexa", "apaga", "la", "luz"]


def _select(root):
    cases, runs, ctx = ai.load(root, acquisition.NATIVE, acquisition._spec(REPLAY))
    require(ctx["frames"] == 143349 and len(cases) == 1152, "we4_bank")
    cache = ai.cache._archive(
        root / ai.NATIVE, ai.BANK + ".json", ctx["seals"]["cache"]
    )
    verdicts = {}
    chosen = []
    for record, (key, case) in zip(cache["waves"], cases.items(), strict=True):
        event = runs["current"][key]
        if event["detected"] or probe.native(event["secondary"]) < probe.native(0.55):
            continue
        wav = ai.cache.read(root / ai.BANK, key + ".wav", case["sha256"])
        ticks, _ = signal(record, event, wav[44:])
        decision = gate.evaluate(ticks, event)
        verdicts[key] = decision
        if decision["qualified"]:
            chosen.append((case, wav, decision))
    require(len(verdicts) == 17 and len(chosen) == 1, "we4_count")
    case, wav, d = chosen[0]
    a, fire, b = BOUNDS
    require(
        d == dict(qualified=True, reasons=[], start=a, fire=fire, end=b)
        and case["item"] == 0
        and case["profile"] == "near"
        and case["voice_index"] == 0
        and case["request"] is True
        and measure.words(case["text"]) == LITERAL,
        "we4_geometry",
    )
    pcm = ep.pcm(wav, case)[a * STEP : b * STEP].copy()
    pcm.flags.writeable = False
    return pcm, dict(
        seals=ctx["seals"],
        verdicts_sha256=sha(encode(verdicts)),
        selected_wave=case["sha256"],
        frames=BOUNDS,
        pcm_sha256=sha(pcm),
    )


def _fixture(pcm):
    require(
        pcm.shape == (40 * STEP,)
        and pcm.dtype == np.dtype("<f4")
        and np.isfinite(pcm).all(),
        "we4_pcm",
    )
    padded = np.pad(pcm, 4 * STEP)
    units = (padded * 32768).astype("<i2")
    require(np.array_equal(units.astype("<f4") / 32768, padded), "we4_s16")
    data = BytesIO()
    with wave.open(data, "wb") as f:
        f.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
        f.writeframes(units.tobytes())
    raw = data.getvalue()
    case = dict(
        id=NAME,
        schema="nexa-synthetic-v1",
        split="tune",
        sha256=sha(raw),
        samples=len(padded),
    )
    event = dict(id=NAME, sha256=sha(raw), clips=[dict(start=0, end=len(padded))])
    return {
        NAME + ".wav": raw,
        "manifest.jsonl": encode(case),
        "bounds.jsonl": encode(event),
    }, dict(**case, start=0, end=len(padded), clip=0, pcm_f32le_sha256=sha(padded))


def _shadow(raw, expected):
    data = stage.record(raw, "we4_shadow")
    meta = {k: v for k, v in data.items() if k not in ("reads", "latency_ms")}
    delay = data["latency_ms"]
    require(
        encode(meta) == encode({k: v for k, v in expected.items() if k != "split"})
        and type(delay) in (int, float)
        and math.isfinite(delay)
        and delay > 0
        and type(data["reads"]) is list
        and len(data["reads"]) == 1
        and set(data["reads"][0]) == {"text"}
        and type(data["reads"][0]["text"]) is str,
        "we4_shadow",
    )
    return data["reads"][0]["text"], delay


def _parakeet(root, binary, pcm):
    files, expected = _fixture(pcm)
    with (
        stage.ks._directory(root) as parent,
        stage._scratch(root, parent) as (folder, node),
    ):
        for name, raw in files.items():
            stage.publish(folder / name, raw)
        out = folder / "reading.jsonl"
        env = {
            "NEXA_LAB_ASR": str(out),
            "NEXA_LAB_CAPTURE": str(folder / "bounds.jsonl"),
            "NEXA_LAB_BANK": str(folder),
            "NEXA_LAB_MODELS": str(root / "assets/models"),
            "ORT_DYLIB_PATH": str(root / "assets/lib/libonnxruntime.so"),
            "OMP_NUM_THREADS": "1",
            "OPENBLAS_NUM_THREADS": "1",
            "CUDA_VISIBLE_DEVICES": "",
        }
        require(exp.digest(binary) == VERIFIER, "we4_executable")
        proc = subprocess.run(
            [
                str(binary),
                "--exact",
                "--ignored",
                "synthetic_parakeet",
                "--test-threads=1",
            ],
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            timeout=90,
        )
        require(
            proc.returncode == 0
            and b"test result: ok. 1 passed; 0 failed;" in proc.stdout
            and os.path.samestat(node, stage.private(folder, folder=True))
            and all(stage.locked(folder / n, sha(f)) == f for n, f in files.items()),
            "we4_verifier",
        )
        return _shadow(stage.locked(out), expected)


def _trial(root, binary, pcm):
    shadow, elapsed = _parakeet(root, binary, pcm)
    model, stats = turbo.fa._model(root)
    pair = turbo.decode(model, turbo.fa._worker(), pcm)
    require(pair["reread_padding_ms"] == 320 and len(pair["reads"]) == 2, "we4_calls")
    primary, alternate = pair["reads"]
    timing = dict(
        verifier_ms=elapsed,
        first_ms=pair["latency_ms"],
        padded_ms=pair["reread_ms"],
        load=stats,
        gpu=turbo.fa._sample(),
    )
    return _score(primary, alternate, shadow), timing


def _score(primary, alternate, shadow):
    texts = [primary["text"], alternate["text"], shadow]
    transcribed = [measure.words(t) for t in texts]
    p, q = primary["no_speech_prob"], primary["avg_logprob"]
    require(
        all(type(x) in (int, float) and math.isfinite(x) for x in (p, q)), "we4_scores"
    )
    rows = {}
    for k, words in zip(("first", "padded", "verifier"), transcribed, strict=True):
        rows[k] = dict(
            initial=words[:1] == LITERAL[:1],
            verb="apaga" in words,
            object="luz" in words,
            exact=words == LITERAL,
            word_errors=measure.edits(LITERAL, words),
        )
    return dict(
        raw_sha256=sha(encode(texts)),
        words_sha256=sha(encode(transcribed)),
        primary_confident=0 <= p <= 0.03 and -0.50 <= q <= 0,
        equal=transcribed[0] == transcribed[2],
        **rows,
    )


def _identity(root, binary):
    stage.private(root, folder=True)
    require(
        binary.is_file()
        and binary.resolve() == binary
        and exp.digest(binary) == VERIFIER
        and exp.digest(exp.LAB / "WAKE_QUIET_READS.md") == PLAN
        and exp.digest(root / "assets/lib/libonnxruntime.so") == ep.ORT,
        "we4_inputs",
    )
    files = tdt.directory(root)
    require(
        all(exp.digest(files / k) == v for k, v in tdt.FILES.items()), "we4_weights"
    )
    return dict(
        source=exp.source()["git"],
        plan=PLAN,
        parakeet=tdt.FILES,
        ort=ep.ORT,
        executable=VERIFIER,
        build=ENGINE,
        weights=turbo.si.TURBO,
        packages=turbo.fa._packages(),
    ), turbo.si.weights(root)


def run(root: Path, binary: Path):
    identity = _identity(root, binary)
    pcm, inputs = _select(root)
    rows = []
    with acquisition._device(root):
        for _ in range(2):
            item, timing = _trial(root, binary, pcm)
            require(sha(pcm) == inputs["pcm_sha256"], "we4_changed")
            rows.append(dict(lexical=item, resources=timing))
    after, confirmed = _select(root)
    require(
        sha(after) == sha(pcm)
        and inputs == confirmed
        and _identity(root, binary) == identity,
        "we4_reverify",
    )
    body = encode(
        dict(
            schema="we4-conditional-asr-v1",
            synthetic_only=True,
            physical_actions_measured=False,
            production_authorized_by_report=False,
            independent_validation=False,
            configuration=identity[0],
            inputs=inputs,
            passes=rows,
            repeated=rows[0]["lexical"] == rows[1]["lexical"],
        )
    )
    stage.store_new(root, root / "we4-reads", {"result.json": body})
    return sha(body)
