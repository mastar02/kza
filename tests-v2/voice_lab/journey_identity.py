"""FJ1-R acquisition provenance. Structural checks do not replace external seals."""

import math
import re

import experiment as exp
import journey_asr_worker as worker
from experiment import require
from hybrid_run import encode, sha

# SHA-256 of canonical hybrid_run.encode mappings reconstructed from the
# original producer tree. Replay never needs that Git object or an old WT.
PRODUCER = "0529b5c3d15f0ded474cb554740f7fdbe365d3be"
SOURCE = "5741b076c1d2abaaf23645d1ad7d160b1e6d8231adcb2471102beeb9ed3ce0b8"
WORKER = "0d4aa72b895f9e0a3172a40f6158457bc457f63b3992a2b3f5266b44965386b5"
RELEASE = re.compile(
    r"target/release/(?:deps|build/nexa-brain/[0-9a-f]{16}/out)/voice_lab-[0-9a-f]{16}"
)
JOURNEY = re.compile(r"journey[A-Za-z0-9_]*\.py")
BASE = {
    "journey_asr.py",
    "journey_asr_worker.py",
    "journey_inputs.py",
    "journey_run.py",
}
RUNNERS = {p.relative_to(exp.ROOT).as_posix() for p in exp.RUNNERS}
LAB = "tests-v2/voice_lab/"
ML = "workers/nexa-ml/src/nexa_ml/"
SOURCES = {
    "config/nexa/nexa.toml",
    LAB + "journey_asr.py",
    LAB + "journey_asr_worker.py",
    *(
        ML + k + ".py"
        for k in (
            "audio",
            "config",
            "observability",
            "offline",
            "server",
            "slot",
            "whisper_slot",
            "pb/ml_pb2",
            "pb/ml_pb2_grpc",
        )
    ),
}
VERSION = re.compile(r"[0-9]+\.[0-9]+\.[0-9]+(?:(?:a|b|rc|\.post|\.dev)[0-9]+)*")


def digest(value):
    return type(value) is str and bool(re.fullmatch("[a-f0-9]{64}", value))


def revision(value):
    return type(value) is str and bool(re.fullmatch("[a-f0-9]{40}", value))


def _fields(obj, names):
    return type(obj) is dict and obj.keys() == set(names.split())


def source(obj):
    require(
        _fields(obj, "dirty git runners journey")
        and obj["dirty"] is False
        and revision(obj["git"])
        and type(obj["runners"]) is dict
        and obj["runners"].keys() == RUNNERS
        and all(digest(v) for v in obj["runners"].values())
        and type(obj["journey"]) is dict
        and BASE <= obj["journey"].keys()
        and all(
            type(k) is str and JOURNEY.fullmatch(k) and digest(v)
            for k, v in obj["journey"].items()
        ),
        "fj_source",
    )
    if obj["git"] == PRODUCER:
        require(sha(encode(obj)) == SOURCE, "fj_producer")


def binary(obj, test):
    require(
        _fields(obj, "git sha256 path test")
        and obj["test"] == test
        and revision(obj["git"])
        and digest(obj["sha256"])
        and type(obj["path"]) is str
        and RELEASE.fullmatch(obj["path"]),
        "fj_binary",
    )


def native(obj, clock):
    require(
        _fields(
            obj, "wall_ns clock cpu_user_s cpu_sys_s child_peak_rss_kib stdout_sha256"
        )
        and obj["clock"] == clock
        and digest(obj["stdout_sha256"])
        and all(
            type(obj[k]) is int and obj[k] > 0
            for k in ("wall_ns", "child_peak_rss_kib")
        )
        and all(
            type(obj[k]) is float and math.isfinite(obj[k]) and obj[k] >= 0
            for k in ("cpu_user_s", "cpu_sys_s")
        ),
        "fj_measurement",
    )


def asr(obj, producer):
    require(
        _fields(
            obj,
            "model_id device compute_type weights environment packages sources slot "
            "max_pending vad_filter language default_beam max_audio_seconds",
        )
        and obj["model_id"] == worker.MODEL
        and obj["device"] == "cuda:0"
        and obj["compute_type"] == "float16"
        and obj["slot"] == "stt-command"
        and obj["language"] == "es"
        and obj["vad_filter"] is False
        and type(obj["max_pending"]) is int
        and 1 <= obj["max_pending"] <= 256
        and type(obj["default_beam"]) is int
        and 1 <= obj["default_beam"] <= 10
        and type(obj["max_audio_seconds"]) is float
        and 1.0 <= obj["max_audio_seconds"] <= 600.0
        and obj["environment"] == worker.ENV
        and encode(obj["weights"]) == encode(worker.si.TURBO),
        "fj_asr_identity",
    )
    versions = obj["packages"]
    require(
        type(versions) is dict
        and versions.keys()
        == {*worker.nbest.PINS, "grpcio", "protobuf", "numpy", "tokenizers"}
        and worker.nbest.PINS.items() <= versions.items()
        and all(
            type(v) is str and len(v) <= 64 and VERSION.fullmatch(v)
            for v in versions.values()
        ),
        "fj_asr_packages",
    )
    hashes = obj["sources"]
    require(
        type(hashes) is dict
        and hashes.keys() == SOURCES
        and all(digest(v) for v in hashes.values())
        and hashes[worker.nbest.WORKER] == worker.si.RUNNERS[worker.nbest.WORKER]
        and hashes[worker.nbest.WORKER] == producer["runners"][worker.nbest.WORKER]
        and all(
            hashes[LAB + k] == producer["journey"][k]
            for k in ("journey_asr.py", "journey_asr_worker.py")
        ),
        "fj_asr_sources",
    )
    if producer["git"] == PRODUCER:
        # Frozen config template and MlConfig defaults, without reading any
        # installed settings. The explicit beam in COMMAND itself is 5.
        require(
            sha(encode(hashes)) == WORKER
            and (obj["max_pending"], obj["default_beam"], obj["max_audio_seconds"])
            == (8, 1, 120.0),
            "fj_asr_producer",
        )
