"""VD54-B. Fixed synthetic prompts only, CPU inference with no cloned voice."""

from importlib import metadata
import os
from pathlib import Path
import random
import re
import resource
import sys
import time

import numpy as np

import experiment as exp
from experiment import require
from hybrid_run import encode, sha
import profile_stage as store
import voice_design_matrix as matrix

PLAN = "331d21dbc14b82b92057db8dd7ec5c70cebb068454be7a050cf056e226ed27b9"
MATRIX = "10656e57cc432286417768ff5589e41d1ad3b04a389fb0e000d452d37d59c0a4"
ASSETS = "aa2df18cdf18fdcabf2fdeb4f25dc3c9af8d6be521fc87fcdda17cfefdc3d099"
ENV = "12465f61bbea1b84791c8d28b02c496749694fc6ad5cf9f49953f4643d762bc1"
PIN = re.compile("[0-9a-f]{64}")
MODEL = "Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign"
REVISION = "5ecdb67327fd37bb2e042aab12ff7391903235d3"
PACKAGES = {
    "torch": "2.11.0+cpu",
    "torchaudio": "2.11.0+cpu",
    "numpy": "2.3.5",
    "qwen-tts": "0.1.1",
    "transformers": "4.57.3",
    "accelerate": "1.12.0",
}
PASSES = ("forward", "reverse")
LIMIT, HZ, STEP, EOS = 120, 24_000, 1920, 2150
EXPECTED = [
    "config.json",
    "generation_config.json",
    "merges.txt",
    "model.safetensors",
    "preprocessor_config.json",
    "speech_tokenizer/config.json",
    "speech_tokenizer/configuration.json",
    "speech_tokenizer/model.safetensors",
    "speech_tokenizer/preprocessor_config.json",
    "tokenizer_config.json",
    "vocab.json",
]


def assignments(order):
    rows = matrix.cases()
    require(
        order in PASSES and len(rows) == 120 and sha(encode(rows)) == MATRIX,
        "vd54_schedule",
    )
    return rows if order == "forward" else rows[::-1]


def check_files(root):
    """The pinned inventory contains the hashes of every file, including both weight sets."""
    store.private(root, folder=True)
    base = root / "assets" / "qvd54"
    for p in (base.parent, base, base / "speech_tokenizer"):
        store.private(p, folder=True)
    actual = {p.relative_to(base).as_posix() for p in base.rglob("*")}
    require(actual == set(EXPECTED) | {"speech_tokenizer"}, "vd54_files")
    raw = store.locked(root / "qvd54.sha256", ASSETS)
    for name, line in zip(EXPECTED, raw.decode("ascii").splitlines(), strict=True):
        digest, mark, rel = line.partition("  ")
        require(
            PIN.fullmatch(digest) and mark and rel == "assets/qvd54/" + name,
            "vd54_manifest",
        )
        asset = base / name
        first = store.private(asset)
        require(exp.digest(asset) == digest, "vd54_weight")
        last = store.private(asset)
        require(
            os.path.samestat(first, last) and first.st_ctime_ns == last.st_ctime_ns,
            "vd54_changed",
        )
    return base


def recipe(order):
    lab = exp.LAB
    require(
        exp.digest(lab / "VOICE_DESIGN.md") == PLAN and order in PASSES, "vd54_plan"
    )
    return dict(
        schema="nexa-synthetic-vd54-v1",
        synthetic_only=True,
        production_authorized_by_report=False,
        physical_actions_measured=False,
        independent_validation=False,
        model=MODEL,
        revision=REVISION,
        plan=PLAN,
        files=ASSETS,
        matrix=MATRIX,
        environment=ENV,
        versions=PACKAGES,
        threads=4,
        interop=1,
        dtype="bfloat16",
        attention="sdpa",
        sampling=dict(do_sample=True, subtalker_dosample=True, max_new_tokens=LIMIT),
        order=order,
        rate=HZ,
        format="mono-f32le",
        step=STEP,
        eos=EOS,
        source={
            s: exp.digest(lab / s)
            for s in (
                "voice_design_run.py",
                "voice_design_matrix.py",
                "VOICE_DESIGN_MATRIX.md",
            )
        },
    )


def measure(raw, stop):
    require(
        type(raw) is bytes and len(raw) % 4 == 0 and len(raw) <= LIMIT * STEP * 4,
        "vd54_size",
    )
    a = np.frombuffer(raw, dtype="<f4")
    require(
        type(stop) is list
        and len(stop) == 2
        and all(type(x) is int for x in stop)
        and 1 <= stop[0] <= LIMIT
        and 0 <= stop[1] < 3072
        and a.size == (stop[0] - 1) * STEP
        and np.isfinite(a).all(),
        "vd54_geometry",
    )
    peak = float(np.abs(a).max(initial=0))
    rms = float(np.sqrt(np.mean(a.astype(np.float64) ** 2))) if a.size else 0.0
    status = "ok"
    if stop[1] != EOS:
        require(stop[0] == LIMIT, "vd54_stop")
        status = "truncated"
    elif not peak:
        status = "silent"
    return dict(
        sha256=sha(raw),
        samples=a.size,
        stop=stop,
        peak=peak,
        rms=rms,
        rails=int(np.count_nonzero(np.abs(a) >= 1.0)),
        status=status,
    )


def _offline():
    def closed(event, _args):
        if event in ("socket.connect", "socket.getaddrinfo"):
            raise RuntimeError("offline")

    sys.addaudithook(closed)


def _model(folder):
    require(all(metadata.version(k) == v for k, v in PACKAGES.items()), "vd54_versions")
    for k, v in [
        ("CUDA_VISIBLE_DEVICES", ""),
        ("HF_HUB_OFFLINE", "1"),
        ("TRANSFORMERS_OFFLINE", "1"),
    ]:
        require(os.environ.get(k) == v, "vd54_offline")
    _offline()
    import torch
    from qwen_tts import Qwen3TTSModel

    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    require(not torch.cuda.is_available(), "vd54_cpu")
    net = Qwen3TTSModel.from_pretrained(
        str(folder),
        device_map="cpu",
        dtype=torch.bfloat16,
        attn_implementation="sdpa",
        local_files_only=True,
    )
    require(
        net.model.tts_model_type == "voice_design" and not net.model.training,
        "vd54_mode",
    )
    events = []
    generate = net.model.talker.generate

    def inspected(*args, **kwargs):
        require(
            kwargs["eos_token_id"] == EOS and kwargs["max_new_tokens"] == LIMIT,
            "vd54_config",
        )
        answer = generate(*args, **kwargs)
        seq = answer.sequences
        require(
            seq.device.type == "cpu"
            and seq.ndim == 2
            and seq.shape[0] == 1
            and seq.shape[1] > 0
            and not (seq[0, :-1] == EOS).any(),
            "vd54_sequence",
        )
        events.append([int(seq.shape[1]), int(seq[0, -1])])
        return answer

    net.model.talker.generate = inspected

    @torch.inference_mode()
    def synth(c):
        random.seed(c["seed"])
        torch.manual_seed(c["seed"])
        np.random.seed(c["seed"])
        signals, hz = net.generate_voice_design(
            text=c["text"],
            language=c["language"],
            instruct=c["instruction"],
            max_new_tokens=LIMIT,
            do_sample=True,
            subtalker_dosample=True,
        )
        require(len(events) == len(signals) == 1 and hz == HZ, "vd54_call")
        a = signals[0]
        require(a.ndim == 1 and a.dtype == np.dtype("<f4"), "vd54_samples")
        return a.tobytes(), events.pop()

    return synth


def _row(c, raw, stop, stats):
    require(
        type(stats) is dict
        and set(stats) == {"wall_ns", "cpu_ns", "peak_kib"}
        and all(type(x) is int and 0 < x < 2**53 for x in stats.values()),
        "vd54_clock",
    )
    return dict(id=c["id"], **measure(raw, stop), cost=stats)


def _path(root, order):
    require(type(order) is str and order in PASSES, "vd54_pass")
    return root / ("vd54-native-" + order)


def create(root, order):
    out = _path(root, order)
    cases = assignments(order)
    identity = recipe(order)
    store.locked(root / "qvd54-cpu.lock", ENV)
    folder = check_files(root)
    with store.pending(root, out) as tmp:
        t = time.monotonic_ns()
        synth = _model(folder)
        load_ns = time.monotonic_ns() - t
        rows = []
        for i, c in enumerate(cases):
            wall, cpu = time.monotonic_ns(), time.process_time_ns()
            raw, stop = synth(c)
            cost = dict(
                wall_ns=time.monotonic_ns() - wall,
                cpu_ns=time.process_time_ns() - cpu,
                peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            )
            row = _row(c, raw, stop, cost)
            # All usable and failed waveforms are accounted for. No second draw.
            if raw:
                dst = tmp / (c["id"] + ".f32")
                store.publish(dst, raw)
                store.locked(dst, row["sha256"])
            rows.append(row)
            if (i + 1) % 5 == 0:
                print("VD54", i + 1, flush=True)
        require(
            recipe(order) == identity and check_files(root) == folder, "vd54_changed"
        )
        blob = encode(dict(**identity, load_ns=load_ns, rows=rows))
        store.publish(tmp / "index.json", blob)
        verify_at(tmp, order, sha(blob))
    return sha(blob)


def verify_at(folder, order, pin):
    store.private(folder, folder=True)
    require(type(pin) is str and PIN.fullmatch(pin), "vd54_pin")
    data = store.locked(folder / "index.json", pin)
    doc = store.record(data, "vd54_record")
    require(
        type(doc) is dict
        and type(doc.get("rows")) is list
        and len(doc["rows"]) == 120
        and type(doc.get("load_ns")) is int
        and 0 < doc["load_ns"] < 2**53,
        "vd54_inventory",
    )
    names = {"index.json"}
    rebuilt = []
    result = []
    for c, row in zip(assignments(order), doc["rows"], strict=True):
        name = c["id"] + ".f32"
        raw = b""
        if row["samples"]:
            names.add(name)
            raw = store.locked(folder / name, row["sha256"])
        checked = _row(c, raw, row["stop"], row["cost"])
        rebuilt.append(checked)
        result.append(
            (c, np.frombuffer(raw, dtype="<f4") if checked["status"] == "ok" else None)
        )
    require(
        {p.name for p in folder.iterdir()} == names
        and encode(dict(**recipe(order), load_ns=doc["load_ns"], rows=rebuilt)) == data,
        "vd54_rebuild",
    )
    return result if order == "forward" else result[::-1]


def load(root, pin, order="forward"):
    store.private(root, folder=True)
    return verify_at(_path(root, order), order, pin)


def main():
    parser = exp.Parser(allow_abbrev=False)
    parser.add_argument("root", type=Path)
    parser.add_argument("--order", choices=PASSES, required=True)
    parser.add_argument("--verify")
    a = parser.parse_args()
    os.umask(0o077)
    if a.verify is None:
        pin = create(a.root, a.order)
    else:
        pin = a.verify
        load(a.root, pin, a.order)
    print(pin)


if __name__ == "__main__":
    main()
