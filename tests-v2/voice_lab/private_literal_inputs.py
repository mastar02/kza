"""WN10-I. Bind both CTC versions to the exact synthetic WN9 windows."""

from pathlib import Path
import os
import resource
import signal
import sys

import numpy as np

import experiment as exp
from experiment import require
from hybrid_run import encode, sha
import profile_stage as store
import wake_literal_cache as prior

PLAN = "6ed2cbcbc7f74414c938f80edbbe1d8f910d8f18ae7d06cbda83dbf8a0a4ccc7"
PRODUCER = "77a9d41cdc6f63de9b05d4522464e70ea5a2e82f"
PINS = (
    "f65a894dd6334bd6be07d0ae87f29df47a2df0a3aa6de9358ea2979e9bff27d7",
    "33f39ab07ed71a26526b2cdf669b75ebb5a982242eef81df36041763f809ac75",
)
SIGNATURE = "ee6892eadeaf194a8935970026589037a5698ebd59db30d94ba55a2fe7684885"
FOLDER = "wn10-synthetic"
BLOCK = 48
SIZE = 2567
INDEX = "index.json"


def source():
    require(
        exp.digest(exp.LAB / "PRIVATE_LITERAL.md") == PLAN and SIZE == prior.SIZE,
        "wn10_plan",
    )
    return dict(plan=PLAN, reader=exp.digest(Path(__file__)), prior=prior.source())


def _index(root, i):
    require(type(i) is int and i in (1, 2), "wn10_copy")
    raw = store.locked(prior._folder(root, i) / prior.INDEX, PINS[i - 1])
    data = store.record(raw, "wn10_index")
    require(
        data["producer"] == PRODUCER
        and data["replica"] == i
        and data["synthetic_only"] is True
        and data["agenda"] == prior.AGENDA
        and sha(encode(data["frames"])) == data["semantic_sha256"] == SIGNATURE
        and data["source"] == prior.source()
        and data["runtime"]["onnxruntime"] == "1.24.3",
        "wn10_original",
    )
    expected = [r for _, _, group in data["frames"] for r in group]
    require(len(expected) == SIZE, "wn10_size")
    return expected, data["runtime"]


def _check(slot, ref):
    part, n, pin, clip = slot
    require(prior.inputs.key(clip) == pin, "wn10_pcm")
    steps = prior.front.char.steps(len(clip))
    require(
        encode([part, n, pin, steps]) == encode(ref[:4])
        and len(clip) == 320 * (steps + 1)
        and 5120 <= len(clip) <= 112000,
        "wn10_link",
    )


def _record(slots, refs, origin):
    require(len(slots) == len(refs) == SIZE, "wn10_size")
    files = {}
    for start in range(0, SIZE, BLOCK):
        audio = bytearray()
        for k in range(start, min(SIZE, start + BLOCK)):
            _check(slots[k], refs[k])
            audio.extend((slots[k][3] * 32768).astype("<i2").tobytes())
        require(len(audio) <= store.LIMIT, "wn10_size")
        files[f"batch-{start:04}.s16le"] = bytes(audio)
    files[INDEX] = encode(
        dict(
            schema="wn10-synthetic-input-v1",
            source=origin,
            windows=SIZE,
            agenda=prior.AGENDA,
            replicas=PINS,
            semantic=SIGNATURE,
            synthetic_only=True,
            production_authorized=False,
            parts={k: sha(v) for k, v in files.items()},
        )
    )
    return files


def _decode(refs, read):
    require(len(refs) == SIZE, "wn10_size")
    slots = []
    for start in range(0, SIZE, BLOCK):
        audio = read(f"batch-{start:04}.s16le")
        offset = 0
        for ref in refs[start : start + BLOCK]:
            part, n, pin, steps, _ = ref
            require(type(steps) is int and 1 <= steps <= 512, "wn10_steps")
            end = offset + 640 * (steps + 1)
            require(end <= len(audio), "wn10_truncated")
            clip = np.frombuffer(audio[offset:end], dtype="<i2").astype(
                "<f4"
            ) / np.float32(32768)
            clip.setflags(write=False)
            slot = part, n, pin, clip
            _check(slot, ref)
            slots.append(slot)
            offset = end
        require(offset == len(audio), "wn10_trailing")
    return slots


def produce(root):
    before = exp.source()
    origin = source()
    refs, _ = _index(root, 1)
    bank, _, key = prior.verified(root, list(PINS), PRODUCER)
    require(key == SIGNATURE, "wn10_unverified")
    files = _record(bank.slots, refs, origin)
    require(before == exp.source() and origin == source(), "wn10_changed")
    store.store_new(root, root / FOLDER, files)
    return sha(files[INDEX])


def verified(root, pin, i):
    """No model imports. Check every sample and both original CTC streams."""
    store.private(root, folder=True)
    out = root / FOLDER
    store.private(out, folder=True)
    raw = store.locked(out / INDEX, prior.front.old.pin(pin))
    origin = source()
    refs, _ = _index(root, i)
    slots = _decode(refs, lambda name: store.locked(out / name))
    expected = _record(slots, refs, origin)
    require(
        raw == expected[INDEX] and {p.name for p in out.iterdir()} == expected.keys(),
        "wn10_manifest",
    )
    # Both copies and the frozen agenda bind the PCM and posteriors, independently
    # of the new receipt. Never import ORT 1.24 and ORT 1.32 into one interpreter.
    values = None
    for j, seal in enumerate(PINS, 1):
        frozen, env = _index(root, j)
        key, blocks = prior._inspect(
            prior._folder(root, j), seal, slots, (PRODUCER, origin["prior"], env, j)
        )
        require(key == SIGNATURE and encode(frozen) == encode(refs), "wn10_divergence")
        if i == j:
            values = blocks
    require(
        values is not None
        and store.locked(out / INDEX, pin) == raw
        and source() == origin,
        "wn10_changed",
    )
    return slots, values


def main(argv=None):
    p = exp.Parser(allow_abbrev=False)
    p.add_argument("root", type=Path)
    p.add_argument("--verify")
    args = p.parse_args(argv)
    try:
        if args.verify is None:
            print(produce(args.root))
        else:
            for i in (1, 2):
                verified(args.root, args.verify, i)
            print(args.verify)
    except Exception:
        print("wn10_inputs_failed", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    os.umask(0o077)
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    signal.signal(signal.SIGTERM, exp.terminate)
    sys.exit(main())
