"""WN6. Encode only sealed WN5 synthetic endpoints with the Spanish char model."""

from collections import Counter
from dataclasses import replace
import math
import os
from pathlib import Path
import re
import resource
import signal
import sys
import time

import numpy as np

import experiment as exp
from experiment import require
from hybrid_run import encode, sha
import initial_ctc as char
import measure
import profile_stage as store
import wake_complete_fit as old

PLAN = "c4eb8128e31c31244e45dc7a8e1f556e19e54739b5fa6ce91f712b0240662a3a"
BANK = "6018c77bf6b5ebd1d7d7810d17fd369db6dd7c25c770851d0430daeadf93770d"
INVENTORY = "d209f45665b6599f014813c82578850179b49b1801fdf73b876a7073147109c4"
WN5 = "860e8f536c1f510ac77e87ad5a44a94336af85a96d053b5ca4ca9bcd28dc4a18"
PINS = char.PINS["char"]
WIDTH, BLOCK = 41, 64
GROUPS = ("train", "held")
REPORT = "index.json"
BINS = ("wn6-cache1", "wn6-cache2")
TOTAL = 7884


def source():
    require(
        exp.digest(exp.LAB / "WAKE_POSTERIOR.md") == PLAN
        and sha(encode(old.source())) == WN5
        and char.BLANK == 0,
        "wn6_plan",
    )
    return dict(
        plan=PLAN,
        inputs=WN5,
        encoder=PINS,
        files={
            f: exp.digest(exp.LAB / (f + ".py"))
            for f in ("wake_posterior_cache", "initial_ctc", "profile_stage", "measure")
        },
    )


def paths(root):
    files = {k: root / "assets" / "char" / k for k in PINS}
    require(
        all(exp.digest(v) == PINS[k] for k, v in files.items())
        and exp.digest(root / "assets/models/vad/silero_vad.onnx")
        == old.data.old.front.hf.VAD,
        "wn6_assets",
    )
    return files


def engine(root):
    require(
        os.environ.get("CUDA_VISIBLE_DEVICES") == ""
        and os.environ.get("HF_HUB_OFFLINE") == "1"
        and np.__version__ == old.base.VERSIONS["numpy"],
        "wn6_runtime",
    )
    run = {}
    m = char.Engine("char", paths(root), 2, run)
    require(
        m.width == WIDTH and run["runtime"]["onnxruntime"] == old.data.old.front.ORT,
        "wn6_ort",
    )
    return m.session, run["runtime"]


def _prob(x, steps):
    require(
        type(x) is np.ndarray
        and x.dtype == np.dtype("<f4")
        and x.flags.c_contiguous
        and x.shape == (steps, WIDTH)
        and 1 <= steps <= 512
        and np.isfinite(x).all()
        and x.min() >= 0
        and x.max() <= 1
        and (np.abs(x.sum(axis=1, dtype=np.float64) - 1) <= 2e-5).all(),
        "wn6_probability",
    )


def posterior(session, clip):
    """Same f32 conditioning as char.Engine. No CTC collapse or decoding."""
    require(
        type(clip) is np.ndarray
        and clip.dtype == np.float32
        and clip.ndim == 1
        and 0
        < len(clip)
        <= old.data.F * (old.data.endpoint.BUDGET + old.data.old.front.BEFORE)
        and len(clip) % old.data.F == 0
        and np.isfinite(clip).all()
        and clip.min() >= -1
        and clip.max() < 1
        and np.array_equal((clip * 32768).astype(np.int16) / 32768.0, clip),
        "wn6_clip",
    )
    steps = char.steps(len(clip))
    x = (clip - clip.mean()) / np.sqrt(clip.var() + np.float32(1e-7))
    result = session.run(["logits"], {"input_values": x[None, :]})
    require(isinstance(result, (list, tuple)) and len(result) == 1, "wn6_output")
    y = result[0]
    require(
        type(y) is np.ndarray
        and y.dtype == np.float32
        and y.shape == (1, steps, WIDTH)
        and np.isfinite(y).all(),
        "wn6_logits",
    )
    probs = y[0].astype(np.float64, order="C")
    probs -= probs.max(axis=1, keepdims=True)
    np.exp(probs, out=probs)
    probs /= probs.sum(axis=1, keepdims=True)
    out = probs.astype("<f4")
    _prob(out, steps)
    return out


def upstream(root):
    old.base.bank(root)
    old.bank.verified(root, BANK, old.GENERATOR)


def original(root):
    split = old.data.prepare(root, BANK, old.GENERATOR)
    require(sha(encode(split.inventory)) == INVENTORY, "wn6_baseline")
    return split


def _clips(session, split, entries):
    schedule = []
    slots = []
    offsets = Counter()
    held = []
    pins = set()
    for src, i, part, role, label, pcm in entries:
        tr, clip = old.data.endpoint.window(session, pcm, fit=True)
        pin = None
        if clip is not None:
            pin = sha(clip.astype("<f4", copy=False).tobytes())
            pins.add(pin)
            offset = offsets[part]
            items = getattr(split, part)
            require(
                offset < len(items)
                and label == items[offset][1]
                and np.array_equal(old.data.features(clip), items[offset][0]),
                "wn6_align",
            )
            if part == "held":
                held.append(offset)
            slots.append((part, offset, pin, clip))
            offsets[part] += 1
        elif part == "held":
            held.append(None)
        schedule.append([src, i, part, role, label, sha(pcm), tr, pin])
    require(
        sha(encode(schedule)) == split.inventory["schedule_sha256"]
        and pins == split.windows
        and len(slots) == len(split.train) + len(split.held)
        and len(held) == len(split.diagnostics)
        and all(
            (pos is None and x is None) or (pos is not None and x is split.held[pos][0])
            for pos, (_, _, _, x) in zip(held, split.diagnostics, strict=True)
        ),
        "wn6_schedule",
    )
    return slots


def _format(slots, values):
    require(len(slots) == len(values) and len(slots) > 0, "wn6_count")
    parts = {k: set() for k in GROUPS}
    files = {}
    manifest = []
    for start in range(0, len(slots), BLOCK):
        rows = []
        body = bytearray()
        for (group, offset, clip_pin, clip), v in zip(
            slots[start : start + BLOCK], values[start : start + BLOCK], strict=True
        ):
            steps = char.steps(len(clip))
            _prob(v, steps)
            raw = v.tobytes()
            digest = sha(raw)
            parts[group].add(digest)
            rows.append([group, offset, clip_pin, steps, digest])
            body.extend(raw)
        key = f"steps-{start:04}.f32le"
        files[key] = bytes(body)
        manifest.append([key, sha(files[key]), rows])
    require(parts["train"].isdisjoint(parts["held"]), "wn6_overlap")
    return files, manifest


def _load(folder, slots, report):
    features = []
    pairs = report["frames"]
    names = {REPORT}
    for start in range(0, len(slots), BLOCK):
        key = f"steps-{start:04}.f32le"
        names.add(key)
        raw = store.locked(folder / key)
        cursor = 0
        for _, _, _, clip in slots[start : start + BLOCK]:
            steps = char.steps(len(clip))
            n = steps * WIDTH * 4
            require(cursor + n <= len(raw), "wn6_short")
            features.append(
                np.frombuffer(
                    raw, dtype="<f4", count=steps * WIDTH, offset=cursor
                ).reshape(steps, WIDTH)
            )
            cursor += n
        require(cursor == len(raw), "wn6_extra")
    require({p.name for p in folder.iterdir()} == names, "wn6_names")
    _, actual = _format(slots, features)
    require(encode(pairs) == encode(actual), "wn6_links")
    return features


def _cold(root):
    split = original(root)
    entries = old.data._entries(
        old.base.bank(root), old.bank.verified(root, BANK, old.GENERATOR)
    )
    slots = _clips(old.data.old.front.engine(root), split, entries)
    require(len(slots) == TOTAL, "wn6_coverage")
    return split, slots


def _report(idx, git, inputs, runtime, frames, timing):
    require(
        type(git) is str
        and re.fullmatch("[a-f0-9]{40}", git)
        and type(idx) is int
        and idx in (1, 2),
        "wn6_receipt",
    )
    require(
        type(timing) is dict
        and timing.keys() == {"rss_kib", "n", "p50", "p95", "p99"}
        and type(timing["rss_kib"]) is int
        and timing["rss_kib"] > 0
        and type(timing["n"]) is int
        and timing["n"] == TOTAL,
        "wn6_cost",
    )
    q = [timing[k] for k in ("p50", "p95", "p99")]
    require(
        all(type(v) in (float, int) and math.isfinite(v) and v >= 0 for v in q)
        and q == sorted(q),
        "wn6_quantiles",
    )
    return encode(
        dict(
            schema="nexa-synthetic-wn6-posterior-v1",
            synthetic_only=True,
            production_authorized=False,
            independent_validation=False,
            replica=idx,
            reversed=idx == 2,
            producer=git,
            source=inputs,
            bank=BANK,
            inventory=INVENTORY,
            runtime=runtime,
            frames=frames,
            semantic_sha256=sha(encode(frames)),
            performance=timing,
        )
    )


def _bind(split, slots, features):
    groups = {k: [] for k in GROUPS}
    for (part, offset, _, _), x in zip(slots, features, strict=True):
        require(len(groups[part]) == offset, "wn6_offset")
        groups[part].append((x, getattr(split, part)[offset][1]))
    it = iter(groups["held"])
    diagnostics = []
    for src, role, label, x in split.diagnostics:
        feature = None
        if x is not None:
            value = next(it, None)
            require(value is not None and value[1] == label, "wn6_label")
            feature = value[0]
        diagnostics.append((src, role, label, feature))
    require(
        next(it, None) is None
        and len(groups["train"]) == len(split.train)
        and len(groups["held"]) == len(split.held),
        "wn6_rows",
    )
    return replace(split, diagnostics=diagnostics, **groups)


def _read(root, idx, digest, git, inputs, runtime, slots):
    folder = root / BINS[idx - 1]
    store.private(folder, folder=True)
    body = store.locked(folder / REPORT, old.pin(digest))
    r = store.record(body, "wn6_read")
    require(
        body == _report(idx, git, inputs, runtime, r["frames"], r["performance"]),
        "wn6_record",
    )
    values = _load(folder, slots, r)
    return values, r["semantic_sha256"]


def verified(root, pins, git, *, replica=1):
    require(
        type(replica) is int
        and replica in (1, 2)
        and type(pins) in (list, tuple)
        and len(pins) == 2,
        "wn6_pair",
    )
    store.private(root, folder=True)
    inputs = source()
    _, runtime = engine(root)
    split, slots = _cold(root)
    a, seal = _read(root, 1, pins[0], git, inputs, runtime, slots)
    b, other = _read(root, 2, pins[1], git, inputs, runtime, slots)
    require(
        seal == other
        and all(x.tobytes() == y.tobytes() for x, y in zip(a, b, strict=True)),
        "wn6_drift",
    )
    for name, pin in zip(BINS, pins, strict=True):
        store.locked(root / name / REPORT, pin)
    paths(root)
    require(inputs == source(), "wn6_code")
    return _bind(split, slots, a if replica == 1 else b), seal


def run(root, idx):
    store.private(root, folder=True)
    folder = root / BINS[idx - 1]
    require(not os.path.lexists(folder), "wn6_occupied")
    git = exp.source()
    inputs = source()
    session, runtime = engine(root)
    _, slots = _cold(root)
    values = [None] * len(slots)
    costs = []
    for i in range(len(slots)) if idx == 1 else reversed(range(len(slots))):
        clip = slots[i][-1]
        begin = time.perf_counter_ns()
        values[i] = posterior(session, clip)
        costs.append((time.perf_counter_ns() - begin) / 1e6)
        if len(costs) % 256 == 0:
            print("extracted", len(costs), file=sys.stderr, flush=True)
    files, frames = _format(slots, values)
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    timing = measure.percentiles(costs)
    timing["rss_kib"] = rss // 1024 if sys.platform == "darwin" else rss
    report = _report(idx, git["git"], inputs, runtime, frames, timing)
    digest = sha(report)
    upstream(root)
    paths(root)
    require(git == exp.source() and inputs == source(), "wn6_changed")
    store.store_new(root, folder, {**files, REPORT: report})
    _, seal = _read(root, idx, digest, git["git"], inputs, runtime, slots)
    require(seal == sha(encode(frames)), "wn6_saved")
    return digest


def main(argv=None):
    p = exp.Parser(description=__doc__, allow_abbrev=False)
    p.add_argument("root", type=Path)
    p.add_argument("--producer")
    m = p.add_mutually_exclusive_group(required=True)
    m.add_argument("--replica", type=int, choices=(1, 2))
    m.add_argument("--verify", nargs=2)
    args = p.parse_args(argv)
    os.umask(0o077)
    try:
        require((args.verify is None) == (args.producer is None), "wn6_args")
        if args.verify is None:
            print(run(args.root, args.replica))
        else:
            _, seal = verified(args.root, args.verify, args.producer)
            print(seal)
    except (Exception, KeyboardInterrupt) as e:
        safe = isinstance(e, exp.Invalid) and re.fullmatch(
            r"wn6_[a-z0-9_]{1,32}", str(e)
        )
        print(str(e) if safe else "wn6_failed", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, exp.terminate)
    sys.exit(main())
