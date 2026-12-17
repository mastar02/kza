"""WN13-I. Restore only the ordered, signed synthetic GR5 delivery intervals."""

import json
import os
from pathlib import Path
import re
import resource
import signal
import sys

import numpy as np

import experiment as exp
from experiment import Invalid, require
from hybrid_run import encode, sha
import whisper_lateral_cache as wla

gr = wla.gr
store = gr.stage
INDEX = "wn13-inputs.json"
FRAMES = 22158
COPIES = (gr.inputs.BANK, "ba15-bank-b")
_DIGEST = re.compile("[a-f0-9]{64}")


def source():
    """Module digests, independent of the importing reader's later Git commit."""
    lab = Path(__file__).resolve().parent
    ba = gr.inputs.bank
    modules = (
        wla,
        wla.inputs,
        gr,
        gr.cpu,
        gr.reads,
        gr.inputs,
        gr.inputs.cache,
        gr.inputs.live.stream,
        gr.inputs.evidence,
        ba,
        ba.io,
        ba.ea,
        ba.ea.fw,
        ba.ea.piper,
        ba.corpus,
        ba.measure,
        gr.ep,
        store,
        exp,
        *(sys.modules[f.__module__] for f in (encode, store.read, store.parse)),
    )
    require(
        wla.plan() == lab == exp.LAB
        and wla.inputs.gr is gr
        and ba.stage is store
        and exp.digest(lab / "GRANITE_CTC.md") == gr.PLAN
        and exp.digest(lab / "ADDRESSED_READS.md") == gr.reads.PLAN
        and exp.digest(ba.DOC) == ba.PROTOCOL,
        "wn13_origin",
    )
    paths = [Path(m.__file__) for m in modules]
    paths.extend((Path(__file__), lab / "LITERAL_DELIVERY_INPUTS.md"))
    require(
        all(p == lab / p.name and p.is_file() and not p.is_symlink() for p in paths),
        "wn13_paths",
    )
    return dict(
        modules={p.name: exp.digest(p) for p in paths},
        producer=gr.PRODUCER,
        acquisition=gr.READS,
        summary=gr.SUMMARY,
        granite=gr.PLAN,
        lateral=wla.PLAN,
        addressed=gr.reads.PLAN,
        catalog=gr.INTERVALS,
        manifest=gr.inputs.MANIFEST,
        recipe=ba.RECIPE,
        waves=gr.inputs.CASES,
        wave_frames=gr.inputs.FRAMES,
    )


def manifest(keys, pcm):
    """The producer may apply exactly this projection to its own ordered bank."""
    require(
        type(keys) is type(pcm) is list
        and len(keys) == len(pcm) == gr.COUNT
        and all(type(k) is str and _DIGEST.fullmatch(k) for k in keys)
        and len(set(keys)) == gr.COUNT
        and gr.cpu.STEP == 1280,
        "wn13_count",
    )
    rows = []
    for key, x in zip(keys, pcm, strict=True):
        require(
            type(x) is np.ndarray
            and x.dtype == np.dtype("<f4")
            and x.ndim == 1
            and x.flags.c_contiguous
            and len(x) > 0
            and len(x) % gr.cpu.STEP == 0
            and sha(x) == key
            and np.isfinite(x).all()
            and x.min() >= -1
            and x.max() < 1,
            "wn13_signal",
        )
        # S16 conversion produces positive zero, including in silent frames.
        scaled = x * np.float32(32768)
        require(
            np.array_equal(scaled, np.rint(scaled))
            and not np.any((x == 0) & np.signbit(x)),
            "wn13_s16",
        )
        rows.append([key, len(x)])
    require(sum(n for _, n in rows) == FRAMES * gr.cpu.STEP, "wn13_frames")
    return dict(
        format="<f4",
        rate=16000,
        channels=1,
        frame=gr.cpu.STEP,
        frames=FRAMES,
        intervals=len(rows),
        rows=rows,
        keys_sha256=sha(encode(keys)),
        rows_sha256=sha(encode(rows)),
    )


def _catalog(raw):
    require(type(raw) is bytes and sha(raw) == gr.INTERVALS, "wn13_catalog")
    try:
        rows = json.loads(raw)
    except (ValueError, RecursionError):
        raise Invalid("wn13_catalog") from None
    require(
        type(rows) is list
        and len(rows) == gr.COUNT
        and encode(rows) == raw
        and all(
            type(r) is list
            and len(r) == 4
            and type(r[0]) is str
            and type(r[1]) is type(r[2]) is int
            and type(r[3]) is str
            and _DIGEST.fullmatch(r[3])
            for r in rows
        )
        and len({(k, a, b) for k, a, b, _ in rows})
        == len({d for *_, d in rows})
        == gr.COUNT,
        "wn13_rows",
    )
    return rows


def _views(signal, spans):
    """Share immutable bytes only over the union of published intervals."""
    groups = []
    for a, b, i in sorted(spans):
        if not groups or groups[-1][1] < a:
            groups.append([a, b, []])
        group = groups[-1]
        group[1] = max(group[1], b)
        group[2].append((a, b, i))
    for lo, hi, members in groups:
        content = signal[lo:hi].tobytes()
        for a, b, i in members:
            yield (
                i,
                np.frombuffer(content, dtype="<f4", count=b - a, offset=(a - lo) * 4),
            )


def _restore(root, raw):
    # WLA3.restore also loads two training inventories to measure lexical
    # overlap. Here only the GR5 schedule and the two BA15 replicas apply.
    rows = _catalog(raw)
    cases = gr.inputs._cases(root)
    pcm = [None] * len(rows)
    cursor = 0
    for k, case in cases.items():
        spans = []
        while cursor < len(rows) and rows[cursor][0] == k:
            _, a, b, _ = rows[cursor]
            wla.inputs._interval(case, a, b)
            spans.append((a, b, cursor))
            cursor += 1
        if not spans:
            continue
        require(len(spans) <= len(gr.reads.ARMS) and k == case["id"], "wn13_spans")
        name = k + ".wav"
        data = store.locked(root / COPIES[0] / name, case["sha256"])
        require(
            data == store.locked(root / COPIES[1] / name, case["sha256"]), "wn13_copy"
        )
        for i, x in _views(gr.ep.pcm(data, case), spans):
            require(not x.flags.writeable and sha(x) == rows[i][3], "wn13_slice")
            pcm[i] = x
    require(cursor == len(rows), "wn13_order")
    return [r[3] for r in rows], pcm


def _snapshot(root):
    # Extend the two independent BA15 guards across the complete restoration.
    stamp = {}
    for name in COPIES:
        path = root / name
        store.private(path, folder=True)
        files = {f.name: f for f in path.iterdir()}
        require(
            len(files) == gr.inputs.CASES + 1
            and not any(f.is_symlink() for f in files.values()),
            "wn13_listing",
        )
        stamp[name] = exp.stamps({".": path, **files})
    return stamp


def _build(root):
    base = store.private(root, folder=True)
    raw = store.locked(root / wla.CATALOG, gr.INTERVALS)
    origin = source()
    before = _snapshot(root)
    keys, pcm = _restore(root, raw)
    body = encode(
        dict(
            schema="nexa-synthetic-wn13-inputs-v1",
            synthetic_only=True,
            production_authorized=False,
            independent_validation=False,
            source=origin,
            manifest=manifest(keys, pcm),
        )
    )
    require(
        before == _snapshot(root)
        and store.locked(root / wla.CATALOG, gr.INTERVALS) == raw
        and origin == source()
        and os.path.samestat(base, store.private(root, folder=True)),
        "wn13_changed",
    )
    return body, keys, pcm


def verified(root: Path, pin: str) -> tuple[list[str], list[np.ndarray]]:
    """Return the original GR5 keys and read-only F32LE views, without labels."""
    store.private(root, folder=True)
    require(type(pin) is str and _DIGEST.fullmatch(pin), "wn13_pin")
    path = root / INDEX
    raw = store.locked(path, pin)
    body, keys, pcm = _build(root)
    require(raw == body == store.locked(path, pin), "wn13_rebuild")
    return keys, pcm


def produce(root):
    store.private(root, folder=True)
    path = root / INDEX
    require(not os.path.lexists(path), "wn13_new")
    body = _build(root)[0]
    store.publish(path, body)
    pin = sha(body)
    require(store.locked(path, pin) == body, "wn13_publish")
    return pin


def main(argv=None):
    p = exp.Parser(allow_abbrev=False)
    p.add_argument("root", type=Path)
    p.add_argument("--verify")
    args = p.parse_args(argv)
    try:
        if args.verify is None:
            print(produce(args.root))
        else:
            verified(args.root, args.verify)
            print(args.verify)
    except KeyboardInterrupt:
        return 130
    except Exception:
        print("wn13_inputs_invalid", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    os.umask(0o077)
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    signal.signal(signal.SIGTERM, exp.terminate)
    sys.exit(main())
