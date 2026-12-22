"""AR226. Compare exact simultaneous synthetic clips without publishing peers.

This runner has no model for transcription. Freeze the full capture cohort,
including misses, controls and repeated emissions, before obtaining reads.
A later reader reconstructs the ordered PCM map from the same evidence.
"""

from collections import Counter
import hashlib
import os
from pathlib import Path
import re
import stat
import sys

import array_lab as lab
import array_onnx as engine
import array_rebuild
from array_validation_plan import ORT, VAD
import ct2_reads
import experiment as exp
from experiment import require
from hybrid_run import encode, sample as load_wave, sha
import profile_stage as store
import voice_design_bank as bank

PROTOCOL = "146b0cad8e0a24aae0833e1d88da63fa9ddb2c7c50b16f9449b8a2884b9ae6da"
MODES = ("clear", "gain", "impact", "tie")
ORDERS = ("forward", "reverse")
NATIVE = "synthetic_array_alternate"
OUTPUT = "ar226-acoustic"
ARTIFACTS = ("plan.json", "trajectories.jsonl", "observed.jsonl")
FRAME = 1280
FLAGS = dict(
    synthetic_only=True,
    independent_validation=False,
    physical_actions_measured=False,
    recognition_measured=False,
    production_authorized_by_report=False,
)
EVENT = ("room", "recovered", "solo", "ambiguous")
EXTRA = ("clipped", "start", "samples", "sha256", "peers")


def plan(cases):
    samples, trials = [], []
    require(len(cases) == 348 and lab.FRAME == FRAME, "ar226_bank")
    for key in sorted(cases):
        if not key.endswith("-0"):
            continue
        pos = len(samples)
        v, n = divmod(pos, 58)
        row = cases[key]
        require(
            key == row["id"] == f"tune-{v}-{n:03}-0"
            and v < 3
            and row["profile"] == "near"
            and row["request"] is (n < 17)
            and row["named"] is (n < 17 or n >= 56)
            and row["onset"] >= 16 * FRAME
            and row["end"] + 66 * FRAME <= row["samples"],
            "ar226_source",
        )
        samples.append({k: row[k] for k in ("id", "sha256", "onset", "end", "samples")})
        order = sorted(range(4), key=lambda r: lab.fixed(f"{key}/{r}"))
        for profile in MODES:
            for sequence in (order, order[::-1]):
                trials.append(
                    dict(
                        sample=pos,
                        profile=profile,
                        rotation=0,
                        order=sequence,
                        seed=lab.fixed(key),
                    )
                )
    require(len(samples) == 174 and len(trials) == 1392, "ar226_population")
    return dict(
        samples=samples, trials=trials, profiles={m: lab.PROFILES[m] for m in MODES}
    )


def _scope(root):
    store.private(root, folder=True)
    cases, identity, pins = engine.verify(
        root / "tune",
        root / "assets/models",
        root / "assets/lib/libonnxruntime.so",
        VAD,
        ORT,
    )
    doc = exp.LAB / "ARRAY_ALTERNATE.md"
    rust = lab.RUST.with_suffix("") / "measured" / "alternate.rs"
    source = engine.source()
    for path in (
        Path(__file__),
        Path(array_rebuild.__file__),
        Path(ct2_reads.__file__),
        doc,
        rust,
    ):
        require(
            path.resolve(strict=True) == path and path.is_relative_to(exp.ROOT),
            "ar226_paths",
        )
        source["runners"][str(path.relative_to(exp.ROOT))] = exp.digest(path)
    require(
        exp.digest(doc) == PROTOCOL
        and Path.cwd() == exp.ROOT
        and Path(__file__).parent == exp.LAB == Path(array_rebuild.__file__).parent
        and engine.lab is lab
        and engine.binder.THRESHOLD == 0.4000000059604645
        and lab.ROOMS == ("escritorio", "living", "cocina", "hall"),
        "ar226_scope",
    )
    return dict(
        schema="nexa-synthetic-ar226-acoustic-v1",
        **FLAGS,
        source=source,
        protocol=PROTOCOL,
        bank=identity,
        assets=pins,
    ), cases


def _records(raw, n):
    lines = raw.splitlines()
    require(
        0 < len(lines) <= n and raw.endswith(b"\n") and all(row for row in lines),
        "ar226_count",
    )
    return [store.record(row, "ar226_json") for row in lines]


def _cache(raw):
    records = _records(raw, 2784)
    # Use the frozen validator for score wires and duplicate trajectories.
    engine.traces(records)
    return {
        r["pcm_sha256"]: [engine.probability(b) for b in r["primary"]] for r in records
    }


def _witness(scores, winner, begin, end):
    # Complete frames only. No future score or reference label can break ties.
    if end <= begin:
        return None
    peaks = {r: max(s[begin:end]) for r, s in enumerate(scores) if r != winner}
    high = max(peaks.values())
    best = [r for r, v in peaks.items() if v == high]
    return best[0] if len(best) == 1 and high >= engine.binder.THRESHOLD else None


def _insert(pcm, key, values):
    ct2_reads._signal(key, values)
    if key in pcm:
        require(pcm[key].tobytes() == values.tobytes(), "ar226_alias")
    else:
        # The cut must not retain the full mixture through a NumPy base.
        cut = values.copy()
        cut.flags.writeable = False
        pcm[key] = cut


def _event(sample, profile, raw, mixes, scores, pcm):
    # Header and room labels are checked by lab.validate before entry.
    start, n = raw["start"], raw["samples"]
    keys = raw["peers"]
    winner = lab.ROOMS.index(raw["room"])
    require(
        type(start) is type(n) is int
        and 0 <= start
        and start % FRAME == 0
        and 0 < n <= 112000
        and n % 640 == 0
        and start + n <= sample["samples"]
        and type(raw["clipped"]) is bool
        and type(keys) is list
        and len(keys) == 4
        and all(type(k) is str and engine.SHA.fullmatch(k) for k in keys)
        and raw["sha256"] == keys[winner],
        "ar226_publication",
    )
    end = start + n
    covered = []
    for role, key in enumerate(keys):
        _insert(pcm, key, mixes[role][start:end])
        shift = lab.PROFILES[profile]["delay"][role] * FRAME
        covered.append(
            start <= sample["onset"] + shift and sample["end"] + shift <= end
        )
    # The Rust search already refused ambiguous origins. Check that the clip
    # does not also fit another frame start, even under a fresh outer seal.
    signal, event = mixes[winner], pcm[keys[winner]].tobytes()
    target = signal.tobytes()
    pos = target.find(event)
    aligned = []
    while pos >= 0:
        if pos % (4 * FRAME) == 0:
            aligned.append(pos // 4)
            require(len(aligned) <= 1, "ar226_nonunique")
        pos = target.find(event, pos + 1)
    require(aligned == [start], "ar226_position")
    return dict(
        winner=winner,
        ambiguous=raw["ambiguous"],
        recovered=raw["recovered"],
        solo=raw["solo"],
        clipped=raw["clipped"],
        start=start,
        samples=n,
        peers=keys,
        covered=covered,
        witness=_witness(scores, winner, start // FRAME, end // FRAME),
    )


def _row(raw, i, t, s, mixes, hashes, scores, pcm):
    require(
        type(raw) is dict
        and raw.keys() == {"index", "hashes", "observed"}
        and type(raw["index"]) is int
        and raw["index"] == i
        and raw["hashes"] == hashes
        and t["rotation"] == 0,
        "ar226_index",
    )
    obs = raw["observed"]
    require(
        type(obs) is dict
        and obs.keys() == {"signals", "counts", "publications"}
        and type(obs["publications"]) is list
        and len(obs["publications"]) <= s["samples"] // FRAME
        and all(
            type(e) is dict and e.keys() == set(EVENT + EXTRA)
            for e in obs["publications"]
        ),
        "ar226_observation",
    )
    basic = [{k: e[k] for k in EVENT} for e in obs["publications"]]
    lab.validate(dict(obs, publications=basic), t, s)
    seen = []
    for role, room in enumerate(lab.ROOMS):
        c = obs["counts"][room]
        require(
            all(n <= s["samples"] // FRAME for n in c.values())
            and (not c["detected"] or max(scores[role]) >= engine.binder.THRESHOLD),
            "ar226_counts",
        )
        seen.append(bool(c["detected"]))
    return dict(
        id=s["id"],
        profile=t["profile"],
        order=ORDERS[i % 2],
        detected=seen,
        events=[
            _event(s, t["profile"], e, mixes, scores, pcm) for e in obs["publications"]
        ],
    )


def _population(root, grid, records, cache):
    require(len(records) == len(grid["trials"]), "ar226_count")
    pcm, used, slots = {}, {}, []
    source = None
    for i, (r, t) in enumerate(zip(records, grid["trials"], strict=True)):
        sample = grid["samples"][t["sample"]]
        if i % 8 == 0:
            source = load_wave(root / "tune" / (sample["id"] + ".wav"), sample)
        if i % 2 == 0:
            mixes = [
                array_rebuild.synthesize(sample, source, t["profile"], role, t["seed"])
                for role in range(4)
            ]
            hashes = [sha(x.tobytes()) for x in mixes]
            require(
                all(
                    k in cache and len(cache[k]) * FRAME == sample["samples"]
                    for k in hashes
                ),
                "ar226_scores",
            )
            scores = [cache[k] for k in hashes]
            used.update(dict.fromkeys(hashes))
        slots.append(_row(r, i, t, sample, mixes, hashes, scores, pcm))
    require(list(used) == list(cache), "ar226_trace_order")
    if pcm:
        ct2_reads._plan(pcm, "forward")
    return slots, pcm


def _counts(cases, slots):
    by_order = {}
    for order in ORDERS:
        groups = {}
        for slot in slots:
            if slot["order"] != order:
                continue
            row = cases[slot["id"]]
            arm = "request" if row["request"] else "control"
            names = [arm]
            if row["id"].split("-")[2] == "001":
                names.append("literal_off")
            if not row["request"]:
                names.append("negated" if row["named"] else "without_name")
            events = slot["events"]
            c = Counter(
                cases=1,
                detected=int(any(slot["detected"])),
                multiple_detected=int(sum(slot["detected"]) > 1),
                published=int(bool(events)),
                duplicate=int(len(events) > 1),
                publications=len(events),
            )
            if events:
                e = events[0]
                winner = e["winner"]
                clear = not e["ambiguous"] and not e["recovered"]
                c.update(
                    dict(
                        ambiguous=int(e["ambiguous"]),
                        clipped=int(e["clipped"]),
                        full=int(e["covered"][winner]),
                        witness=int(e["witness"] is not None),
                        recovered=int(e["recovered"]),
                        winner_source=int(slot["profile"] != "tie" and winner == 0),
                        clear_source=int(
                            slot["profile"] != "tie" and clear and winner == 0
                        ),
                        clear_rival=int(
                            slot["profile"] != "tie" and clear and winner != 0
                        ),
                        clear_tie=int(slot["profile"] == "tie" and clear),
                    )
                )
            for name in names:
                for profile in ("all", slot["profile"]):
                    groups.setdefault(name, {}).setdefault(profile, Counter()).update(c)
        by_order[order] = groups
    differences = {}
    for a, b in zip(slots[::2], slots[1::2], strict=True):
        require(
            (a["id"], a["profile"], a["order"]) == (b["id"], b["profile"], "forward")
            and b["order"] == "reverse",
            "ar226_direction",
        )
        key = "request" if cases[a["id"]]["request"] else "control"
        x, y = a["events"], b["events"]
        delta = Counter(
            cases=1,
            detection=int(a["detected"] != b["detected"]),
            published=int(bool(x) != bool(y)),
            events=int(x != y),
            first_room=int(bool(x and y) and x[0]["winner"] != y[0]["winner"]),
        )
        for p in ("all", a["profile"]):
            differences.setdefault(key, {}).setdefault(p, Counter()).update(delta)
    return dict(by_order=by_order, changed=differences)


def _stamp(info):
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns


def _runner(binary):
    require(
        isinstance(binary, Path)
        and binary.is_absolute()
        and binary.is_relative_to(exp.ROOT)
        and re.fullmatch(
            r"target/release/(?:deps|build/nexa-audiod/[0-9a-f]{16}/out)/array_lab-[a-f0-9]{16}",
            binary.relative_to(exp.ROOT).as_posix(),
        )
        and os.environ.get("CUDA_VISIBLE_DEVICES") == "",
        "ar226_runner",
    )
    try:
        require(binary.resolve(strict=True) == binary, "ar226_runner")
        info = binary.lstat()
    except (OSError, RuntimeError):
        raise exp.Invalid("ar226_runner") from None
    require(
        stat.S_ISREG(info.st_mode)
        and info.st_uid == os.getuid()
        and not info.st_mode & 0o6022
        and os.access(binary, os.X_OK),
        "ar226_runner",
    )
    return _stamp(info)


def _digest(binary, stamp):
    # A FIFO or symlink substituted after the path check must not block us
    # or redirect the read. Bind the open descriptor before reading bytes.
    with os.fdopen(
        os.open(binary, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK), "rb"
    ) as f:
        info = os.fstat(f.fileno())
        require(stat.S_ISREG(info.st_mode) and _stamp(info) == stamp, "ar226_drift")
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    require(_runner(binary) == stamp, "ar226_drift")
    return digest


def _acquire(root, out, grid, binary, stamp):
    config, trace, observed = [out / f for f in ARTIFACTS]
    store.publish(config, encode(grid))
    env = {k: os.environ[k] for k in ("HOME", "PATH") if k in os.environ}
    env["RUST_BACKTRACE"] = "0"
    env.update(
        CUDA_VISIBLE_DEVICES="",
        OMP_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        NEXA_ARRAY_PLAN=str(config),
        NEXA_ARRAY_TRACES=str(trace),
        NEXA_ARRAY_BANK=str(root / "tune"),
        NEXA_ARRAY_MODELS=str(root / "assets/models"),
        NEXA_ARRAY_RESULTS=str(observed),
        ORT_DYLIB_PATH=str(root / "assets/lib/libonnxruntime.so"),
    )
    require(_runner(binary) == stamp, "ar226_drift")
    require(
        exp.invoke(
            [str(binary), "--ignored", "--exact", NATIVE, "--test-threads=1"], env
        )
        == 0,
        "ar226_native",
    )


def _inspect(root, out, header, cases, binary):
    files = {name: store.locked(out / name) for name in ARTIFACTS}
    grid = plan(cases)
    require(encode(grid) == files[ARTIFACTS[0]], "ar226_schedule")
    cache = _cache(files[ARTIFACTS[1]])
    rows = _records(files[ARTIFACTS[2]], 1392)
    slots, pcm = _population(root, grid, rows, cache)
    result = dict(
        **header,
        runner=binary,
        files={k: sha(b) for k, b in files.items()},
        slots=sha(encode(slots)),
        trajectories=len(cache),
        distinct_pcm=len(pcm),
        tape=sha(encode(list(pcm))),
        acoustic=_counts(cases, slots),
    )
    return encode(result), slots, pcm


def verified(root, pin):
    bank._pin(pin)
    store.private(root, folder=True)
    out = root / OUTPUT
    before = bank._snapshot(out)
    require(set(before[1]) == set(ARTIFACTS) | {"summary.json"}, "ar226_files")
    ref = store.locked(out / "summary.json", pin)
    header = store.record(ref, "ar226_header")
    require(
        type(header) is dict
        and type(header.get("runner")) is str
        and engine.SHA.fullmatch(header["runner"]),
        "ar226_header",
    )
    reader = header["runner"]
    state, cases = _scope(root)
    raw, slots, pcm = _inspect(root, out, state, cases, reader)
    require(
        raw == ref and bank._snapshot(out) == before and _scope(root) == (state, cases),
        "ar226_receipt",
    )
    return cases, slots, pcm


def run(root, binary, pin):
    bank._pin(pin)
    stamp = _runner(binary)
    require(_digest(binary, stamp) == pin, "ar226_native_pin")
    state, cases = _scope(root)
    out = root / OUTPUT
    with store.pending(root, out) as temp:
        _acquire(root, temp, plan(cases), binary, stamp)
        before = bank._snapshot(temp)
        require(set(before[1]) == set(ARTIFACTS), "ar226_inventory")
        raw, _, _ = _inspect(root, temp, state, cases, pin)
        require(
            bank._snapshot(temp) == before
            and _scope(root) == (state, cases)
            and _runner(binary) == stamp
            and _digest(binary, stamp) == pin,
            "ar226_drift",
        )
        store.publish(temp / "summary.json", raw)
        require(store.locked(temp / "summary.json") == raw, "ar226_written")
    return sha(raw)


def main(argv=None):
    p = exp.Parser(description=__doc__, allow_abbrev=False)
    p.add_argument("root", type=Path)
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument("--native", nargs=2, action="append")
    source.add_argument("--verify", action="append")
    args = p.parse_args(argv)
    try:
        if args.native:
            [(binary, pin)] = args.native
            pin = run(args.root, Path(binary), pin)
        else:
            [pin] = args.verify
            verified(args.root, pin)
    except Exception as e:
        tag = (
            str(e)
            if type(e) is exp.Invalid and re.fullmatch(r"ar226_[a-z_]+", str(e))
            else "ar226_invalid"
        )
        print(tag, file=sys.stderr)
        return 1
    print(pin)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
