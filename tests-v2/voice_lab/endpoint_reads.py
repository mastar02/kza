"""EA13. Decode each unique native endpoint interval once per synthetic case."""

from __future__ import annotations

import io
import re
import time
import wave
from pathlib import Path

import numpy as np

import boundary_reads as br
import boundary_trace_run as trace
import experiment as exp
from boundary_audit import read
from experiment import Invalid, require
from fresh_bank import publish
from hybrid_run import encode, sha
from phase_repeat_inputs import parse
from rebind_reads import ADAPTERS, BANKS, PRIMARY, PROBE, same

EA3 = "7584e56358d37552ebdb1ffc8212f70cf1c4f8d0e87bd4ae3c553edb6c314d3b"
SPLITS = dict(trace.lp.SPLITS, ea3=768)
COMMITS = {
    "ea1": dict(
        b="527afb00e399eb753fbf8180db1dcee873be58a7",
        f="3e7dba0d33b5a3009f2f155d30171124cc4786ee",
        g="3dba34edc6fe0ccb6130a0c04df460c797dcac65",
    ),
    "ea3": dict(
        b="fd6f506f8b42726b4fd3f61165912b3d6d13ae35",
        f="aeb02350bde08e9bea315e1afed5459af042a3a0",
        g="36efd0963a667a356b9c8ba70f66ba36b8f72a11",
    ),
}
MODES = ("cur", "h90")
DIGEST = r"[0-9a-f]{64}"
LIMIT = 48 * 2**20
ORT = "12e097b0705253189cd2cde73a091febefb7348edcfe606cd54aec010a4bab2b"
VAD = "1a153a22f4509e292a94e67d6f9b85e8deb25b4988682b7e174c65279d8788e3"


def inventory(folder, seal, names):
    body = read(folder / "output.pins", 4096)
    require(sha(body) == seal, "ep_seal")
    result = {}
    for row in body.decode("ascii").splitlines():
        pin, name = row.split("  ")
        require(
            re.fullmatch(DIGEST, pin) and name in names and name not in result,
            "ep_inventory",
        )
        result[name] = pin
    require(result.keys() == set(names), "ep_files")
    return result


def grid(folder, split):
    pin = EA3 if split == "ea3" else BANKS[split]
    data = read(folder / "manifest.jsonl", 2**20)
    require(sha(data) == pin, "ep_manifest")
    cases = [parse(line) for line in data.splitlines()]
    table = {case["id"]: case for case in cases}
    require(len(table) == len(cases) == SPLITS[split], "ep_size")
    return table, pin


def load(root, split, args):
    require(exp.outside(root) == root and root.is_dir() and split in SPLITS, "ep_root")
    reserve = split == "ea3"
    suite = "ea3" if reserve else "ea1"
    splits = ["ea3"] if reserve else list(trace.lp.SPLITS)
    bank = root / ("ea3-bank-a" if reserve else split)
    cases, manifest = grid(bank, split)
    require([a[0] for a in args] == ["b", "f", "g"], "ep_order")
    meta, events = {}, {}
    common = None
    for arm, label, commit, seal in args:
        require(
            re.fullmatch(
                r"rc38" + suite + arm + (r"[0-9]{1,2}" if reserve else r"c[0-9]{1,2}"),
                label,
            )
            and commit == COMMITS[suite][arm]
            and re.fullmatch(DIGEST, seal),
            "ep_origin",
        )
        folder = root / label
        writer = reserve and arm == "b"
        files = ["commit", "inputs.sha"] + [
            m + "-" + s + ".jsonl" + ext
            for s in splits
            for m in MODES
            for ext in ("", ".cache.json")
        ]
        if writer:
            files.append("ea3.scores.json")
        pins = inventory(folder, seal, files)

        def checked(name, path=folder, sums=pins):
            body = read(path / name, LIMIT)
            require(sha(body) == sums[name], "ep_pin")
            return body

        require(checked("commit") == (commit + "\n").encode(), "ep_commit")
        checked("inputs.sha")
        if writer:
            checked("ea3.scores.json")
        meta[arm] = dict(label=label, commit=commit, seal=seal, files=pins)
        for mode in MODES:
            name = mode + "-" + split + ".jsonl"
            data = checked(name)
            rows = [parse(line) for line in data.splitlines()]
            trace.trace._capture(rows, cases)
            details = parse(checked(name + ".cache.json"))
            key = details["stored"]
            pin = details["cache_sha256"]
            require(
                key["manifest"] == manifest
                and key["primary"] == PRIMARY
                and key["probe"] == PROBE
                and key["format"] == trace.lp.binder.CACHE
                and key["adapter"] == [exp.digest(exp.ROOT / p) for p in ADAPTERS]
                and key["bank"] is True
                and key["arch"] == "x86_64"
                and key["vad"] == VAD
                and key["ort"] == ORT
                and key["frame"] == 1280
                and key["rate"] == 16000
                and re.fullmatch(DIGEST, pin)
                and (not writer or pins["ea3.scores.json"] == pin),
                "ep_cache",
            )
            if common is None:
                common = (key, pin)
            require(same(list(common), [key, pin]), "ep_heads")
            trace.binding(
                details,
                key if mode == "h90" else dict(key, probe=None),
                key,
                pin,
                sha(data),
                rows,
                writer and mode == "h90",
            )
            events[arm + "-" + mode] = rows
    return cases, events, bank, dict(manifest=manifest, arms=meta, cache=common[1])


def pcm(data, case):
    require(sha(data) == case["sha256"], "ep_wav")
    with wave.open(io.BytesIO(data), "rb") as f:
        n = case["samples"]
        require(
            (f.getnchannels(), f.getsampwidth(), f.getframerate(), f.getnframes())
            == (1, 2, 16000, n),
            "ep_wave",
        )
        raw = f.readframes(n)
        require(len(raw) == 2 * n and not f.readframes(1), "ep_frames")
    return np.frombuffer(raw, dtype="<i2").astype("<f4") / np.float32(32768)


def batch(case, signal, events, infer):
    # Include both bounds, even for identical bytes in different intervals.
    # Metadata belongs to the delivery. Only the two readings are shared.
    shared, rows = {}, {}
    for name, event in events.items():
        require(
            case["id"] == event["id"] and case["sha256"] == event["sha256"], "ep_id"
        )
        rows[name] = []
        for index, clip in enumerate(event["clips"]):
            a, b = clip["start"], clip["end"]
            require(0 <= a < b <= len(signal), "ep_bounds")
            view = signal[a:b]
            key = (a, b, sha(view))
            if key not in shared:
                shared[key] = infer(name, index, view)
                require(key[2] == sha(view), "ep_audio_mutation")
            row = br.bind(case, clip, shared[key])
            row["clip"] = index
            rows[name].append(row)
    return rows, len(shared)


def compare(cases, events, bank, *, infer=None, inputs=None):
    require((infer is None) != (inputs is None), "ep_stage")
    columns = {k: bytearray() for k in events}
    n = 0
    pairs = 0
    if inputs is not None:
        require(inputs.keys() == events.keys(), "ep_columns")
        cursors = {k: iter(v.splitlines()) for k, v in inputs.items()}
    for i, case in enumerate(cases.values()):
        signal = pcm(read(bank / (case["id"] + ".wav"), 2**20), case)
        group = {k: v[i] for k, v in events.items()}
        # In validation, consume all published rows after comparing each
        # distinct interval. A repeated interval must have identical reads.
        if inputs is not None:
            per_case = {
                k: [next(cursors[k]) for _ in v["clips"]] for k, v in group.items()
            }

            def existing(k, index, view, bodies=per_case):
                row = parse(bodies[k][index])
                return {
                    f: row[f]
                    for f in (
                        "reads",
                        "latency_ms",
                        "cpu_ms",
                        "reread_ms",
                        "reread_padding_ms",
                    )
                }

        outputs, count = batch(
            case, signal, group, existing if inputs is not None else infer
        )
        pairs += count
        for k, rows in outputs.items():
            for row in rows:
                columns[k].extend(encode(row))
                n += 1
        if infer is not None and (i + 1) % 100 == 0:
            print("processed", i + 1, flush=True)
    contents = {k: bytes(v) for k, v in columns.items()}
    require(inputs is None or contents == inputs, "ep_binding")
    return contents, dict(deliveries=n, unique_pairs=pairs, signals=len(cases))


def context(split, meta):
    return dict(
        schema="nexa-endpoint-reads-v1",
        synthetic_only=True,
        production_authorized_by_report=False,
        source=br.fa._source(),
        dependencies={
            p.name: exp.digest(p)
            for p in (
                Path(__file__),
                Path(br.__file__),
                Path(trace.__file__),
                Path(br.turbo.__file__),
                exp.LAB / "ENDPOINT_READS.md",
            )
        },
        packages=br.fa._packages(),
        weights=br.si.TURBO,
        env=br.fa.ENV,
        engine=br.fa.nbest.MODEL,
        cell="000",
        padding_ms=br.PAD,
        beam=5,
        precision="float16",
        device="cuda:0",
        threads=2,
        language="es",
        split=split,
        **meta,
    )


def validate(data, initial, totals, files):
    record = parse(data)
    stats = record.pop("load")
    history = record.pop("samples")
    require(
        encode(record) == encode(dict(**initial, **totals, files=files)), "ep_report"
    )
    br.fa._budget(stats["before"], True)
    br.fa._budget(stats["ready"], False)
    n = totals["unique_pairs"]
    require([v[0] for v in history] == list(range(0, n, 10)) + [n], "ep_meter")
    for _, reading, mem in history:
        br.fa._budget(reading, False)
        require(mem is None or (type(mem) is int and mem >= 0), "ep_memory")


def run(root, split, args, out, seal=None):
    require(
        out.parent == root
        and exp.outside(out) == out
        and re.fullmatch("ea13-[a-z0-9-]+", out.name)
        and not out.is_symlink(),
        "ep_output",
    )
    cases, events, bank, meta = load(root, split, args)
    initial = context(split, meta)
    stamps = br.si.weights(root)
    report = out / "report.json"
    if seal is None:
        br.fa._environment()
        out.mkdir(mode=0o700)
        model, stats = br.fa._model(root)
        slot = br.fa._worker()
        history = []
        calls = 0

        def sample():
            reading = br.fa._sample()
            history.append([calls, reading, br.recognize.gpu_mib()])
            if reading[1] >= 74:
                time.sleep(0.65)

        def infer(_name, _index, view):
            nonlocal calls
            if calls % 10 == 0:
                sample()
            calls += 1
            return br.decode(model, slot, view)

        rows, totals = compare(cases, events, bank, infer=infer)
        sample()
        require(calls == totals["unique_pairs"], "ep_calls")
        for k, data in rows.items():
            publish(out / (k + ".jsonl"), data)
        files = {k: sha(v) for k, v in rows.items()}
        body = encode(
            dict(**initial, **totals, files=files, load=stats, samples=history)
        )
    else:
        body = read(report, 2**20)
        require(sha(body) == seal, "ep_hash")
    material = {k: read(out / (k + ".jsonl"), LIMIT) for k in events}
    _, totals = compare(cases, events, bank, inputs=material)
    validate(body, initial, totals, {k: sha(v) for k, v in material.items()})
    require(
        context(split, load(root, split, args)[3]) == initial
        and br.si.weights(root) == stamps,
        "ep_drift",
    )
    if seal is None:
        publish(report, body)
    require(read(report, 2**20) == body, "ep_recheck")
    return sha(body)


def main(argv=None):
    p = exp.Parser(description=__doc__, allow_abbrev=False)
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--bank", choices=tuple(SPLITS), required=True)
    p.add_argument("--arm", action="append", nargs=4, required=True)
    p.add_argument("--verify")
    a = p.parse_args(argv)
    try:
        print(run(a.root, a.bank, a.arm, a.out, a.verify))
    except Invalid as exc:
        code = exc.args[0] if len(exc.args) == 1 else None
        print(
            code
            if type(code) is str
            and re.fullmatch(r"(?:ep|fa1|ea1|ea2|si1)_[a-z_]{1,40}", code)
            else "invalid"
        )
        return 2
    except Exception:
        print("ep_read_failed")
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
