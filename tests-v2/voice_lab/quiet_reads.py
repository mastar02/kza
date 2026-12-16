"""Neutral Turbo pairs over the validated QD7 grid, ready for synthetic Brain."""

from __future__ import annotations

import os
import re
import time
from pathlib import Path
from types import SimpleNamespace

import endpoint_reads as ep
import experiment as exp
import quiet_follow as bank
import quiet_follow_score as audit
from experiment import Invalid, require
from hybrid_run import encode, sha

PROTOCOL = "c8009143e34521afbdf444a1a80e05329cfbe57d"
MANIFEST = "74f8ce91403c1683a766f22c6b318fd576fd7ef73f2d8af0f799a9edc1ca186f"
ACTIVITY = "d746bf4798288d00df1278614040abf0a3f567e6185ce03c0ed2866181ab9e70"
FILES = ("commit", "waves/manifest.jsonl", "activity.jsonl", "capture.jsonl")
fa = ep.br.fa


def inventory(root, arms):
    require(root.is_dir() and exp.outside(root) == root and len(arms) > 0, "qr_root")
    columns = {}
    origins = set()
    for name, label, commit, seal in arms:
        require(
            re.fullmatch("[a-z][a-z0-9]{0,7}", name)
            and name not in columns
            and re.fullmatch("rc[0-9]+qd[0-9]+r[0-9]+", label)
            and label not in origins
            and re.fullmatch("[a-f0-9]{40}", commit)
            and re.fullmatch(ep.DIGEST, seal),
            "qr_origin",
        )
        folder = root / label
        pins = ep.inventory(folder, seal, FILES)
        require(
            tuple(pins) == FILES
            and pins["waves/manifest.jsonl"] == MANIFEST
            and pins["activity.jsonl"] == ACTIVITY
            and ep.read(folder / "commit", 41) == (commit + "\n").encode()
            and pins["commit"] == sha((commit + "\n").encode()),
            "qr_inventory",
        )
        origins.add(label)
        columns[name] = dict(label=label, commit=commit, seal=seal, files=pins)
    return columns


def load(root, columns):
    folder = root / next(iter(columns.values()))["label"] / "waves"
    args = SimpleNamespace(
        root=root,
        dir=folder,
        qd5=root / "rc38qd5r1.json",
        qd6=root / "rc38qd6r1.json",
        manifest=MANIFEST,
    )
    cases, levels, original = bank.bank(args)
    events, metadata = {}, {}
    common = None
    for name, entry in columns.items():
        origin = root / entry["label"]
        directory = origin / "waves"
        if directory != folder:
            bank.q3.confirm(
                directory, {directory / p.name: pin for p, pin in original.items()}
            )

        def checked(path=origin, pins=entry["files"]):
            for key in ("activity.jsonl", "capture.jsonl"):
                data = ep.read(path / key, ep.LIMIT)
                require(sha(data) == pins[key], "qr_changed")
                yield bank.q3.indexed(data, cases)

        activity, clips = checked()
        outcome = audit.score(cases, levels, activity, clips, directory)
        acoustic = sha(
            encode([[row[:2] for row in e["trace"]] for e in clips.values()])
        )
        require(common is None or common == acoustic, "qr_signal_changed")
        common = acoustic
        events[name] = clips
        metadata[name] = dict(
            **entry,
            measurements_sha256=bank.q.t.q.digest(outcome),
            asr_input_sha256=outcome["asr_input_sha256"],
            capture_content_sha256=outcome["capture_content_sha256"],
        )
    info = dict(
        manifest=MANIFEST,
        activity=ACTIVITY,
        qd5=bank.q.QD5,
        qd6=bank.QD6,
        arms=metadata,
        order=list(columns),
        traces_sha256=common,
    )
    return cases, events, folder, info


def context(meta):
    record = ep.context("qd7", meta)
    record.update(schema="nexa-quiet-reads-v1", preregistration=PROTOCOL)
    record["dependencies"].update(
        {
            key: pin
            for key, pin in audit.source()["runners"].items()
            if key.endswith(".py")
        }
    )
    for name in (
        "quiet_reads.py",
        "QUIET_READS.md",
        "fresh_bank.py",
        "hybrid_run.py",
        "boundary_audit.py",
    ):
        record["dependencies"][name] = exp.digest(exp.LAB / name)
    return record


def generate(cases, events, folder, out, initial):
    fa._environment()
    out.mkdir(mode=0o700)
    model, stats = fa._model(out.parent)
    slot = fa._worker()
    history = []
    calls = 0

    def sample():
        state = fa._sample()
        history.append([calls, state, ep.br.recognize.gpu_mib()])
        if state[1] >= 74:
            time.sleep(0.65)

    def infer(_arm, _index, pcm):
        nonlocal calls
        if calls % 10 == 0:
            sample()
        calls += 1
        return ep.br.decode(model, slot, pcm)

    outputs, totals = ep.compare(cases, events, folder, infer=infer)
    sample()
    require(calls == totals["unique_pairs"], "qr_calls")
    for name, data in outputs.items():
        ep.publish(out / (name + ".jsonl"), data)
    return encode(
        dict(
            **initial,
            **totals,
            files={k: sha(v) for k, v in outputs.items()},
            load=stats,
            samples=history,
        )
    )


def column(path, events):
    if any(e["clips"] for e in events):
        return ep.read(path, ep.LIMIT)
    # A valid arm with no deliveries must have its own empty, regular file.
    require(
        path.resolve() == path
        and path.is_file()
        and path.stat().st_nlink == 1
        and path.stat().st_size == 0,
        "qr_empty_column",
    )
    return b""


def validate(body, initial, totals, material, offline):
    record = ep.parse(body)
    stats = record["load"]
    require(
        body == encode(record)
        and stats.keys() == {"before", "ready", "load_ms"}
        and bank.q3.proof.binder.timing(stats["load_ms"])
        and all(type(step[0]) is int for step in record["samples"]),
        "qr_report",
    )
    if offline:
        # Keep the authenticated producer commit, allow a new scorer commit
        # only when all source pins and the decoder context are unchanged.
        git = record["source"]["git"]
        require(re.fullmatch("[a-f0-9]{40}", git), "qr_commit")
        initial = dict(initial, source=dict(initial["source"], git=git))
    ep.validate(body, initial, totals, {k: sha(v) for k, v in material.items()})
    return record


def unpack(data):
    rows = {}
    for line in data.splitlines():
        row = ep.parse(line)
        key = row["id"], row["clip"]
        require(key not in rows and type(row["clip"]) is int, "qr_read_order")
        for obs in row["reads"]:
            require(all(obs[f] == fa._wire(obs[f]) for f in fa.SCORES), "qr_wire")
        rows[key] = row
    return rows


def process(root, out, arms, seal):
    require(
        out.parent == root
        and exp.outside(out) == out
        and not out.is_symlink()
        and (not out.exists() if seal is None else out.is_dir()),
        "qr_output",
    )
    report = out / "report.json"
    if seal is not None:
        body = ep.read(report, 2**20)
        require(sha(body) == seal, "qr_report_hash")
    columns = inventory(root, arms)
    cases, events, folder, meta = load(root, columns)
    matrix = {key: list(values.values()) for key, values in events.items()}
    initial = context(meta)
    stamps = ep.br.si.weights(root)
    if seal is None:
        body = generate(cases, matrix, folder, out, initial)
    expected = {out / (k + ".jsonl") for k in matrix}
    require(
        set(out.iterdir()) == expected | ({report} if seal is not None else set()),
        "qr_outputs",
    )
    data = {k: column(out / (k + ".jsonl"), v) for k, v in matrix.items()}
    _, totals = ep.compare(cases, matrix, folder, inputs=data)
    record = validate(body, initial, totals, data, seal is not None)
    reads = {name: unpack(raw) for name, raw in data.items()}
    require(
        context(load(root, inventory(root, arms))[3]) == initial
        and ep.br.si.weights(root) == stamps
        and all(column(out / (k + ".jsonl"), v) == data[k] for k, v in matrix.items()),
        "qr_drift",
    )
    if seal is None:
        ep.publish(report, body)
    require(
        set(out.iterdir()) == expected | {report} and ep.read(report, 2**20) == body,
        "qr_changed",
    )
    return cases, events, reads, record


def verified(root: Path, out: Path, arms, seal: str):
    """Rebuild and validate all columns on CPU. Does not load Whisper."""
    require(type(seal) is str and re.fullmatch(ep.DIGEST, seal), "qr_missing_seal")
    return process(root, out, arms, seal)


def run(root, out, arms, seal=None):
    if seal is not None:
        verified(root, out, arms, seal)
        return seal
    return sha(encode(process(root, out, arms, None)[3]))


def main(argv=None):
    parser = exp.Parser(description=__doc__, allow_abbrev=False)
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--arm", nargs=4, action="append", required=True)
    parser.add_argument("--verify")
    args = parser.parse_args(argv)
    old = os.umask(0o077)
    try:
        print(run(args.root, args.out, args.arm, args.verify))
        return 0
    except Invalid as error:
        code = error.args[0] if len(error.args) == 1 else None
        print(
            code
            if type(code) is str
            and re.fullmatch(r"(?:qr|qd[3-7]|ep|fa1|ea2|si1)_[a-z_]{1,48}", code)
            else "qr_invalid"
        )
    except Exception:
        print("qr_failed")
    finally:
        os.umask(old)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
