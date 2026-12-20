"""HF32-X. Recover only the eight missing synthetic Turbo intervals in HF32-T.

Each pass decodes the untouched crop and its 320 ms reread once. The two
deliveries of a shared signal retain their own headers. Only identical pairs
of hypotheses across the complete forward and reverse schedules may reach
the HF31-E input files. Verification replays the bindings without inference.
"""

import gc
import os
from pathlib import Path
import re
import sys
from time import sleep

import addressed_inputs as ba
import after_cut_further as prior
import endpoint_reads as ep
import experiment as exp
from experiment import require
from hybrid_run import encode, sha
import profile_stage as stage
import speaker_reads as engine

old = prior.old
hf31 = prior.stamps.hf31
PASSES = ("forward", "reverse")
INPUTS = {"index.json", "extended.json", "later.jsonl"}
COLUMNS = {f"{p}-{a}.jsonl" for p in PASSES for a in "ab"}
OUTPUTS = COLUMNS | {"index.json", "a.jsonl", "b.jsonl"}
META = ("kind", "score", "solo", "rms", "shadow", "leading_speech_cut", "command_tail")


def _pin(value):
    return type(value) is str and re.fullmatch("[0-9a-f]{64}", value) is not None


def _snapshot(folder, names):
    stage.private(folder, folder=True)
    files = {p.name: p for p in folder.iterdir()}
    require(files.keys() == names, "hf32x_inventory")
    for p in files.values():
        stage.private(p)
    return exp.stamps(files | {"directory": folder})


def _sealed(folder, pin, names):
    before = _snapshot(folder, names)
    raw = stage.locked(folder / "index.json", pin)
    index = stage.record(raw, "hf32x_index")
    require(
        raw == encode(index)
        and index["files"].keys() == names - {"index.json"}
        and all(_pin(v) for v in index["files"].values()),
        "hf32x_files",
    )
    files = {k: stage.locked(folder / k, v) for k, v in index["files"].items()}
    require(_snapshot(folder, names) == before, "hf32x_changed")
    return index, files, before


def _drain(audit):
    require(
        type(audit) is dict
        and audit.keys()
        == {
            "legacy",
            "observed",
            "legacy_identical",
            "quarantined_waves",
            "ambient_drain_changes",
            "script",
        }
        and _pin(audit["legacy"])
        and _pin(audit["observed"])
        and audit["legacy_identical"] is (audit["legacy"] == audit["observed"])
        and audit["script"] == exp.digest(Path(prior.drain.__file__)),
        "hf32x_drain",
    )
    changes = audit["ambient_drain_changes"]
    require(
        type(changes) is list and audit["legacy_identical"] is (not changes),
        "hf32x_drain",
    )
    for d in changes:
        require(
            d.keys() == {"index", "arm", "ordinal", "previous", "observed"}
            and type(d["index"]) is int
            and 0 <= d["index"] < prior.N
            and d["arm"] in ("a", "b")
            and type(d["ordinal"]) is int
            and d["ordinal"] > 0
            and type(d["previous"]) is type(d["observed"]) is bool
            and d["previous"] != d["observed"],
            "hf32x_change",
        )
    keys = [(d["index"], d["arm"]) for d in changes]
    waves = {i for i, _ in keys}
    require(
        keys == sorted(set(keys))
        and encode(audit["quarantined_waves"]) == encode(sorted(waves))
        and waves.isdisjoint((*prior.GAPS["b"], *prior.LATER)),
        "hf32x_quarantine",
    )


def _receipt(index, files):
    source = old.gr.source()
    _drain(index["drain_audit"])
    require(
        source["analysis"] == old.ANALYSIS
        and source["acquisition"] == old.gr.PRODUCER
        and _pin(index["comparison"])
        and index["proof_runs"] in (2, 4)
        and type(index["proof_runs"]) is int
        and len(files["later.jsonl"].splitlines()) == len(prior.LATER),
        "hf32x_proof",
    )
    scripts = {
        Path(m.__file__).name: exp.digest(Path(m.__file__))
        for m in (prior, prior.stamps, old)
    }
    expected = dict(
        schema="nexa-hf32t-v1",
        synthetic_only=True,
        independent_validation=False,
        physical_actions_measured=False,
        production_authorized_by_report=False,
        comparison=index["comparison"],
        projection=prior.ORIGINAL,
        reference=prior.PREVIOUS,
        source=source,
        scripts=scripts,
        reads=old.gr.SUMMARY,
        arms=index["arms"],
        proof_runs=index["proof_runs"],
        distinct_missing=8,
        drain_audit=index["drain_audit"],
        files={k: sha(v) for k, v in files.items()},
    )
    require(
        encode(index) == encode(expected) and index["arms"].keys() == prior.GAPS.keys(),
        "hf32x_origin",
    )
    for arm, indices in prior.GAPS.items():
        item = index["arms"][arm]
        counts = item["counts"]
        require(
            item.keys() == {"counts", "reference"}
            and _pin(item["reference"])
            and counts.keys() == {"no_wake", "paired", "later", "gaps"}
            and all(type(n) is int and n >= 0 for n in counts.values())
            and sum(counts.values()) == prior.N
            and counts["later"] == (len(prior.LATER) if arm == "a" else 0)
            and counts["gaps"] == len(indices),
            "hf32x_census",
        )
    raw = files["extended.json"]
    gaps = stage.record(raw, "hf32x_extended")
    require(encode(gaps) == raw and gaps.keys() == prior.GAPS.keys(), "hf32x_gaps")
    for arm, indices in prior.GAPS.items():
        require(
            type(gaps[arm]) is list
            and encode([g["index"] for g in gaps[arm]]) == encode(indices),
            "hf32x_order",
        )
    require(prior._distinct(gaps) == 8, "hf32x_distinct")
    return gaps


def _interval(g, case):
    h = g["header"]
    start, n = h["start"], h["samples"]
    require(
        g.keys() == {"index", "sha256", "pcm_sha256", "header"}
        and h.keys() == {"schema", "id", "clip", "parent", "samples", "start", *META}
        and h["schema"] == "nexa-synthetic-v1"
        and h["id"] == case["id"]
        and g["sha256"] == case["sha256"]
        and type(h["clip"]) is int
        and h["clip"] == 1
        and type(start) is type(n) is int
        and start >= 0
        and 0 < n <= 112000
        and start + n <= case["samples"]
        and start % hf31.FRAME == n % hf31.FRAME == 0,
        "hf32x_interval",
    )
    multirate = h["kind"] == 5
    require(
        type(h["kind"]) is int
        and h["kind"] in old.KINDS.values()
        and all(type(h[k]) is bool for k in ("solo", "parent", "leading_speech_cut"))
        and (not multirate or not h["parent"])
        and type(h["score"]) is float
        and (hf31.BANK_MIN if multirate else hf31.binder.THRESHOLD) <= h["score"] <= 1
        and type(h["rms"]) is float
        and 0 <= h["rms"] <= 1
        and h["command_tail"] in prior.stamps.TAIL_STATES
        and type(h["shadow"]) is str
        and len(h["shadow"].encode()) <= 4096
        and bool(h["shadow"].strip()) is multirate,
        "hf32x_header",
    )
    # The receipt contains decision RMS, potentially excluding a pre-roll.
    # The submitted interval starts at its WAV offset, without a forced prefix.
    return dict(start=start, end=start + n, **{k: h[k] for k in META})


def _manifest(root):
    bank = root / ba.BANK
    require(ba.MANIFEST == old.MANIFEST and ba.CASES == prior.N, "hf32x_bank")
    ba.bank.verify(root, bank, ba.MANIFEST)
    cases = ba.live.stream.mapping(stage.locked(bank / "manifest.jsonl", ba.MANIFEST))
    require(len(cases) == prior.N, "hf32x_cases")
    return list(cases.values())


def _schedule(root, gaps):
    cases = _manifest(root)
    selected = {}
    runs = {a: {} for a in "ab"}
    for i in prior.GAPS["b"]:
        case = cases[i]
        key = case["id"]
        selected[key] = case
        for arm in runs:
            runs[arm][key] = dict(id=key, sha256=case["sha256"], clips=[])
    for arm, entries in gaps.items():
        for g in entries:
            case = cases[g["index"]]
            spec = _interval(g, case)
            key = case["id"]
            raw = stage.locked(root / ba.BANK / (key + ".wav"), case["sha256"])
            view = ep.pcm(raw, case)[spec["start"] : spec["end"]]
            require(sha(view) == g["pcm_sha256"], "hf32x_pcm")
            runs[arm][key]["clips"].append(spec)
    return selected, runs


def _identity(pin):
    require(ep.br.PAD == 320, "hf32x_padding")
    identity = ep.context(
        "hf32x",
        dict(
            hf32t=pin,
            manifest=ba.MANIFEST,
            independent_validation=False,
            physical_actions_measured=False,
            scripts={
                Path(m).name: exp.digest(Path(m))
                for m in (__file__, engine.__file__, prior.__file__, old.__file__)
            },
        ),
    )
    identity["schema"] = "nexa-hf32x-v1"
    require(identity["source"]["git"] == old.gr.PRODUCER, "hf32x_reader")
    return identity


def _harness(raw, entries):
    lines = []
    for data, g in zip(raw.splitlines(), entries, strict=True):
        row = stage.record(data, "hf32x_pair")
        h = g["header"]
        for obs, wall in zip(row["reads"], ("latency_ms", "reread_ms"), strict=True):
            require(
                type(obs["latency_ms"]) is int
                and 0 <= obs["latency_ms"] <= row[wall]
                and all(ep.br.fa._wire(obs[k]) == obs[k] for k in ep.br.fa.SCORES)
                and len(obs["text"].encode()) <= 4096
                and "\0" not in obs["text"],
                "hf32x_read",
            )
        clip = dict(
            start=h["start"],
            end=h["start"] + h["samples"],
            samples=h["samples"],
            has_parent=h["parent"],
            ordinal=h["clip"],
        )
        body = old._make(h["id"], clip, row, h)
        item = stage.record(body, "hf32x_harness")
        del item["reads"]
        require(encode(item) == encode(h), "hf32x_binding")
        lines.append(body)
    return lines


def _pass(root, cases, runs, gaps, direction, saved):
    reverse = direction == "reverse"
    arms = "ba" if reverse else "ab"
    ids = list(cases)
    if reverse:
        ids.reverse()
    ordered = {key: cases[key] for key in ids}
    sequence = {a: [runs[a][key] for key in ids] for a in arms}
    bank = root / ba.BANK
    if saved is None:
        # KS2 checks the offline worker and GPU budgets, then calls
        # boundary_reads.decode once per unique (wave, start, end, digest).
        cols, timing = engine._decode(root, bank, ordered, sequence)
    else:
        index, files, _ = saved
        cols = {a: files[f"{direction}-{a}.jsonl"] for a in arms}
        timing = index["passes"][direction]["timing"]
    # Reconstruct every row from the source WAV and receipt, including
    # equality of both complete readings when A and B share an interval.
    _, totals = ep.compare(ordered, sequence, bank, inputs=cols)
    require(
        totals == dict(signals=8, deliveries=11, unique_pairs=8)
        and timing["load"].keys() == {"before", "load_ms", "ready"}
        and hf31.binder.timing(timing["load"]["load_ms"])
        and type(timing["samples"]) is list
        and all(
            type(s) is list and len(s) == 3 and type(s[0]) is int
            for s in timing["samples"]
        ),
        "hf32x_telemetry",
    )
    pins = {a: sha(v) for a, v in cols.items()}
    ep.validate(encode(dict(**timing, files=pins)), {}, totals, pins)
    rows = {}
    for a in arms:
        entries = gaps[a][::-1] if reverse else gaps[a]
        parts = _harness(cols[a], entries)
        rows[a] = b"".join(reversed(parts) if reverse else parts)
    raw = {f"{direction}-{a}.jsonl": v for a, v in cols.items()}
    return rows, raw, dict(arms=arms, order=ids, timing=timing)


def run(root: Path, proof: Path, pin: str, out: Path, verify=None):
    """Publish once or verify a pinned result without opening the decoder."""
    stage.private(root, folder=True)
    require(
        _pin(pin)
        and (verify is None or _pin(verify))
        and out.parent == root
        and out.name not in ("", ".", "..", ".git")
        and out == exp.outside(out)
        and out != proof
        and (verify is not None or not os.path.lexists(out)),
        "hf32x_arguments",
    )
    doc, inputs, before = _sealed(proof, pin, INPUTS)
    gaps = _receipt(doc, inputs)
    saved = None if verify is None else _sealed(out, verify, OUTPUTS)
    cases, runs = _schedule(root, gaps)
    initial = _identity(pin)
    weights = ep.br.si.weights(root)
    bank = root / ba.BANK
    paths = {k: bank / (k + ".wav") for k in cases} | {
        "manifest": bank / "manifest.jsonl"
    }
    stamps = exp.stamps(paths)
    passes, files = {}, {}
    for direction in PASSES:
        if direction == "reverse" and saved is None:
            # As in OF8, release the previous instance and allow the last
            # utilization window to close before the next GPU preflight.
            gc.collect()
            sleep(2)
        rows, raw, passes[direction] = _pass(root, cases, runs, gaps, direction, saved)
        files.update(raw)
        for a, body in rows.items():
            require(
                files.setdefault(a + ".jsonl", body) == body, f"hf32x_disagreement_{a}"
            )
    index = encode(
        dict(
            **initial,
            passes=passes,
            deliveries={"a": 3, "b": 8},
            distinct_pcm=8,
            files={k: sha(v) for k, v in files.items()},
        )
    )
    files["index.json"] = index
    require(
        _snapshot(proof, INPUTS) == before
        and stamps == exp.stamps(paths)
        and encode(_identity(pin)) == encode(initial)
        and weights == ep.br.si.weights(root)
        and encode(_receipt(doc, inputs)) == encode(gaps),
        "hf32x_drift",
    )
    if saved is None:
        stage.store_new(root, out, files)
    else:
        require(
            sha(index) == verify and _snapshot(out, OUTPUTS) == saved[2],
            "hf32x_verification",
        )
    stored, payload, _ = _sealed(out, sha(index), OUTPUTS)
    require(payload | {"index.json": encode(stored)} == files, "hf32x_stored")
    return sha(index)


def main(argv=None):
    p = exp.Parser(description=__doc__, allow_abbrev=False)
    for key in ("root", "proof", "out"):
        p.add_argument(key, type=Path)
    p.add_argument("--pin", required=True)
    p.add_argument("--verify")
    args = p.parse_args(argv)
    try:
        pin = run(args.root, args.proof, args.pin, args.out, args.verify)
    except Exception:
        # Decoder and path errors can contain input data.
        print("HF32-X invalid", file=sys.stderr)
        return 2
    print(pin)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
