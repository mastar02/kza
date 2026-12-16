"""SI2-L. Route synthetic SI1 first reads through the isolated literal classifier."""

from __future__ import annotations

import hashlib
import json
import os
import stat
import sys
import tempfile
from pathlib import Path

import experiment as exp
import phase_repeat_inputs as strict
import solo_island as si
import solo_island_inputs as inputs
import solo_island_score as acoustic
from experiment import require
from solo_island import encoded

ORIGIN = "2436c786d68e8a8bc4c119509339fed30ecf7d97"
REPORT = "c5e5b0ab8c9a1103816624acf9603a0eaeac7f3f8990559c7369a9ce56b6457a"
TOOL = "crates/nexa-brain/tests/solo_literal.rs"
SOURCES = (
    TOOL,
    "crates/nexa-nlu/src/normalize.rs",
    "crates/nexa-nlu/src/world.rs",
    "tests-v2/voice_lab/solo_literal.py",
    "tests-v2/voice_lab/solo_literal_score.py",
    "tests-v2/voice_lab/SOLO_LITERAL.md",
    "tests-v2/voice_lab/SOLO_LITERAL_RUN.md",
    "tests-v2/voice_lab/SOLO_LITERAL_SCORE.md",
)
COMMAND = (
    "cargo",
    "test",
    "--offline",
    "--locked",
    "-p",
    "nexa-brain",
    "--test",
    "solo_literal",
    "--",
    "--ignored",
    "--exact",
    "synthetic_solo_literal_jsonl",
)
TARGETS = {
    "none": ("none",),
    "time": ("none",),
    "room_on": ("escritorio",),
    "room_off": ("escritorio",),
    "on": ("here", "escritorio"),
    "off": ("here", "escritorio"),
    "yellow": ("here", "escritorio"),
    "state": ("here", "escritorio"),
}


def sha(data):
    return hashlib.sha256(data).hexdigest()


def bound_report(path):
    require(
        path.resolve() == path and path.is_file() and path.stat().st_nlink == 1,
        "si2_report_path",
    )
    raw = path.read_bytes()
    require(sha(raw) == REPORT, "si2_report_pin")
    report = strict.parse(raw)
    current = si.source()
    require(
        report["source"] == dict(current, git=ORIGIN)
        and report["production_authorized_by_report"] is False
        and report["synthetic_only"] is True
        and set(report["groups"]) == set(si.nbest.SPLITS),
        "si2_source",
    )
    current["runners"].update({f: exp.digest(exp.ROOT / f) for f in SOURCES})
    return current, report


def restore(root, folder, split, prior):
    """Rebuild every speech cut before allowing a single input into Rust."""
    d = folder / split
    require(d.resolve() == d and si.inventory(d) == prior["pins"], "si2_cuts")
    cases, runs, decisions = inputs.load(root, split)
    views = list(si.segments(cases, decisions))
    require(
        (d / "segments.jsonl").read_bytes() == b"".join(map(encoded, views)),
        "si2_segments",
    )
    rows, metadata = si.verified_reads(
        d,
        root / split,
        cases,
        views,
        split,
        ORIGIN,
        runs["cur"].link["decoder_packages"],
    )
    require(
        si.inventory(d) == prior["pins"]
        and encoded(metadata) == encoded(prior["meta"])
        and encoded(acoustic.summarize(cases, runs, decisions, rows))
        == encoded(prior["scores"]),
        "si2_si1_drift",
    )
    return cases, runs, decisions, rows


def collect(runs, rows):
    modes = dict(cur=runs["cur"].reads, h90=runs["h90"].reads, speech=rows)
    return {
        (mode, key): row["reads"][0]["text"]
        for mode, stream in modes.items()
        for key, row in stream.items()
    }


def serialize(items):
    require(1 <= len(items) <= 4096, "si2_size")
    lines = []
    for i, text in enumerate(items.values()):
        require(type(text) is str, "si2_text")
        # Use the actual UTF-8 bytes and count LF, not Unicode code points.
        line = (
            json.dumps(
                dict(ordinal=i, text=text), ensure_ascii=False, separators=(",", ":")
            )
            + "\n"
        ).encode()
        require(len(line) <= 16384, "si2_input_length")
        lines.append(line)
    return b"".join(lines)


def results(items, data):
    require(data.endswith(b"\n"), "si2_incomplete")
    labels = {}
    lines = data[:-1].split(b"\n")
    require(len(lines) == len(items), "si2_missing")
    for i, key in enumerate(items):
        record = strict.parse(lines[i].decode("utf-8"))
        require(
            set(record) == {"ordinal", "intent", "target"}
            and type(record["ordinal"]) is int
            and record["ordinal"] == i,
            "si2_ordinal",
        )
        intent, target = record["intent"], record["target"]
        require(
            type(intent) is str
            and type(target) is str
            and target in TARGETS.get(intent, ()),
            "si2_pair",
        )
        labels[key] = (intent, target)
    return labels


def invoke(work, stem, items):
    source = work / (stem + "-input.jsonl")
    dest = work / (stem + "-output.jsonl")
    batch = serialize(items)
    with source.open("xb") as handle:
        handle.write(batch)
    env = dict(
        os.environ,
        KZA_SOLO_TEXT_INPUT=str(source),
        KZA_SOLO_TEXT_OUTPUT=str(dest),
        CARGO_NET_OFFLINE="true",
        CUDA_VISIBLE_DEVICES="",
    )
    require(exp.invoke(COMMAND, env) == 0, "si2_rust")
    require(
        dest.resolve() == dest
        and dest.is_file()
        and dest.stat().st_nlink == 1
        and stat.S_IMODE(dest.stat().st_mode) == 0o600
        and dest.stat().st_size <= 128 * len(items),
        "si2_output",
    )
    response = dest.read_bytes()
    require(source.read_bytes() == batch and not source.is_symlink(), "si2_changed")
    labels = results(items, response)
    return labels, dict(input_sha256=sha(batch), labels_sha256=sha(response))


def classify(root, items):
    with tempfile.TemporaryDirectory(dir=root, prefix=".si2-") as work:
        labels, forward = invoke(Path(work), "first", items)
        other, reverse = invoke(Path(work), "reverse", dict(reversed(items.items())))
    require(labels == other and list(items) == list(labels), "si2_order")
    groups = {m: {} for m in ("cur", "h90", "speech")}
    joined = []
    for (method, token), pair in labels.items():
        groups[method][token] = pair
        joined.append([method, *token, sha(items[method, token].encode()), *pair])
    proof = dict(
        rows=len(labels),
        forward=forward,
        reverse=reverse,
        binding_sha256=sha(encoded(joined)),
    )
    return groups, proof


def evaluate(root, folder):
    import solo_literal_score as scorer

    require(
        root == exp.outside(root)
        and folder == exp.outside(folder)
        and folder.parent == root,
        "si2_location",
    )
    source, archive = bound_report(folder / "report.json")
    result = {}
    for split in si.nbest.SPLITS:
        args = restore(root, folder, split, archive["groups"][split])
        labels, proof = classify(root, collect(args[1], args[3]))
        result[split] = dict(proof=proof, scores=scorer.summarize(*args, labels))
        print(split, proof["rows"], flush=True)
    require(bound_report(folder / "report.json")[0] == source, "si2_modified")
    return encoded(
        dict(
            schema="nexa-synthetic-si2-l-v1",
            source=source,
            acoustic_report_sha256=REPORT,
            groups=result,
            synthetic_only=True,
            production_authorized_by_report=False,
            label_order_checked=True,
        )
    )


def run(root, folder, out, expected):
    require(
        root.is_absolute()
        and out.parent == root
        and out == exp.outside(out)
        and out.name.startswith("si2-")
        and out.suffix == ".json",
        "si2_destination",
    )
    if expected is None:
        require(not out.exists(), "si2_existing")
    else:
        require(
            out.is_file() and out.stat().st_nlink == 1 and exp.digest(out) == expected,
            "si2_pin",
        )
    data = evaluate(root, folder)
    if expected is None:
        with tempfile.TemporaryDirectory(dir=root, prefix=".si2-result-") as stage:
            tmp = Path(stage) / "report.json"
            with tmp.open("xb") as file:
                file.write(data)
            os.link(tmp, out)
    else:
        require(sha(data) == expected and out.read_bytes() == data, "si2_recompute")
    print(sha(data))


def main(argv=None):
    os.umask(0o077)
    parser = exp.Parser(description=__doc__, allow_abbrev=False)
    for arg in ("root", "islands", "output"):
        parser.add_argument(arg, type=Path)
    parser.add_argument("--verify", metavar="SHA256")
    a = parser.parse_args(argv)
    try:
        run(a.root, a.islands, a.output, a.verify)
    except (Exception, SystemExit):
        print("SI2-L rechazado", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
