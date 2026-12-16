"""SV1. Bind the archived SM1R readings to the original H90 and VP2 crops."""

import re
from pathlib import Path

import experiment as exp
import measure
import phase_repeat_inputs as strict
import sherpa_inputs as inputs
import sherpa_matrix as matrix
import sherpa_models as models
import sherpa_score
import verifier_io as vp2
from experiment import Invalid, require
from rebind_reads import same, timing

ENGINES = ("moon", "ctces", "rnnte", "canary", "omni", "nano", "cohere", "adapted")
PHASE = {
    "tune": "e218db53495fd98be98b41309056b4097b5bbe78107deb5a8a413d78547b4136",
    "guard": "43e83b55e8aa16fdd26c7ec69fcd7c202859532acb068281e82125b3b5930edf",
    "holdout": "423d0f5bb981fa0f4249ee4d8e0d184baaf6e624ab36a44a85649faf30879f43",
}
ARCHIVE = "rc37sm1rerun1"
OUTPUT = "536fb671f8f3c093cde1e9761286b95cdcd5f0cc73eabb5c08328070381a1368"
COMMIT = "222af8b30975543ed128f504acccd07c4588ff3c"
# SHA-256 of encode(sherpa_matrix.lineage()) at COMMIT, independent of HEAD.
SOURCE = "f509f2abc3a19f3828f997085d4fc5e135d113e7e8c77c03152a4a06c67c482a"
WRAPPER = "2f6886f9a0a6fa75cd73f24d321eb19e90fae32666d7499683fe865545225645"
MODULES = {
    "a6201488": "6135162463cec764b582a551c07e877e381d1a0fc78219d290469005a849a8b7",
    "b8291d8e": "80820f3642ebbb331309122cd04e3ebff8db69fdca0ec12d1622bf9ff2d1f96e",
}
INDEX = (
    "commit",
    "preflight",
    *(f"{name}/output.pins" for name in sorted(ENGINES)),
    *(f"{name}.time" for name in sorted(ENGINES)),
)
OUTPUTS = (
    "report.json",
    *(g + suffix for g in matrix.GROUPS for suffix in (".jsonl", "-repeat.json")),
)


def _pins(raw, expected):
    """Names are evidence, never paths to open."""
    lines = raw.decode("ascii").split("\n")
    require(lines.pop() == "" and len(lines) == len(expected), "sv1_inventory")
    pins = {}
    for line in lines:
        match = re.fullmatch(r"([a-f0-9]{64})  ([^\r\n]+)", line)
        require(match, "sv1_pin")
        pin, name = match.groups()
        require(name in expected and name not in pins, "sv1_name")
        pins[name] = pin
    return pins


def _index(directory, files):
    pins = _pins(files.read(directory / "output.pins", OUTPUT), INDEX)
    require(tuple(pins) == INDEX, "sv1_index")
    require(
        files.read(directory / "commit", pins["commit"]) == (COMMIT + "\n").encode(),
        "sv1_commit",
    )
    files.read(directory / "preflight", pins["preflight"])
    for engine in ENGINES:
        name = engine + ".time"
        files.read(directory / name, pins[name])
    return pins


def _identity(report, engine):
    name = "cohere" if engine == "adapted" else engine
    archive, checksum, resources = models.MODELS[name]
    tag = "a6201488" if engine in ("nano", "adapted") else "b8291d8e"
    env = report["environment"]
    require(
        report["schema"] == "nexa-sherpa-matrix-v1"
        and report["synthetic_only"] is True
        and report["production_authorized_by_report"] is False
        and report["source"]["commit"] == COMMIT
        and vp2.sha(vp2.encode(report["source"])) == SOURCE
        and report["name"] == name
        and same(
            report["model"],
            dict(url=models.BASE + archive, archive_sha256=checksum, files=resources),
        )
        and env["sherpa"] == models.VERSION
        and env["method"] == "greedy_search"
        and env["provider"] == "cpu"
        and same(env["threads"], 2)
        and same(
            env["runtime"],
            dict(
                embedded_tag=tag,
                ort="1.28.2",
                module_sha256=MODULES[tag],
                wrapper_sha256=WRAPPER,
            ),
        )
        and same(
            report["native_diagnostics"],
            dict(errors=0, non_eos_fallbacks=16 if engine == "canary" else 0),
        )
        and report["groups"].keys() == set(matrix.GROUPS),
        "sv1_engine",
    )


def _outputs(directory, files, seal, engine, split):
    pins = _pins(files.read(directory / "output.pins", seal), OUTPUTS)
    report = strict.parse(files.read(directory / "report.json", pins["report.json"]))
    _identity(report, engine)
    for group in matrix.GROUPS:
        info = report["groups"][group]
        reads, repeat = group + ".jsonl", group + "-repeat.json"
        require(
            info["reads"] == pins[reads]
            and info["repetitions"] == pins[repeat]
            and info["stats"]["raw_drift"] == info["stats"]["word_drift"] == [],
            "sv1_group",
        )
        # Seal the whole output inventory. Decode only the selected bank.
        files.bind(directory / reads, pins[reads])
        files.bind(directory / repeat, pins[repeat])
    reads, repeat = split + ".jsonl", split + "-repeat.json"
    return (
        report["groups"][split],
        inputs._rows(files.read(directory / reads, pins[reads])),
        strict.parse(files.read(directory / repeat, pins[repeat])),
    )


def _observation(text, row):
    require(
        type(text) is str
        and len(text.encode()) <= 16384
        and timing(row["latency_ms"])
        and row["latency_ms"] > 0
        and timing(row["cpu_ms"]),
        "sv1_read",
    )
    return dict(text=text, latency_ms=row["latency_ms"], cpu_ms=row["cpu_ms"])


def _column(evidence, basis, signature):
    info, rows, repeats = evidence
    cases, baseline, records = basis
    require(info["inputs"] == signature, "sv1_input_signature")
    candidate, reads = {}, {}
    for row, (key, pcm, pin) in zip(rows, records, strict=True):
        old = baseline[key, 0]
        identity = dict(
            id=key,
            clip=0,
            sha256=old["sha256"],
            samples=len(pcm),
            kind=old["kind"],
            pcm_f32le_sha256=pin,
        )
        require(
            row.keys() == identity.keys() | {"reads", "latency_ms", "cpu_ms"}
            and same(identity, {k: row[k] for k in identity})
            and type(row["reads"]) is list
            and len(row["reads"]) == 1
            and row["reads"][0].keys() == {"text"},
            "sv1_pair",
        )
        candidate[key, 0] = row
        reads[key] = _observation(row["reads"][0]["text"], row)
    require(repeats.keys() == {key for key, _, _ in records[::29]}, "sv1_repetitions")
    for key, again in repeats.items():
        require(
            again.keys() == {"text", "latency_ms", "cpu_ms"}
            and _observation(again["text"], again)["text"] == reads[key]["text"],
            "sv1_drift",
        )
    stats = info["stats"]
    require(
        same(stats["n"], len(records))
        and same(stats["repeated"], len(repeats))
        and same(
            stats["repeat_ms"],
            measure.percentiles([x["latency_ms"] for x in repeats.values()]),
        )
        and same(info["scores"], sherpa_score.summarize(cases, baseline, candidate)),
        "sv1_scores",
    )
    return reads


def _load(root, split):
    require(type(split) is str and split in PHASE, "sv1_split")
    require(
        isinstance(root, Path) and root.is_absolute() and exp.outside(root) == root,
        "sv1_root",
    )
    directory = root / ARCHIVE
    files = inputs._Files()
    index = _index(directory, files)
    bank = root / split
    capture = root / f"rc25pre2-h90-{split}" / "capture.jsonl"
    reads = root / "rc26rb1" / f"h90-{split}" / "reads.jsonl"
    phase = root / "rc36vp2extract1" / (split + ".jsonl")
    files.bind(bank / "manifest.jsonl", vp2.BANKS[split])
    files.bind(capture, vp2.INPUTS[split][0])
    files.bind(reads, vp2.INPUTS[split][1])
    files.bind(phase, PHASE[split])
    basis = inputs.load(root, split)
    cases, baseline, _ = basis
    for key, case in cases.items():
        files.bind(bank / (key + ".wav"), case["sha256"])
    corpus, events, frozen, verified = vp2.bind(
        split, bank, capture, reads, phase, PHASE[split]
    )
    require(
        same(list(corpus.values()), list(cases.values()))
        and same(frozen, list(baseline.values()))
        and list(verified) == [r["id"] for r in frozen if r["kind"] == 5],
        "sv1_h90",
    )
    signature = matrix.pair_signature(*basis)
    alters = {k: {"base": v["base"]} for k, v in verified.items()}
    for engine in ENGINES:
        evidence = _outputs(
            directory / engine, files, index[engine + "/output.pins"], engine, split
        )
        column = _column(evidence, basis, signature)
        for k, variants in alters.items():
            variants[engine] = column[k]
    files.verify()
    return corpus, events, frozen, alters


def load(root: Path, split: str) -> tuple[dict, list, list, dict]:
    """Return VP2's original inputs plus unmodified first SM1R readings, by crop."""
    try:
        return _load(root, split)
    except Invalid:
        raise
    except Exception:
        # Neither decoder data nor untrusted filenames belong in error output.
        raise Invalid("sv1_invalid_input") from None
