"""FT93-R. Replay sealed FT89-R and optional FT92-W pairs without decoding.

Rebuild each reader's complete receipt on the shared FT85 matrix first.
Each FT93-C report uses one pass throughout. Divergence compares exact
(text, status, tokens) per PCM in canonical order even when both reports
are byte-identical. Times are authenticated but excluded from that test.
"""

from pathlib import Path
import subprocess
import sys

import experiment as exp
from experiment import Invalid, require
from hybrid_run import encode, sha
import prefix_consensus as consensus
import prefix_readers as base
import prefix_whisper as whisper
import profile_stage as store
from voice_design_bank import _pin, _snapshot
from voice_design_capture import BAD
import voice_design_pass as vd


# Historical git and SHA-256 of each complete encoded producer source.
PRODUCERS = {
    "ft89r": (
        "7b0dfde1fac69b3b804c28b5f44d4c5e816518e6",
        "83c6465756bd022cccbd69f2ba7a30dea85a219b53e7d19a5bd8c5f1a49a6371",
    ),
    "ft92w": (
        "2ff6e194f711fd3783a59d4de90156cfcd253d6f",
        "be66591084ea71a2acb32cf8b747d7bab1ef4a245dc914ddbb9b78387c855de8",
    ),
}
ORDERS = ("forward", "reverse")


def _sources(extended):
    current = {"ft89r": base._source()}
    git = current["ft89r"]["reader"]["git"]
    if extended:
        current["ft92w"] = whisper._source()
    for kind, source in current.items():
        # Bind all modules and worker hashes, keeping the evaluator separate.
        revision, pin = PRODUCERS[kind]
        reader = source["reader"]
        original = dict(source, reader=dict(reader, git=revision))
        require(reader["git"] == git and sha(encode(original)) == pin, "ft93r_source")
    return dict(
        git=git,
        metric=exp.digest(Path(consensus.__file__)),
        replay=exp.digest(Path(__file__)),
        producers={k: PRODUCERS[k] for k in current},
    )


def _specs(values):
    require(type(values) is list and len(values) in (5, 7), "ft93r_count")
    names = consensus.NAMES + (consensus.OPTIONAL if len(values) == 7 else ())
    pins = {}
    for spec in values:
        require(type(spec) is str, "ft93r_spec")
        name, _, pin = spec.partition("=")
        require(name in names and name not in pins, "ft93r_name")
        pins[name] = _pin(pin)
    require(len(set(pins.values())) == len(names), "ft93r_duplicate")
    return {k: pins[k] for k in names}


def _kind(name):
    return "ft92w" if name in consensus.OPTIONAL else "ft89r"


def _reader(folder, pin, suite, geometry, name, inputs):
    raw = store.locked(folder / "index.json", pin)
    index = store.record(raw, "ft93r_index")
    source, engine = index["source"], index["engine"]
    revision, seal = PRODUCERS[_kind(name)]
    require(
        index["bank"] == suite
        and index["geometry"] == geometry
        and index["name"] == name
        and source["reader"]["git"] == revision
        and sha(encode(source)) == seal,
        "ft93r_identity",
    )
    if name in consensus.OPTIONAL:
        expected = whisper._engine(name, engine["decoder"]["backend"])
        require(encode(engine) == encode(expected), "ft93r_whisper")
    else:
        require(
            name in vd.MODELS and sha(encode(engine)) == base.CONTEXT[name],
            "ft93r_engine",
        )

    # Read passes once. _outputs validates order, samples, timings, read
    # fields and both complete per-reader reports against this inventory.
    body = store.locked(folder / "passes.json", _pin(index["files"]["passes.json"]))
    observed = store.record(body, "ft93r_passes")
    files = base._outputs(source, suite, geometry, name, engine, inputs, observed)
    if name in consensus.OPTIONAL:
        rebuilt = store.record(files["index.json"], "ft93r_index")
        files["index.json"] = encode(dict(rebuilt, schema=whisper.SCHEMA))
    require(
        {p.name for p in folder.iterdir()} == files.keys()
        and files["index.json"] == raw
        and files["passes.json"] == body
        and all(
            store.locked(folder / k, sha(files[k])) == files[k]
            for k in ("forward.json", "reverse.json")
        ),
        "ft93r_receipt",
    )
    columns = [{r["key"]: r["read"] for r in rows} for rows in observed["passes"]]
    seals = [sha(encode([(k, reads[k]) for k in inputs[-1]])) for reads in columns]
    stats = index["summary"]
    require((seals[0] != seals[1]) == bool(stats["divergent"]), "ft93r_content")
    return columns, dict(
        index_sha256=pin,
        engine_sha256=sha(encode(engine)),
        forward_sha256=seals[0],
        reverse_sha256=seals[1],
        divergent=stats["divergent"],
        differences=stats["differences"],
    )


def _outputs(inputs, columns, readers, suite, geometry, source):
    slots, runs, pcm = inputs
    order = sha(encode(list(pcm)))
    files = {}
    for i, direction in enumerate(ORDERS):
        result = consensus.report(slots, runs, {k: c[i] for k, c in columns.items()})
        require(
            result["order_sha256"] == order
            and result["slots"] == len(slots)
            and result["distinct_pcm"] == len(pcm),
            "ft93r_order",
        )
        files[direction + ".json"] = encode(result)
    divergent = any(r["divergent"] for r in readers.values())
    reports_differ = files["forward.json"] != files["reverse.json"]
    require(divergent or not reports_differ, "ft93r_repeat")
    files["index.json"] = encode(
        dict(
            schema="nexa-synthetic-ft93r-v1",
            synthetic_only=True,
            production_authorized_by_report=False,
            independent_validation=False,
            physical_actions_measured=False,
            functional_success_measured=False,
            source=source,
            bank=suite,
            geometry=geometry,
            slots=len(slots),
            distinct_pcm=len(pcm),
            order_sha256=order,
            readers=readers,
            divergent=divergent,
            reports_differ=reports_differ,
            files={k: sha(v) for k, v in files.items()},
        )
    )
    require(all(0 < len(body) <= store.LIMIT for body in files.values()), "ft93r_size")
    return files


def _run(root, suite, geometry, readers, verify):
    require(type(suite) is str and suite in base.bank.FOLDERS, "ft93r_bank")
    _pin(geometry)
    pins = _specs(readers)
    store.private(root, folder=True)
    out = root / f"ft93r-{suite}-{len(pins)}"
    if verify is None:
        require(not out.exists() and not out.is_symlink(), "ft93r_exists")
    else:
        _pin(verify)
        output_stamp = _snapshot(out)

    folders = {k: root / f"{_kind(k)}-{suite}-{k}" for k in pins}

    def stamps():
        return [
            _snapshot(p)
            for p in (
                root / ("ft85r-" + suite),
                root / base.bank.FOLDERS[suite],
                *folders.values(),
            )
        ]

    source = _sources(len(pins) == 7)
    before = stamps()
    inputs = base._inventory(root, suite, geometry)
    keys = list(inputs[-1])
    columns, summaries = {}, {}
    for name, folder in folders.items():
        columns[name], summaries[name] = _reader(
            folder, pins[name], suite, geometry, name, inputs
        )
    files = _outputs(inputs, columns, summaries, suite, geometry, source)
    del inputs, columns
    require(
        list(base._inventory(root, suite, geometry)[-1]) == keys
        and _sources(len(pins) == 7) == source
        and stamps() == before,
        "ft93r_drift",
    )
    if verify is None:
        store.store_new(root, out, files)
        verify = sha(files["index.json"])
        output_stamp = _snapshot(out)
    vd._verify(out, verify, files)
    require(_snapshot(out) == output_stamp and stamps() == before, "ft93r_changed")
    return verify


def run(root: Path, suite: str, geometry: str, readers: list[str], verify=None):
    try:
        return _run(root, suite, geometry, readers, verify)
    except (*BAD, RuntimeError):
        raise Invalid("ft93r_input") from None


def main(argv=None):
    p = exp.Parser(description=__doc__, allow_abbrev=False)
    p.add_argument("root", type=Path)
    p.add_argument("suite", choices=tuple(base.bank.FOLDERS))
    p.add_argument("--geometry", required=True, action="append")
    p.add_argument("--readers", required=True, nargs="+", action="append")
    p.add_argument("--verify", action="append", default=[])
    a = p.parse_args(argv)
    try:
        require(
            len(a.geometry) == len(a.readers) == 1 and len(a.verify) <= 1, "ft93r_args"
        )
        print(run(a.root, a.suite, a.geometry[0], a.readers[0], *a.verify))
    except (Invalid, OSError, subprocess.SubprocessError):
        print("FT93-R invalid", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
