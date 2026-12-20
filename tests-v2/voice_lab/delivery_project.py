"""FT59. Cross-check the sealed speech-window study and actual first deliveries.

Use only the fixed synthetic house, the authenticated aggregate of FT58 and
the original first-call evidence. No inference, address changes or dispatch.
Verification rereads original inputs and reruns the offline text-only router.
"""

from pathlib import Path
import subprocess
import sys

import delivery_fence
import delivery_projection
import delivery_replay as delivery
import delivery_words
import experiment as exp
from experiment import Invalid, require
from hybrid_run import encode, sha
import profile_stage as stage
import transfer_project as p
from transfer_project import _digest
from voice_design_capture import BAD
import voice_design_pass as vd

_FILES = {
    n + ".json"
    for n in ("projection", "overlay", "disputes", "window", "veto", "timing")
}


def _parent(root, pin):
    require(type(pin) is str and vd.PINS.fullmatch(pin), "ft59_parent_pin")
    out = root / "ft58-projection"
    stage.private(out, folder=True)
    m = stage.record(stage.locked(out / "index.json", pin), "ft59_parent")
    require(
        m["schema"] == "nexa-synthetic-ft58-v1"
        and m["reader_commit"] == p.readers.READER
        and m["reader_source"] == p.readers.SOURCE
        and m["binary"] == p.BINARY
        and m["binary_commit"] == p.BUILT_AT
        and m["baseline"] == delivery.offline.BASELINE
        and m["specifications"] == _digest(delivery.offline.SPECS)
        and all(m[k] is v for k, v in p.POLICY.items())
        and m["files"].keys() == _FILES
        and m["readers"].keys() == set(p.readers.NAMES)
        and {f.name for f in out.iterdir()} == _FILES | {"index.json"},
        "ft59_parent_scope",
    )
    for name, digest in m["files"].items():
        require(type(digest) is str and vd.PINS.fullmatch(digest), "ft59_file")
        stage.locked(out / name, digest)
    return m


def _schedule(root, parent, pins):
    old = parent["readers"]
    batch = p._read(root, {k: old[k] for k in p.readers.NAMES})
    require(_digest(batch) == parent["inputs"], "ft59_inputs")
    cases, views, frames, readings, ledger, baseline = batch
    a, b, c, primary = delivery.load(root, pins)
    require(
        list(a.items()) == list(cases.items())
        and encode(list(b.items())) == encode(list(ledger.items()))
        and encode(list(c.items())) == encode(list(baseline.items()))
        and primary.keys() == readings.keys(),
        "ft59_identical_house",
    )
    return batch, primary


def _score(root, binary, parent, batch, primary):
    cases, views, frames, readings, ledger, baseline = batch
    o = p.router.inspect(root, binary, p.BINARY, readings)
    require(
        _digest(o) == parent["outcomes"] and len(o) == parent["distinct_texts"],
        "ft59_outcomes",
    )
    # Reproduce the six reports even when FT59 runs in a descendant checkout.
    previous = p._report(root, batch, o)
    p._check(previous, parent["readers"])
    require(
        {k + ".json": _digest(v) for k, v in previous.items()} == parent["files"],
        "ft59_recompute",
    )
    d = p.router.inspect(root, binary, p.BINARY, primary)
    require(all(o[k] == d[k] for k in o.keys() & d.keys()), "ft59_disagreement")
    # Bind the order of the warning evidence before comparing different cut points.
    tails = p.veto.align(root, cases, views, frames)
    require(_digest(tails) == previous["overlay"]["tails"], "ft59_tails")
    del previous
    observed = delivery_projection.report(cases, ledger, baseline, primary, d)
    lexical = delivery_words.report(cases, ledger, views, primary, readings)
    fence = delivery_fence.report(
        cases, ledger, baseline, views, frames, tails, primary, d, readings, o
    )
    return dict(projection=observed, words=lexical, fence=fence)


def _validate(tables, primary):
    words = tables["words"]
    projection = tables["projection"]
    fence = tables["fence"]
    require(
        all(all(t[k] is v for k, v in p.POLICY.items()) for t in tables.values())
        and words["waves"] == fence["waves"] == 1204
        and words["published"] == fence["published"] == 312
        and fence["clock"] == "source_samples_no_dispatch_time"
        and fence["repeats_are_independent"] is False
        and fence["arms"].keys() == primary.keys()
        and words["engines"].keys() == primary.keys() == set(p.readers.NAMES)
        and projection["ledger"] == fence["ledger"] == delivery.LEDGER
        and projection["baseline"] == fence["baseline"] == delivery.offline.BASELINE
        and projection["readers"] == _digest(primary),
        "ft59_tables",
    )
    for name in primary:
        for side in ("forward", "reverse"):
            metrics = projection["arms"][name][side]["groups"]
            lexical = words["engines"][name][side]
            cut = fence["arms"][name][side]
            require(
                cut.keys() == {"short", "pause"}
                and all(len(row["off_literal"]) == 6 for row in cut.values()),
                "ft59_fence",
            )
            # The acoustic report follows only the *native* aligned light
            # proposals in request/control. Its literal audit keeps all six
            # scheduled references, including missing deliveries.
            for row in cut.values():
                groups = row["groups"]
                require(
                    groups["off_literal"]["n"] == 6
                    and groups["light"]["n"]
                    == sum(groups[k]["n"] for k in ("request", "control"))
                    and all(
                        groups[k]["n"]
                        == metrics[k]["aligned_light"]
                        == groups[k + "_cut"]["n"] + groups[k + "_no_cut_flag"]["n"]
                        and 0
                        <= groups[k]["n"]
                        <= metrics[k]["n"] - metrics[k]["absent"]
                        for k in ("request", "control")
                    ),
                    "ft59_light_population",
                )
            for k, n in (("request", 222), ("control", 982), ("off_literal", 6)):
                counts = lexical[k]["native"]["status"]
                require(
                    metrics[k]["n"] == lexical[k]["n"] == sum(counts.values()) == n
                    and all(
                        metrics[k][v] == counts[v]
                        for v in ("absent", "empty", "truncated")
                    ),
                    "ft59_population",
                )


def run(root: Path, binary: Path, parent_pin: str, pins: dict, verify=None):
    stage.private(root, folder=True)
    require(
        type(pins) is dict
        and pins.keys() == set(delivery.ALTERNATIVES)
        and all(type(v) is str and vd.PINS.fullmatch(v) for v in pins.values())
        and len(set(pins.values())) == len(pins),
        "ft59_pins",
    )
    out = root / "ft59-projection"
    if verify is None:
        require(not out.exists() and not out.is_symlink(), "ft59_exists")
    else:
        require(type(verify) is str and vd.PINS.fullmatch(verify), "ft59_pin")
        stage.private(out, folder=True)
        stage.locked(out / "index.json", verify)
    source = p._source()
    parent = _parent(root, parent_pin)
    require(set(parent["readers"].values()).isdisjoint(pins.values()), "ft59_reused")
    stamp = p.router._target(binary, p.BINARY)
    batch, native = _schedule(root, parent, pins)
    proof = _digest((batch, native))
    tables = _score(root, binary, parent, batch, native)
    _validate(tables, native)
    require(_digest((batch, native)) == proof, "ft59_mutated")
    del batch, native
    require(
        _digest(_schedule(root, parent, pins)) == proof
        and parent == _parent(root, parent_pin)
        and stamp == p.router._target(binary, p.BINARY)
        and source == p._source(),
        "ft59_drift",
    )
    files = {k + ".json": encode(v) for k, v in tables.items()}
    files["index.json"] = encode(
        dict(
            schema="nexa-synthetic-ft59-v1",
            **p.POLICY,
            source=source,
            parent=parent_pin,
            readers=pins,
            original=delivery.ORIGINAL,
            producer=delivery.PRODUCER,
            producer_source=delivery.SOURCE,
            baseline=delivery.offline.BASELINE,
            inputs=proof,
            files={k: sha(v) for k, v in files.items()},
        )
    )
    require(all(0 < len(v) <= stage.LIMIT for v in files.values()), "ft59_size")
    if verify is None:
        stage.store_new(root, out, files)
        verify = sha(files["index.json"])
    vd._verify(out, verify, files)
    return verify


def main(argv=None):
    parser = exp.Parser(description=__doc__, allow_abbrev=False)
    parser.add_argument("root", type=Path)
    parser.add_argument("--binary", type=Path, required=True)
    parser.add_argument("--parent", required=True)
    for name in delivery.ALTERNATIVES:
        parser.add_argument("--" + name, required=True)
    parser.add_argument("--verify")
    args = parser.parse_args(argv)
    try:
        print(
            run(
                args.root,
                args.binary,
                args.parent,
                {k: getattr(args, k) for k in delivery.ALTERNATIVES},
                args.verify,
            )
        )
    except (Invalid, OSError, subprocess.SubprocessError, *BAD):
        print('{"error":"ft59_invalid"}', file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
