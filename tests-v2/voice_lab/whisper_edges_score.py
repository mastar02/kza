"""WLA6. Reproduce paired lexical scores and Rust projections from a sealed ledger."""

import os
from pathlib import Path
import re

import experiment as exp
from experiment import require
from hybrid_run import encode, sha
import profile_stage as stage
import whisper_edges_cache as enc
import whisper_edges_decode as decoder
import whisper_edges_router as route
import whisper_edges_run as read
import whisper_edges_words as words

REPORT = "wla6-score1"
INDEX = "index.json"
BINARY = "3b99d4103dbee052b422844355e62e64ef1ede4eadc813b353c50ce9081f85ed"
SCRIPTS = "7b18a55c1105dcb228c8c0347ae6e530b3bc3d531c15acefcc2179e6834fb78f"
VOLUMES = {
    "ba1": (222, 982, 0, (312, 1204, 1204)),
    "vd54": (120, 120, 4, (198, 235, 235)),
}


def _digest(value):
    return sha(encode(value))


def _cell(w, r):
    total = w["n"]
    require(
        total == r["n"]
        and w["unpublished"] + w["failed"] == r["missing"]
        and w["truncated"] == r["truncated"]
        and w["empty"] == r["empty"]
        and w["nonword_only"] == r["nonword_only"]
        and r["missing"] + r["truncated"] + r["empty"] + r["read"] == total
        and 0 <= w["exact"] <= r["read"]
        and w["initial_nexa_correct"] + w["missed_initial_nexa"] == w["named_reference"]
        and w["initial_nexa_correct"] + w["initial_nexa_without_address"]
        == w["initial_nexa"],
        "wla6_denominator",
    )


def _tables(lexical, projections, metrics):
    require(
        lexical["signals"] == metrics["signals"] == enc.N
        and metrics["rows"] == 6 * enc.N
        and lexical["banks"].keys() == projections.keys() == VOLUMES.keys(),
        "wla6_population",
    )
    for bank, (requests, controls, holes, views) in VOLUMES.items():
        table = lexical["banks"][bank]
        size = table["cohorts"]
        require(
            (size["request"], size["control"], size["failed"])
            == (requests, controls, holes),
            "wla6_cohorts",
        )
        for order in decoder.ORDERS:
            word = table[order]["by_view"]
            router = projections[bank][order]["views"]
            for view, count in zip(enc.inputs.VIEWS, views, strict=True):
                for arm in decoder.ARMS:
                    left, right = word[view][arm], router[view][arm]
                    require(
                        right.keys() == size.keys()
                        and left.keys() == size.keys() - {"failed"}
                        and right["failed"]["all"]["missing"] == holes
                        and sum(left[k]["present"]["n"] for k in ("request", "control"))
                        == count,
                        "wla6_scope",
                    )
                    for k, scores in left.items():
                        obs = right[k]
                        require(
                            scores["all"]["n"] == size[k]
                            and scores["delivered"]["n"]
                            == obs["all"]["empty"] + obs["all"]["read"],
                            "wla6_total",
                        )
                        _cell(scores["all"], obs["all"])
                        if view == "native":
                            _cell(scores["present"], obs["unknown"])
                        else:
                            _cell(scores["closed"], obs["closed"])
                            _cell(scores["open"], obs["open"])
                            require(
                                scores["closed"]["n"] + scores["open"]["n"]
                                == scores["present"]["n"],
                                "wla6_closure",
                            )
        if "decoder_order" not in metrics["blocked_by"]:
            require(
                encode(table["forward"]) == encode(table["reverse"])
                and encode(projections[bank]["forward"])
                == encode(projections[bank]["reverse"]),
                "wla6_disagreement",
            )


def _materials(root, binary, encoder, ledger):
    evaluator = Path(__file__).resolve(strict=True)
    code = exp.digest(evaluator)
    # The input ledger must exist. Never fall back to generating new readings.
    seal, keys, passes, evidence = read._flight(root, encoder, ledger)
    require(
        seal == ledger
        and _digest(evidence) == ledger
        and evidence["metrics"]["ledger"] == evidence["ledger"],
        "wla6_result",
    )
    pcm, layout, overlap = enc.inputs.load(root)
    # The decoder authenticates the digest, not the potentially large
    # overlap map. Recompute it from the original canonical encoding.
    require(
        keys == enc._catalog(pcm, layout, overlap)
        and _digest(overlap) == evidence["overlap"] == enc.OVERLAP,
        "wla6_rebind",
    )
    del pcm
    cases = words.cases(root)
    require(_digest(cases) == SCRIPTS, "wla6_references")
    words.check_order(root, cases)
    groups = words.cohorts(cases, layout, overlap)
    before = _digest((keys, passes, cases, layout, overlap))
    outcomes = route.inspect(root, binary, BINARY, keys, passes)
    digest = _digest(outcomes)
    lexical = words.report(cases, layout, overlap, keys, passes)
    projected = route.report(cases, layout, groups, keys, passes, outcomes)
    _tables(lexical, projected, evidence["metrics"])
    require(
        _digest((keys, passes, cases, layout, overlap)) == before
        and groups == words.cohorts(cases, layout, overlap)
        and _digest(outcomes) == digest
        and _digest(evidence) == ledger
        and evidence["source"] == enc._source()
        and exp.digest(evaluator) == code,
        "wla6_projection_drift",
    )
    payloads = {"words.json": encode(lexical), "routes.json": encode(projected)}
    header = dict(
        schema="wla6-comparison-v1",
        synthetic_only=True,
        independent_validation=False,
        production_authorized_by_report=False,
        physical_actions_measured=False,
        repeats_are_independent=False,
        plan=enc.PLAN,
        source=evidence["source"],
        evaluator=code,
        overlap=enc.OVERLAP,
        encoder=encoder,
        reads=ledger,
        binary=BINARY,
        references=SCRIPTS,
        inputs=before,
        outcomes=digest,
        distinct_texts=len(outcomes),
        decoder=evidence["metrics"],
        files={k: sha(raw) for k, raw in payloads.items()},
    )
    return {INDEX: encode(header), **payloads}


def _verify(root, seal, files=None):
    path = root / REPORT
    node = stage.private(path, folder=True)
    entries = {k: path / k for k in (INDEX, "words.json", "routes.json")}
    require(set(path.iterdir()) == set(entries.values()), "wla6_files")
    before = exp.stamps(entries)
    raw = stage.locked(entries[INDEX], seal)
    header = stage.record(raw, "wla6_index")
    require(
        encode(header) == raw
        and type(header) is dict
        and type(header.get("files")) is dict
        and header["files"].keys() == entries.keys() - {INDEX},
        "wla6_index",
    )
    current = {INDEX: raw}
    for name, pin in header["files"].items():
        require(_pin(pin), "wla6_table")
        current[name] = stage.locked(entries[name], pin)
    require(
        (files is None or current == files)
        and set(path.iterdir()) == set(entries.values())
        and before == exp.stamps(entries)
        and os.path.samestat(node, stage.private(path, folder=True)),
        "wla6_repeat",
    )
    return header


def _pin(value):
    return type(value) is str and re.fullmatch(enc.cache.DIGEST, value) is not None


def run(root, binary, encoder, ledger, verify=None):
    require(_pin(encoder) and _pin(ledger), "wla6_seals")
    stage.private(root, folder=True)
    path = root / REPORT
    if verify is None:
        require(not path.exists() and not path.is_symlink(), "wla6_new")
    else:
        require(_pin(verify), "wla6_report_pin")
        old = _verify(root, verify)
        require(
            old.get("reads") == ledger and old.get("encoder") == encoder, "wla6_parents"
        )
    files = _materials(root, binary, encoder, ledger)
    pin = sha(files[INDEX])
    if verify is None:
        stage.store_new(root, path, files)
    else:
        require(pin == verify, "wla6_reproduce")
    _verify(root, pin, files)
    return pin


def main(argv=None):
    parser = exp.Parser(description=__doc__, allow_abbrev=False)
    parser.add_argument("root", type=Path)
    parser.add_argument("binary", type=Path)
    parser.add_argument("encoder")
    parser.add_argument("reads")
    parser.add_argument("--verify")
    args = parser.parse_args(argv)
    try:
        print(run(args.root, args.binary, args.encoder, args.reads, args.verify))
        return 0
    except (Exception, KeyboardInterrupt):
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
