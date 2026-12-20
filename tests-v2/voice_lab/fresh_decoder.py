"""VN99-D. Read the frozen synthetic VD86 matrices with WLA6 on CPU.

Read both orders and all three arms. Reopening the token ledger never runs
inference. Keep every (text, ended) in memory, including truncated hypotheses
and order disagreements. Neither supplies an implicit vote or an action.
"""

from contextlib import redirect_stderr, redirect_stdout
import os
from pathlib import Path
import resource
import sys
import time

import experiment as exp
from experiment import require
from hybrid_run import encode, sha
import profile_stage as stage
import transfer_project as project
from voice_design_capture import BAD
import whisper_edges_decode as decoder
import whisper_edges_run as wla
import whisper_lateral_run as prior

TRIAL = "vn99-read1"
ASSETS = "vn99-enc1"


def _inputs(root, baseline, encoder):
    import fresh_encoder as enc

    require(
        enc.ASSETS == ASSETS
        and Path(__file__).resolve().parent == exp.LAB
        and all(
            Path(m.__file__).resolve().parent == exp.LAB
            for m in (enc, decoder, wla, prior, prior.model, stage, project)
        ),
        "vn99d_modules",
    )
    decoder._recipe()
    keys, pins, expected = enc.authenticated(root, baseline, encoder)
    # Distinct waveform hashes may share a quantized matrix. Preserve every
    # positional pin, including repetitions, without sorting or deduplication.
    require(
        decoder._hashes(keys)
        and len(set(keys)) == len(keys)
        and decoder._hashes(pins)
        and len(pins) == len(keys)
        and type(expected) is dict
        and expected["schema"] == "vn99-encoder-v1"
        and expected["baseline"] == baseline
        and all(expected[k] is v for k, v in project.POLICY.items() if k in expected)
        and type(expected["unique"]) is int
        and expected["unique"] == len(keys)
        and expected["order"] == sha(encode(keys))
        and decoder._hashes([expected["layout"]])
        and type(expected["overlap"]) is dict
        and encode(expected["source"]) == encode(project._source()),
        "vn99d_inventory",
    )
    receipts, adapters = wla._adapters(root)
    require(
        sha(encode(receipts)) == wla.RECEIPTS
        and adapters.keys() == receipts.keys() == set(decoder.ARMS[1:])
        and all(
            type(raw) is bytes and raw and sha(raw) == receipts[name]["sha256"]
            for name, raw in adapters.items()
        ),
        "vn99d_adapters",
    )
    context = dict(
        schema="vn99-reads-v1",
        **project.POLICY,
        baseline=baseline,
        encoder=encoder,
        expected_sha256=sha(encode(expected)),
        source=expected["source"],
        order=expected["order"],
        layout=expected["layout"],
        overlap=sha(encode(expected["overlap"])),
        matrices_sha256=sha(encode(pins)),
        training=receipts,
        recipe=decoder.RECIPE,
        config=prior.model.CONFIG.copy(),
        batch=1,
    )
    return keys, pins, adapters, context


def _stamp(keys, pins, adapters, context):
    # Compare immutable snapshots even if a dependency reuses a mutable object.
    weights = {name: sha(value) for name, value in adapters.items()}
    return sha(encode([keys, pins, weights, context]))


def _predict(root, pins, keys, adapters, origin):
    # WLA6's launcher fixes the previous cache directory. Use the same decoder
    # on the authenticated VD86 directory without changing any module globals.
    torch = prior.model.runtime()
    start, cpu = time.perf_counter_ns(), time.process_time_ns()
    net = prior.model.Decoder(torch, root)
    try:
        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        load = dict(
            wall_ns=time.perf_counter_ns() - start,
            cpu_ns=time.process_time_ns() - cpu,
            peak_rss_kib=(peak + 1023) // 1024 if sys.platform == "darwin" else peak,
        )
        require(sha(net.adapter.export()) == origin, "vn99d_initial")
        tape, cost = decoder.predict(net, root / ASSETS, pins, keys, adapters)
        require(sha(net.adapter.export()) == origin, "vn99d_restored")
        return tape, load, cost, (net.tokenizer, net.suppressed, net.begin)
    finally:
        net.adapter.remove()


def _flight(root, baseline, encoder, verify):
    require(
        isinstance(root, Path) and decoder._hashes([baseline, encoder]),
        "vn99d_pins",
    )
    stage.private(root, folder=True)
    path = root / TRIAL
    if verify is None:
        require(not path.exists() and not path.is_symlink(), "vn99d_new")
    else:
        previous, doc, tape = prior._open(root, TRIAL, verify, ledger=True)

    inputs = _inputs(root, baseline, encoder)
    keys, pins, adapters, context = inputs
    before = _stamp(*inputs)
    if verify is None:
        tape, load, cost, lexicon = _predict(
            root, pins, keys, adapters, context["training"]["wla1"]["initial"]
        )
    else:
        require(
            doc.keys() == context.keys() | {"load", "resources", "metrics", "ledger"}
            and doc["ledger"] == sha(tape)
            and encode({k: doc[k] for k in context}) == encode(context),
            "vn99d_context",
        )
        load, cost = doc["load"], doc["resources"]
        lexicon = wla.greedy._lexicon(root)

    require(
        prior._times(load)["peak_rss_kib"] <= prior._times(cost)["peak_rss_kib"],
        "vn99d_peak",
    )
    readings, metrics = decoder.decode(tape, keys, *lexicon)
    data = dict(**context, load=load, resources=cost, metrics=metrics, ledger=sha(tape))
    raw = encode(data)
    pin = sha(raw)
    checked = _inputs(root, baseline, encoder)
    require(before == _stamp(*checked) == _stamp(*inputs), "vn99d_changed")
    if verify is None:
        stage.store_new(root, path, {prior.INDEX: raw, prior.TAPE: tape})
    else:
        require(raw == previous and pin == verify, "vn99d_report")
    body, _, recorded = prior._open(root, TRIAL, pin, ledger=True)
    require(body == raw and tape == recorded, "vn99d_saved")
    return pin, keys, readings, data


def verified(root: Path, baseline: str, encoder: str, seal: str):
    """Require an existing sealed flight and return keys, readings and receipt."""
    require(decoder._hashes([seal]), "vn99d_seal")
    try:
        return _flight(root, baseline, encoder, seal)[1:]
    except (ImportError, OSError, *BAD):
        raise exp.Invalid("vn99d_replay") from None


def main(argv=None):
    parser = exp.Parser(description=__doc__, allow_abbrev=False)
    parser.add_argument("root", type=Path)
    parser.add_argument("baseline")
    parser.add_argument("encoder")
    parser.add_argument("--verify", action="append")
    args = parser.parse_args(argv)
    try:
        [check] = args.verify or [None]
        with (
            open(os.devnull, "w") as sink,
            redirect_stdout(sink),
            redirect_stderr(sink),
        ):
            pin = _flight(args.root, args.baseline, args.encoder, check)[0]
        print(pin)
        return 0
    except (Exception, KeyboardInterrupt):
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
