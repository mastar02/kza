"""WLA6. Reuse two frozen adapters and compare them with greedy base Turbo."""

from pathlib import Path
import resource
import time

import experiment as exp
from experiment import require
from hybrid_run import encode, sha
import profile_stage as stage
import whisper_contrast_greedy as greedy
import whisper_edges_cache as enc
import whisper_edges_decode as decoder
import whisper_lateral_run as prior
import whisper_residual_cache as residual

TRIAL = "wla6-read1"
RECEIPTS = "77bd7ec9e38398baa12c026b59576256cdf1c3ab7f11c041eb6e64a4b7961203"


def _adapters(root):
    # WLA1's receipt does not bind whisper_cache.py. WLA2 does, and predates
    # the CLI-only ImportError change. WLA4 verifies both exact source hashes.
    t, cache, pin, producer, folder, seal, code = prior.TRAINED["wla1"]
    info = t._identity(root, root / cache, pin, producer, code)
    result, one = t.read(root, root / folder, seal, info)
    a = dict(
        source=code, seal=seal, sha256=sha(one), initial=result["passes"][0]["origin"]
    )
    b, two = residual.adapter(root)
    require(
        a["initial"] == b["initial"] and a["sha256"] != b["sha256"],
        "wla6_adapters",
    )
    return dict(wla1=a, wla2=b), dict(wla1=one, wla2=two)


def _inputs(root, encoder):
    keys, pins, expected = enc.authenticated(root, encoder)
    receipts, adapters = _adapters(root)
    require(sha(encode(receipts)) == RECEIPTS, "wla6_receipts")
    decoder._recipe()
    return (
        keys,
        pins,
        adapters,
        dict(
            schema="wla6-reads-v1",
            synthetic_only=True,
            production_authorized_by_report=False,
            independent_validation=False,
            physical_actions_measured=False,
            source=expected["source"],
            plan=enc.PLAN,
            order=enc.ORDER,
            layout=enc.LAYOUT,
            overlap=enc.OVERLAP,
            encoder=encoder,
            training=receipts,
            recipe=decoder.RECIPE,
            config=prior.model.CONFIG,
            batch=1,
        ),
    )


def _predict(root, pins, keys, adapters, origin):
    torch = prior.model.runtime()
    start, cpu = time.perf_counter_ns(), time.process_time_ns()
    net = prior.model.Decoder(torch, root)
    try:
        load = dict(
            wall_ns=time.perf_counter_ns() - start,
            cpu_ns=time.process_time_ns() - cpu,
            peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        )
        require(sha(net.adapter.export()) == origin, "wla6_initial")
        tape, cost = decoder.predict(net, root / enc.ASSETS, pins, keys, adapters)
        require(sha(net.adapter.export()) == origin, "wla6_restored")
        return tape, load, cost, (net.tokenizer, net.suppressed, net.begin)
    finally:
        net.adapter.remove()


def _flight(root, encoder, verify=None):
    stage.private(root, folder=True)
    path = root / TRIAL
    if verify is None:
        require(not path.exists() and not path.is_symlink(), "wla6_new")
    else:
        previous, doc, tape = prior._open(root, TRIAL, verify, ledger=True)
    keys, pins, adapters, context = _inputs(root, encoder)
    stamp = sha(encode(context))
    if verify is None:
        tape, load, cost, lexicon = _predict(
            root, pins, keys, adapters, context["training"]["wla1"]["initial"]
        )
    else:
        load, cost = doc["load"], doc["resources"]
        lexicon = greedy._lexicon(root)
    readings, metrics = decoder.decode(tape, keys, *lexicon)
    data = dict(
        **context,
        load=prior._times(load),
        resources=prior._times(cost),
        metrics=metrics,
        ledger=sha(tape),
    )
    raw = encode(data)
    require(load["peak_rss_kib"] <= cost["peak_rss_kib"], "wla6_peak")
    require(
        stamp == sha(encode(context))
        and _inputs(root, encoder) == (keys, pins, adapters, context),
        "wla6_input_drift",
    )
    pin = sha(raw)
    if verify is None:
        stage.store_new(root, path, {prior.INDEX: raw, prior.TAPE: tape})
    else:
        require(raw == previous and pin == verify, "wla6_report")
    body, _, recorded = prior._open(root, TRIAL, pin, ledger=True)
    require(body == raw and tape == recorded, "wla6_saved")
    return pin, keys, readings, data


def run(root, encoder, verify=None):
    return _flight(root, encoder, verify)[0]


def main(argv=None):
    parser = exp.Parser(description=__doc__, allow_abbrev=False)
    parser.add_argument("root", type=Path)
    parser.add_argument("encoder")
    parser.add_argument("--verify")
    args = parser.parse_args(argv)
    try:
        print(run(args.root, args.encoder, args.verify))
        return 0
    except (Exception, KeyboardInterrupt):
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
