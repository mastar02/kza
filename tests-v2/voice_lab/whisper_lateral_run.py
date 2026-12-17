"""WLA3. Run two frozen adapters, then score in the original BA15 context."""

import argparse
from pathlib import Path
import re
import resource
import time

import experiment as exp
from experiment import require
import granite_inputs as gr
from hybrid_run import encode, sha
import profile_stage as stage
import whisper_contrast_greedy as prior
import whisper_contrast_training as second
import whisper_lateral_cache as enc
import whisper_lateral_decode as decoder
import whisper_lowrank as model
import whisper_training as first

TRAINED = {
    "wla1": (
        first,
        "wla-enc1",
        "b5d5af7bec1f1d1b185cf7f7f7788ede5fedf9e4c36f3176da6e5f7d2d32bc68",
        "2df188835c3eef0feef76fe73687351d8d1d3c78",
        "wla-fit1",
        "b5a47f28916407e47a3c2e17da8c33802f337d58d2988d2869a72da701f0c886",
        "8c6a5765df90963a4dd2973c6407b0ab81fc42fd",
    ),
    "wla2": (
        second,
        "wla2-enc1",
        "c2c230ab1e5bb9786825f3aa45222d57060d282cfd7fff3cf3e5b9aefa220951",
        "0aeaf5d00f9cf74e109df72f56224ca4586d53a7",
        "wla2-fit1",
        "89cdd388d2233784dca8f218b707c70aa3c06ce48459ffc506453a04613296ac",
        "2ed60e3ec8167fe446c917b1737c7530e0fb8cee",
    ),
}
TRIAL = "wla3-read1"
REPORT = "wla3-score1"
INDEX = "index.json"
TAPE = "tokens.jsonl"
ORDERS = ("forward", "reverse")


def _adapters(root):
    receipts = {}
    tensors = {}
    for name, (trainer, cache, pin, producer, folder, seal, code) in TRAINED.items():
        info = trainer._identity(root, root / cache, pin, producer, code)
        result, tensor = trainer.read(root, root / folder, seal, info)
        receipts[name] = dict(
            source=code,
            seal=seal,
            sha256=sha(tensor),
            initial=result["passes"][0]["origin"],
        )
        tensors[name] = tensor
    one, two = receipts.values()
    require(
        one["initial"] == two["initial"] and tensors["wla1"] != tensors["wla2"],
        "wla3_adapters",
    )
    return receipts, tensors


def _predict(root, pins, keys, adapters, origin):
    torch = model.runtime()
    start, cpu = time.perf_counter_ns(), time.process_time_ns()
    net = model.Decoder(torch, root)
    try:
        load = dict(
            wall_ns=time.perf_counter_ns() - start,
            cpu_ns=time.process_time_ns() - cpu,
            peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        )
        require(sha(net.adapter.export()) == origin, "wla3_initial")
        tape, cost = decoder.predict(net, root / enc.ASSETS, pins, keys, adapters)
        return tape, load, cost, (net.tokenizer, net.suppressed, net.begin)
    finally:
        net.adapter.remove()


def _times(metrics):
    require(
        type(metrics) is dict
        and set(metrics) == {"cpu_ns", "wall_ns", "peak_rss_kib"}
        and all(type(t) is int and t > 0 for t in metrics.values()),
        "wla3_times",
    )
    return metrics


def _open(root, folder, seal, *, ledger):
    require(type(seal) is str and re.fullmatch(enc.cache.DIGEST, seal), "wla3_seal")
    stage.private(root, folder=True)
    path = root / folder
    stage.private(path, folder=True)
    files = {INDEX, TAPE} if ledger else {INDEX}
    require({p.name for p in path.iterdir()} == files, "wla3_content")
    raw = stage.locked(path / INDEX, seal)
    doc = stage.record(raw, "wla3_json")
    require(type(doc) is dict and encode(doc) == raw, "wla3_canonical")
    tape = stage.locked(path / TAPE, doc["ledger"]) if ledger else None
    return raw, doc, tape


def _context(ref, encoder, keys):
    lab = enc.plan()
    components = (decoder, enc, model, first, second, prior, prior.greedy)
    require(
        type(ref) is str
        and re.fullmatch("[0-9a-f]{40}", ref)
        and type(encoder) is str
        and re.fullmatch(enc.cache.DIGEST, encoder)
        and all(Path(m.__file__).resolve().parent == lab for m in components),
        "wla3_source",
    )
    paths = [Path(m.__file__).name for m in components] + ["whisper_lateral_run.py"]
    return dict(
        schema="wla3-reads-v1",
        synthetic_only=True,
        production_authorized_by_report=False,
        independent_validation=False,
        physical_actions_measured=False,
        origin=ref,
        plan=enc.PLAN,
        catalog=gr.INTERVALS,
        encoder=encoder,
        pcm=sha(encode(keys)),
        config=model.CONFIG,
        batch=1,
        dependencies={n: exp.digest(lab / n) for n in paths},
    )


def run(root, encoder, verify=None):
    # The analysis checkout owns the weights, reference cache and ledger.
    # No BA15 hint strings or labels enter the call to predict().
    stage.private(root, folder=True)
    path = root / TRIAL
    if verify is None:
        require(not path.exists() and not path.is_symlink(), "wla3_new")
    keys, pins, expected = enc.authenticated(root, encoder)
    context = _context(exp.source()["git"], encoder, keys)
    receipts, adapters = _adapters(root)
    if verify is None:
        tape, load, cost, lexicon = _predict(
            root, pins, keys, adapters, receipts["wla1"]["initial"]
        )
    else:
        previous, doc, tape = _open(root, TRIAL, verify, ledger=True)
        load, cost = doc["load"], doc["resources"]
        lexicon = prior._lexicon(root)
    _, metrics = decoder.decode(tape, keys, *lexicon)
    data = dict(
        **context,
        training=receipts,
        overlap=expected["overlap"],
        load=_times(load),
        resources=_times(cost),
        metrics=metrics,
        ledger=sha(tape),
    )
    raw = encode(data)
    require(load["peak_rss_kib"] <= cost["peak_rss_kib"], "wla3_peak")
    require(
        _context(exp.source()["git"], encoder, keys) == context
        and _adapters(root) == (receipts, adapters)
        and enc.authenticated(root, encoder) == (keys, pins, expected),
        "wla3_input_drift",
    )
    pin = sha(raw)
    if verify is None:
        stage.store_new(root, path, {INDEX: raw, TAPE: tape})
    else:
        require(raw == previous and pin == verify, "wla3_report")
    body, _, recorded = _open(root, TRIAL, pin, ledger=True)
    require(body == raw and tape == recorded, "wla3_saved")
    return pin


def _contrast(bank, passes, metrics):
    import whisper_lateral_score as score

    require(set(passes) == set(ORDERS), "wla3_orders")
    comparisons = {order: score.summarize(bank, passes[order]) for order in ORDERS}
    primary, repeat = (comparisons[s] for s in ORDERS)
    stop = set(metrics["blocked_by"])
    if encode(primary) != encode(repeat):
        stop.add("order_metrics")
    blocked = {
        k: sorted(stop.union(primary["blocked_by"][k], repeat["blocked_by"][k]))
        for k in ("position", "evidence")
    }
    return dict(passes=comparisons, blocked_by=blocked)


def evaluate(root, encoder, seal, verify=None):
    # Only here does the original producer supply the baseline readings.
    # Bind the separately authenticated ledger to this exact interval order.
    source = gr.source()
    bank = gr.inventory(root)
    require(
        enc.inputs.catalog(bank) == stage.locked(root / enc.CATALOG, gr.INTERVALS),
        "wla3_intervals",
    )
    keys = bank.keys
    before, doc, tape = _open(root, TRIAL, seal, ledger=True)
    context = _context(source["analysis"], encoder, keys)
    require(encode({k: doc[k] for k in context}) == encode(context), "wla3_reader")
    header = stage.locked(root / enc.ASSETS / enc.cache.HEADER, encoder)
    train = stage.record(header, "wla3_metadata")
    require(
        train["catalog"] == gr.INTERVALS
        and train["keys"] == context["pcm"]
        and train["source"]["git"] == source["analysis"]
        and encode(train["overlap"]) == encode(doc["overlap"]),
        "wla3_encoder",
    )
    passes, metrics = decoder.decode(tape, keys, *prior._lexicon(root))
    require(encode(metrics) == encode(doc["metrics"]), "wla3_redecode")
    summary = dict(
        schema="wla3-lexical-v1",
        synthetic_only=True,
        production_authorized_by_report=False,
        independent_validation=False,
        physical_actions_measured=False,
        source=source,
        plan=enc.PLAN,
        encoder=encoder,
        reads=seal,
        inputs=bank.identity(),
        overlap=doc["overlap"],
        decoder=metrics,
        load=_times(doc["load"]),
        resources=_times(doc["resources"]),
        **_contrast(bank, passes, metrics),
    )
    after, _, copy = _open(root, TRIAL, seal, ledger=True)
    require(
        source == gr.source() and after == before and copy == tape, "wla3_scored_drift"
    )
    body = encode(summary)
    pin = sha(body)
    if verify is None:
        stage.store_new(root, root / REPORT, {INDEX: body})
    else:
        require(pin == verify, "wla3_score_changed")
    require(_open(root, REPORT, pin, ledger=False)[0] == body, "wla3_score_saved")
    return pin


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("encoder")
    parser.add_argument("--score")
    parser.add_argument("--verify")
    args = parser.parse_args(argv)
    try:
        if args.score is None:
            pin = run(args.root, args.encoder, args.verify)
        else:
            pin = evaluate(args.root, args.encoder, args.score, args.verify)
        print(pin)
        return 0
    except (Exception, KeyboardInterrupt):
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
