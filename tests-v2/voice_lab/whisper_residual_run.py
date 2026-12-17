"""WLA4. Sealed comparison with the prior decoder on identical synthetic inputs."""

import argparse
from pathlib import Path
import resource
import time

import experiment as exp
from experiment import require
from hybrid_run import encode, sha
import profile_stage as stage
import whisper_lateral_run as previous
import whisper_residual as reader
import whisper_residual_cache as cache
import whisper_residual_ledger as ledger

SILENCE = "05eaeea815a9c2ed740caf5f2e39d887973af0a84292ec956ec46fea9d8c0edc"
PRODUCER = "3852e0ace73f029d27504b6c9e4b604700929f0e"
READS = "wla4-read1"
SCORES = "wla4-score1"
INDEX = previous.INDEX
TAPE = previous.TAPE
ORDERS = previous.ORDERS
SCOPE = dict(
    synthetic_only=True,
    independent_validation=False,
    production_authorized_by_report=False,
    physical_actions_measured=False,
)
MODULES = (
    "whisper_residual.py",
    "whisper_residual_run.py",
    "whisper_residual_cache.py",
    "whisper_residual_ledger.py",
    "whisper_residual_score.py",
    "whisper_lateral_score.py",
    "whisper_lateral_run.py",
    "whisper_lateral_decode.py",
    "whisper_contrast_greedy.py",
    "whisper_greedy.py",
    "whisper_lowrank.py",
    "granite_score.py",
)


def _context(keys, source):
    lab = cache.plan()
    require(
        all(
            Path(x.__file__).resolve().parent == lab
            for x in (reader, ledger, cache, previous)
        ),
        "wla4_location",
    )
    return dict(
        schema="wla4-tokens-v1",
        **SCOPE,
        plan=cache.PLAN,
        origin=source,
        pcm=sha(encode(keys)),
        original=cache.SOURCE,
        encoder=cache.ENCODER,
        reference=cache.REFERENCE,
        baseline=cache.CHECKED,
        silence=SILENCE,
        silence_source=PRODUCER,
        catalog=previous.gr.INTERVALS,
        batch=1,
        config=previous.model.CONFIG,
        dependencies={n: exp.digest(lab / n) for n in MODULES},
    )


def _anchors(root, keys):
    _, base, tape = previous._open(root, previous.TRIAL, cache.REFERENCE, ledger=True)
    _, report, _ = previous._open(root, previous.REPORT, cache.CHECKED, ledger=False)
    context = previous._context(cache.SOURCE, cache.ENCODER, keys)
    require(
        encode({k: base[k] for k in context}) == encode(context)
        and report["source"]["analysis"] == cache.SOURCE
        and report["reads"] == cache.REFERENCE
        and report["encoder"] == cache.ENCODER
        and encode(report["decoder"]) == encode(base["metrics"])
        and encode({k: report[k] for k in SCOPE}) == encode(SCOPE)
        and not base["metrics"]["blocked_by"],
        "wla4_anchor",
    )
    return base, tape


def _inputs(root):
    lines, pins, overlap = cache.original(root)
    origin = exp.source()["git"]
    silent = cache.inspect(root, SILENCE, PRODUCER)
    receipt, weights = cache.adapter(root)
    baseline, reference = _anchors(root, lines)
    require(
        encode(baseline["training"]["wla2"]) == encode(receipt)
        and encode(baseline["overlap"]) == encode(overlap),
        "wla4_reuse",
    )
    context = dict(**_context(lines, origin), overlap=overlap, training=receipt)
    return lines, pins, silent, weights, reference, context


def _anchor_identities(net, signal, silence, initial, weights):
    adapter = net.adapter

    def pair(matrix):
        return [
            reader.greedy(net, matrix, silence, mode) for mode in ("base", "residual")
        ]

    # Before restoring the trained adapter its output weights are zero.
    require(adapter.export() == initial, "wla4_initial")
    neutral, identical = pair(signal)
    require(neutral == identical, "wla4_identity_weights")
    adapter.restore(net.torch, weights)
    neutral, identical = pair(silence)
    require(
        neutral == identical and adapter.export() == weights, "wla4_identity_silence"
    )
    return dict(equal_weights=True, zero_audio=True)


def _generate(net, folder, keys, pins, silence, weights):
    require(reader.ARMS == ("base", "wla2", "residual"), "wla4_order")
    torch = net.torch
    before = silence.view(torch.uint8).clone()
    active = net.adapter.active
    body = bytearray()
    for order, i, _ in previous.decoder._schedule(keys):
        sequence = reader.ARMS if order == "forward" else reader.ARMS[::-1]
        hidden = net.hidden(folder, pins, [i])
        saved = hidden.view(torch.uint8).clone()
        for arm in sequence:
            wall = time.perf_counter_ns()
            cpu = time.process_time_ns()
            tokens = reader.greedy(net, hidden, silence, arm)
            duration = time.perf_counter_ns() - wall
            cpu_used = time.process_time_ns() - cpu
            require(
                net.adapter.active is active and net.adapter.export() == weights,
                "wla4_weights_changed",
            )
            require(
                torch.equal(saved, hidden.view(torch.uint8))
                and torch.equal(before, silence.view(torch.uint8)),
                "wla4_changed_matrix",
            )
            body.extend(
                previous.decoder._line(
                    order, i, keys[i], arm, tokens, duration, cpu_used
                )
            )
    return bytes(body)


def _clock(wall, cpu):
    return dict(
        wall_ns=time.perf_counter_ns() - wall,
        cpu_ns=time.process_time_ns() - cpu,
        peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    )


def _predict(root, keys, pins, silent, weights, receipt):
    torch = previous.model.runtime()
    start, cpu = time.perf_counter_ns(), time.process_time_ns()
    net = previous.model.Decoder(torch, root)
    try:
        load = _clock(start, cpu)
        original = net.adapter.export()
        require(sha(original) == receipt["initial"], "wla4_initial_weights")
        folder = root / cache.old.ASSETS
        x = net.hidden(folder, pins, [0])
        zero = net.hidden(root / cache.FOLDER, silent, [0])
        identities = _anchor_identities(net, x, zero, original, weights)
        require(
            torch.equal(
                net.hidden(root / cache.FOLDER, silent, [0]).view(torch.uint8),
                zero.view(torch.uint8),
            ),
            "wla4_zero_changed",
        )
        start, cpu = time.perf_counter_ns(), time.process_time_ns()
        tape = _generate(net, folder, keys, pins, zero, weights)
        require(
            identities == dict(equal_weights=True, zero_audio=True), "wla4_endpoints"
        )
        return tape, load, _clock(start, cpu)
    finally:
        net.adapter.remove()


def run(root, verify=None):
    if verify is None:
        require(
            not (root / READS).exists() and not (root / READS).is_symlink(),
            "wla4_new_ledger",
        )
    inputs = _inputs(root)
    keys, pins, silent, weights, reference, context = inputs
    if verify is None:
        tape, load, cost = _predict(
            root, keys, pins, silent, weights, context["training"]
        )
    else:
        prior, saved, tape = previous._open(root, READS, verify, ledger=True)
        load, cost = saved["load"], saved["resources"]
    _, metrics = ledger.decode(tape, reference, keys, *previous.prior._lexicon(root))
    data = dict(
        **context,
        load=previous._times(load),
        resources=previous._times(cost),
        metrics=metrics,
        ledger=sha(tape),
        equal_weights=True,
        zero_audio=True,
    )
    raw = encode(data)
    require(
        cost["peak_rss_kib"] >= load["peak_rss_kib"] and _inputs(root) == inputs,
        "wla4_input_drift",
    )
    pin = sha(raw)
    if verify is None:
        stage.store_new(root, root / READS, {INDEX: raw, TAPE: tape})
    else:
        require(pin == verify and prior == raw, "wla4_report")
    body, _, copy = previous._open(root, READS, pin, ledger=True)
    require(body == raw and copy == tape, "wla4_roundtrip")
    return pin


def _contrast(bank, passes, metrics):
    import whisper_residual_score as score

    require(
        set(passes) == set(ORDERS) and tuple(score.READERS) == reader.ARMS,
        "wla4_orders",
    )
    summaries = {k: score.summarize(bank, passes[k]) for k in ORDERS}
    first, second = (summaries[k] for k in ORDERS)
    common = set(metrics["blocked_by"])
    if encode(first) != encode(second):
        common.add("order_metrics")
    names = (*reader.ARMS, score.GUARDED)
    require(
        all(set(p["blocked_by"]) == set(names) for p in summaries.values()),
        "wla4_labels",
    )
    blocked = {
        k: sorted(common.union(first["blocked_by"][k], second["blocked_by"][k]))
        for k in names
    }
    return dict(passes=summaries, blocked_by=blocked)


def evaluate(root, seal, verify=None):
    gr = previous.gr
    source = gr.source()
    bank = gr.inventory(root)
    require(
        cache.old.inputs.catalog(bank)
        == stage.locked(root / cache.old.CATALOG, gr.INTERVALS),
        "wla4_catalog",
    )
    keys = bank.keys
    before, doc, tape = previous._open(root, READS, seal, ledger=True)
    context = _context(keys, source["analysis"])
    prior, reference = _anchors(root, keys)
    require(
        encode({k: doc[k] for k in context}) == encode(context)
        and encode(doc["training"]) == encode(prior["training"]["wla2"])
        and encode(doc["overlap"]) == encode(prior["overlap"])
        and doc["equal_weights"] is True
        and doc["zero_audio"] is True,
        "wla4_reads",
    )
    header = stage.record(
        stage.locked(root / cache.FOLDER / cache.DOC, SILENCE), "wla4_zero"
    )
    require(
        header["source"]["git"] == PRODUCER
        and header["encoder"] == cache.ENCODER
        and header["plan"] == cache.PLAN
        and header["recipe"] == sha(cache.silence())
        and header["pins"][0] == header["pins"][1],
        "wla4_zero_metadata",
    )
    passes, metrics = ledger.decode(
        tape, reference, keys, *previous.prior._lexicon(root)
    )
    require(
        encode(metrics) == encode(doc["metrics"])
        and metrics["anchor_pairs"] == 4 * len(keys),
        "wla4_redecode",
    )
    data = dict(
        schema="wla4-comparison-v1",
        **SCOPE,
        source=source,
        plan=cache.PLAN,
        encoder=cache.ENCODER,
        silence=SILENCE,
        baseline=cache.CHECKED,
        reads=seal,
        inputs=bank.identity(),
        dependencies=context["dependencies"],
        overlap=doc["overlap"],
        decoder=metrics,
        load=previous._times(doc["load"]),
        resources=previous._times(doc["resources"]),
        **_contrast(bank, passes, metrics),
    )
    after, _, copy = previous._open(root, READS, seal, ledger=True)
    require(
        before == after
        and tape == copy
        and source == gr.source()
        and _anchors(root, keys) == (prior, reference),
        "wla4_score_drift",
    )
    raw = encode(data)
    pin = sha(raw)
    if verify is None:
        stage.store_new(root, root / SCORES, {INDEX: raw})
    else:
        require(verify == pin, "wla4_changed")
    require(
        previous._open(root, SCORES, pin, ledger=False)[0] == raw, "wla4_score_saved"
    )
    return pin


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--score")
    parser.add_argument("--verify")
    a = parser.parse_args(argv)
    try:
        pin = (
            run(a.root, a.verify)
            if a.score is None
            else evaluate(a.root, a.score, a.verify)
        )
        print(pin)
        return 0
    except Exception:
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
