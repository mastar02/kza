"""WLA1-G. Score two frozen decoders on identical synthetic encoder outputs."""

from __future__ import annotations

import argparse
from pathlib import Path
import re
import resource
import sys
import time

import experiment as exp
import profile_stage as stage
import spanish_adapter_score as score
import whisper_cache as cache
import whisper_lowrank as model
import whisper_training as fit
import whisper_transfer as transfer
from experiment import require
from hybrid_run import encode, sha
from spanish_adapter import stats

ORDERS = ("forward", "reverse")
ARMS = ("base", "adapted")
INDEX = "comparison.json"
LEDGER = "tokens.jsonl"
DEPS = (
    "whisper_greedy.py",
    "whisper_transfer.py",
    "spanish_adapter.py",
    "spanish_adapter_score.py",
    "q17_score.py",
    "measure.py",
)
CLOCKS = ("cpu_ns", "wall_ns")


def layout(order, count):
    require(order in ORDERS and type(count) is int and count > 0, "wla1_layout")
    if order == "forward":
        return range(count), ARMS
    return range(count - 1, -1, -1), ARMS[::-1]


def _tokens(ids, skip, begin):
    require(
        type(ids) is list
        and 1 <= len(ids) <= model.LIMIT
        and all(type(k) is int and 0 <= k <= model.END and k not in skip for k in ids)
        and ids[0] not in begin
        and model.END not in ids[:-1]
        and (ids[-1] == model.END or len(ids) == model.LIMIT),
        "wla1_output",
    )
    return ids[:-1] if ids[-1] == model.END else ids


def greedy(net, hidden, adapted):
    """Greedy logit projection, with a new self and cross cache per utterance."""
    torch = net.torch
    net.adapter.active = adapted
    current = torch.tensor([model.PREFIX], dtype=torch.long)
    ids = []
    state = None
    for j in range(model.LIMIT):
        out = net.decoder(
            input_ids=current, encoder_hidden_states=hidden, use_cache=True, cache=state
        )
        state = out.cache
        scores = net.output(out.last_hidden_state[:, -1, :]).float()
        require(
            scores.shape == (1, model.VOCAB)
            and torch.isfinite(scores).all().item()
            and state is not None,
            "wla1_logits",
        )
        scores[:, model.END + 1 :] = -torch.inf
        scores[:, net.suppressed] = -torch.inf
        if not j:
            scores[:, net.begin] = -torch.inf
        current = scores.argmax(dim=-1, keepdim=True)
        value = current.item()
        ids.append(value)
        if value == model.END:
            break
    return ids


def _predict(net, folder, pins, keys):
    torch = net.torch
    body = bytearray()
    start = time.perf_counter_ns()
    cpu = time.process_time_ns()
    with torch.no_grad():
        for order in ORDERS:
            intervals, arms = layout(order, len(keys))
            for position, i in enumerate(intervals):
                hidden = net.hidden(folder, pins, [i + cache.LEARN])
                before = hidden.clone()
                for arm in arms:
                    t0 = time.perf_counter_ns()
                    c0 = time.process_time_ns()
                    ids = greedy(net, hidden, arm == "adapted")
                    elapsed = time.perf_counter_ns() - t0
                    used = time.process_time_ns() - c0
                    _tokens(ids, net.suppressed, net.begin)
                    require(torch.equal(before, hidden), "wla1_modified")
                    body.extend(
                        encode(
                            dict(
                                order=order,
                                index=i,
                                pcm=keys[i],
                                arm=arm,
                                tokens=ids,
                                wall_ns=elapsed,
                                cpu_ns=used,
                            )
                        )
                    )
                if not (position + 1) % 100:
                    print("wla1_pair", order, position + 1, flush=True)
    return bytes(body), dict(
        wall_ns=time.perf_counter_ns() - start,
        cpu_ns=time.process_time_ns() - cpu,
        peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    )


def _decode(tokenizer, ids, skip, begin):
    pieces = _tokens(ids, skip, begin)
    return tokenizer.decode(
        pieces, skip_special_tokens=False, clean_up_tokenization_spaces=False
    ).strip()


def _order(stream, order, keys, tokenizer, skip, begin):
    intervals, arms = layout(order, len(keys))
    rows = {a: [None] * len(keys) for a in arms}
    for i in intervals:
        for arm in arms:
            line = next(stream, None)
            require(line is not None, "wla1_missing")
            obj = stage.record(line, "wla1_ledger")
            ids = obj["tokens"]
            clocks = {k: obj[k] for k in CLOCKS}
            require(
                all(type(t) is int and t > 0 for t in clocks.values())
                and line
                == encode(
                    dict(
                        order=order, index=i, arm=arm, pcm=keys[i], tokens=ids, **clocks
                    )
                ),
                "wla1_slot",
            )
            text = _decode(tokenizer, ids, skip, begin)
            rows[arm][i] = dict(tokens=ids, text=text, **clocks)
    return rows


def _scores(body, signals, tokenizer, skip, begin):
    require(
        type(body) is bytes and 0 < len(body) <= stage.LIMIT and body.endswith(b"\n"),
        "wla1_size",
    )
    stream = iter(body.splitlines(keepends=True))
    count = len(signals.keys)
    passes = {}
    readings = {}
    for order in ORDERS:
        rows = _order(stream, order, signals.keys, tokenizer, skip, begin)
        readings[order] = rows
        texts = [tuple(r["text"] for r in rows[a]) for a in ARMS]
        times = {
            a: dict(
                **{k: stats([r[k] for r in rows[a]]) for k in CLOCKS},
                empty=sum(not r["text"] for r in rows[a]),
                limit=sum(r["tokens"][-1] != model.END for r in rows[a]),
            )
            for a in ARMS
        }
        passes[order] = dict(
            cost=times,
            lexical=score.summarize(signals.rows, *texts),
            transfer=transfer.summarize(signals.rows, *texts),
        )
    require(next(stream, None) is None, "wla1_extra")
    drift = {
        a: {
            key: sum(
                readings["forward"][a][i][key] != readings["reverse"][a][i][key]
                for i in range(count)
            )
            for key in ("text", "tokens")
        }
        for a in ARMS
    }
    blockers = {s for p in passes.values() for s in p["lexical"]["blocked_by"]}
    if any(n for stats_ in drift.values() for n in stats_.values()):
        blockers.add("decoder_order")
    if any(a["limit"] for p in passes.values() for a in p["cost"].values()):
        blockers.add("token_limit")
    return dict(
        signals=count,
        rows=len(signals.rows),
        ledger=sha(body),
        passes=passes,
        between_orders=drift,
        blocked_by=sorted(blockers),
    )


def _context(args):
    origin = exp.source()["git"]
    meta = fit._identity(
        args.root, args.cache, args.encoder_pin, args.encoder_commit, args.fit_commit
    )
    fit_report, tensor = fit.read(args.root, args.trained, args.fit_pin, meta)
    context = dict(
        schema="wla1-synthetic-readings-v1",
        origin=origin,
        encoder=meta["encoder"],
        training=dict(
            name=args.trained.name,
            seal=args.fit_pin,
            commit=args.fit_commit,
            sha256=fit_report["sha256"],
        ),
        dependencies={k: exp.digest(exp.LAB / k) for k in DEPS},
        batch_size=1,
        protocol=cache.PLAN,
        synthetic_only=True,
        independent_validation=False,
        production_authorized_by_report=False,
    )
    return context, tensor


def _read(folder, seal):
    stage.private(folder, folder=True)
    require(
        type(seal) is str
        and re.fullmatch(cache.DIGEST, seal)
        and {p.name for p in folder.iterdir()} == {INDEX, LEDGER},
        "wla1_comparison",
    )
    raw = stage.locked(folder / INDEX, seal)
    record = stage.record(raw, "wla1_comparison")
    return (
        raw,
        stage.locked(folder / LEDGER, record["data"]["ledger"]),
        record["resources"],
    )


def run(args):
    root = args.root
    out = args.out
    stage.private(root, folder=True)
    require(
        out.parent == root and re.fullmatch("wla-read[1-9][0-9]{0,2}", out.name),
        "wla1_output_path",
    )
    ctx, tensor = _context(args)
    _, signals, bank = cache.from_cache(
        root, args.cache, args.encoder_pin, args.encoder_commit
    )
    if args.verify is None:
        require(not out.exists() and not out.is_symlink(), "wla1_new")
        torch = model.runtime()
        net = model.Decoder(torch, root)
        try:
            require(
                sha(net.adapter.export())
                == stage.record(
                    stage.locked(args.trained / fit.INDEX, args.fit_pin),
                    "wla1_training",
                )["passes"][0]["origin"],
                "wla1_decoder_initial",
            )
            net.adapter.restore(torch, tensor)
            ledger, cost = _predict(net, args.cache, bank["pins"], signals.keys)
            tokenizer, skip, begin = net.tokenizer, net.suppressed, net.begin
        finally:
            net.adapter.remove()
    else:
        previous, ledger, cost = _read(out, args.verify)
        # Validation decodes only the logged token IDs, never an audio signal.
        from transformers import WhisperProcessor

        folder = model.weights(root)
        tokenizer = WhisperProcessor.from_pretrained(
            folder, local_files_only=True
        ).tokenizer
        generation = stage.record(
            stage.locked(folder / "generation_config.json"), "wla1_config"
        )
        skip = tuple(k for k in generation["suppress_tokens"] if k < model.END)
        begin = tuple(generation["begin_suppress_tokens"])
    require(
        type(cost) is dict
        and cost.keys() == {"peak_rss_kib", *CLOCKS}
        and all(type(x) is int and x > 0 for x in cost.values()),
        "wla1_resources",
    )
    data = _scores(ledger, signals, tokenizer, skip, begin)
    raw = encode(dict(**ctx, resources=cost, data=data))
    require(
        len(raw) <= stage.LIMIT
        and _context(args) == (ctx, tensor)
        and cache.from_cache(root, args.cache, args.encoder_pin, args.encoder_commit)[2]
        == bank,
        "wla1_changed",
    )
    if args.verify is None:
        stage.store_new(root, out, {INDEX: raw, LEDGER: ledger})
    else:
        require(raw == previous, "wla1_rebuilt")
    require(_read(out, sha(raw)) == (raw, ledger, cost), "wla1_final")
    return sha(raw)


def arguments(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("cache", type=Path)
    p.add_argument("encoder_pin")
    p.add_argument("encoder_commit")
    p.add_argument("trained", type=Path)
    p.add_argument("fit_pin")
    p.add_argument("fit_commit")
    p.add_argument("out", type=Path)
    p.add_argument("--verify")
    return p.parse_args(argv)


def main(argv=None):
    try:
        print(run(arguments(argv)))
    except fit.FAULTS:
        print("wla1_read_failed", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
