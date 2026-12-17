"""WLA2. Compare two synthetic adapter ledgers under the same frozen decoder."""

from pathlib import Path
import os
import re
import signal
import sys

import experiment as exp
from hybrid_run import encode, sha
import whisper_cache as base
import whisper_contrast_cache as extra
import whisper_contrast_training as fit
import whisper_lowrank as model
from experiment import require
import profile_stage as stage
import whisper_contrast_risks as risks
import whisper_greedy as greedy


def _delta(ledger, prior, signals, tokenizer, skip, begin):
    """Pair by PCM, slot and order. Costs of the original and new runs can differ."""

    def lines(body):
        require(
            type(body) is bytes
            and 0 < len(body) <= stage.LIMIT
            and body.endswith(b"\n"),
            "wla2_size",
        )
        return iter(body.splitlines(keepends=True))

    def readings(stream, order):
        try:
            return greedy._order(stream, order, signals.keys, tokenizer, skip, begin)
        except (
            KeyError,
            TypeError,
            IndexError,
            ValueError,
            OverflowError,
            RecursionError,
        ):
            raise exp.Invalid("wla2_slot") from None

    def text(rows):
        return tuple(r["text"] for r in rows)

    new, old = lines(ledger), lines(prior)
    passes = {}
    blocked = set()
    for order in greedy.ORDERS:
        current = readings(new, order)
        before = readings(old, order)
        require(
            all(
                a["tokens"] == b["tokens"] and a["text"] == b["text"]
                for a, b in zip(current["base"], before["base"], strict=True)
            ),
            "wla2_frozen_arm",
        )
        base = text(current["base"])
        wla1 = text(before["adapted"])
        wla2 = text(current["adapted"])
        comparisons = passes[order] = dict(
            vs_base=risks.summarize(signals.rows, base, wla2),
            vs_wla1=risks.summarize(signals.rows, wla1, wla2),
            prior_vs_base=risks.summarize(signals.rows, base, wla1),
        )
        for key in ("vs_base", "vs_wla1"):
            blocked.update(comparisons[key]["blocked_by"])
    require(next(new, None) is None and next(old, None) is None, "wla2_extra")
    return dict(passes=passes, blocked_by=sorted(blocked))


PRIOR = "424f5d3fcbd79d95ee3a645d18f16a43e6bafb53258492d13a15b263950bc9b3"
SOURCE = "c21ba0dd115cd6cd56d41a01323f3962a9c7f790"
DEPS = (
    *greedy.DEPS,
    "whisper_contrast_greedy.py",
    "whisper_contrast_risks.py",
    "rate_views.py",
    "tdt_score.py",
    "spanish_adapter_inputs.py",
)


def _prior(root):
    """Only the exact pre-registered WLA1 result can supply historical tokens."""
    raw, ledger, _ = greedy._read(root / "wla-read1", PRIOR)
    old = stage.record(raw, "wla2_before")
    require(
        encode(old) == raw
        and old["origin"] == SOURCE
        and old["schema"] == "wla1-synthetic-readings-v1"
        and old["protocol"] == base.PLAN
        and old["production_authorized_by_report"] is False
        and old["encoder"]
        == dict(name=extra.FIRST, producer=extra.ORIGINAL_COMMIT, seal=extra.ORIGINAL)
        and old["dependencies"]
        == {name: exp.digest(exp.LAB / name) for name in greedy.DEPS}
        and sha(ledger) == old["data"]["ledger"],
        "wla2_prior",
    )
    return old["data"], ledger


def _context(args):
    meta = fit._identity(
        args.root, args.cache, args.encoder_pin, args.encoder_commit, args.fit_commit
    )
    report, tensor = fit.read(args.root, args.trained, args.fit_pin, meta)
    context = dict(
        schema="wla2-synthetic-comparison-v1",
        origin=exp.source()["git"],
        encoder=meta["encoder"],
        training=dict(
            name=args.trained.name,
            seal=args.fit_pin,
            commit=args.fit_commit,
            sha256=report["sha256"],
        ),
        dependencies={name: exp.digest(exp.LAB / name) for name in DEPS},
        protocol=extra.PLAN,
        prior=PRIOR,
        batch_size=1,
        synthetic_only=True,
        independent_validation=False,
        production_authorized_by_report=False,
    )
    return context, report["passes"][0]["origin"], tensor


def _lexicon(root):
    from transformers import WhisperProcessor

    folder = model.weights(root)
    tokenizer = WhisperProcessor.from_pretrained(
        folder, local_files_only=True
    ).tokenizer
    generation = stage.record(
        stage.locked(folder / "generation_config.json"), "wla2_config"
    )
    skip = tuple(k for k in generation["suppress_tokens"] if k < model.END)
    return tokenizer, skip, tuple(generation["begin_suppress_tokens"])


def _score(prior, ledger, signals, lexicon):
    earlier, old = prior
    contrast = _delta(ledger, old, signals, *lexicon)
    require(
        encode(greedy._scores(old, signals, *lexicon)) == encode(earlier),
        "wla2_old_rebuilt",
    )
    result = greedy._scores(ledger, signals, *lexicon)
    blockers = set(result["blocked_by"]) | set(contrast["blocked_by"])
    return dict(result, contrast=contrast, blocked_by=sorted(blockers))


def _signals(root):
    _, signals, cache = base.from_cache(
        root, root / extra.FIRST, extra.ORIGINAL, extra.ORIGINAL_COMMIT
    )
    return signals, cache


def _predict(root, context, signals, cache):
    torch = model.runtime()
    _, initial, tensor = context
    net = model.Decoder(torch, root)
    try:
        require(sha(net.adapter.export()) == initial, "wla2_decoder_initial")
        net.adapter.restore(torch, tensor)
        require(net.adapter.export() == tensor, "wla2_decoder_loaded")
        # The frozen WLA1 cache contains the evaluation suffix. No WLA2
        # training representation is a valid substitute for that suffix.
        ledger, cost = greedy._predict(
            net, root / extra.FIRST, cache["pins"], signals.keys
        )
        require(net.adapter.export() == tensor, "wla2_decoder_changed")
        return ledger, cost, (net.tokenizer, net.suppressed, net.begin)
    finally:
        net.adapter.remove()


def run(args):
    root, out = args.root, args.out
    stage.private(root, folder=True)
    require(
        out.parent == root and re.fullmatch("wla2-read[1-9][0-9]{0,2}", out.name),
        "wla2_folder",
    )
    if args.verify is None:
        require(not os.path.lexists(out), "wla2_exists")
    context = _context(args)
    prior = _prior(root)
    # Authenticate the receipt and the training indices independently.
    extra.training(root, args.cache, args.encoder_pin, args.encoder_commit, full=True)
    signals, cache = _signals(root)
    if args.verify is None:
        ledger, cost, lexicon = _predict(root, context, signals, cache)
    else:
        previous, ledger, cost = greedy._read(out, args.verify)
        lexicon = _lexicon(root)
    require(
        type(cost) is dict
        and cost.keys() == {"peak_rss_kib", *greedy.CLOCKS}
        and all(type(t) is int and t > 0 for t in cost.values()),
        "wla2_cost",
    )
    data = _score(prior, ledger, signals, lexicon)
    raw = encode(dict(**context[0], resources=cost, data=data))
    require(
        len(raw) <= stage.LIMIT
        and prior == _prior(root)
        and cache == _signals(root)[1]
        and context == _context(args),
        "wla2_changed",
    )
    if args.verify is None:
        stage.store_new(root, out, {greedy.INDEX: raw, greedy.LEDGER: ledger})
    else:
        require(raw == previous, "wla2_rebuilt")
    require(greedy._read(out, sha(raw)) == (raw, ledger, cost), "wla2_final")
    return sha(raw)


def arguments(argv=None):
    parser = exp.Parser(description=__doc__, allow_abbrev=False)
    for name in (
        "root",
        "cache",
        "encoder_pin",
        "encoder_commit",
        "trained",
        "fit_pin",
        "fit_commit",
        "out",
    ):
        parser.add_argument(
            name, type=Path if name in ("root", "cache", "trained", "out") else str
        )
    parser.add_argument("--verify")
    return parser.parse_args(argv)


def main(argv=None):
    try:
        print(run(arguments(argv)))
    except (Exception, KeyboardInterrupt):
        print("wla2_read_failed", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, exp.terminate)
    sys.exit(main())
