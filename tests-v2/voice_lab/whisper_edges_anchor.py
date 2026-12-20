"""WLA6-P. Repeat WLA3 on its historical features, comparing every token."""

from pathlib import Path

import experiment as exp
from experiment import require
from hybrid_run import encode, sha
import profile_stage as stage
import whisper_edges_run as run
import whisper_residual_run as anchor


def _slots(tape):
    # Called only after full semantic, timing and ordering checks by decode.
    rows = []
    for line in tape.splitlines():
        item = stage.record(line, "wla6p_slot")
        del item["wall_ns"], item["cpu_ns"]
        rows.append(item)
    return rows


def _compare(keys, old, new, lexicon):
    original, expected = run.prior.decoder.decode(old, keys, *lexicon)
    candidate, metrics = run.decoder.decode(new, keys, *lexicon)
    left, right = _slots(old), _slots(new)
    require(
        len(left) == len(right) == len(keys) * 6
        and encode(left) == encode(right)
        and encode(original) == encode(candidate)
        and not expected["blocked_by"]
        and not metrics["blocked_by"],
        "wla6p_changed",
    )
    return dict(
        rows=len(left),
        signals=len(keys),
        normalized_tokens=sha(encode(left)),
        decoded=sha(encode(original)),
        generation=metrics["cost"],
    )


def check(root):
    source = run.enc._source()
    keys, pins, overlap = anchor.cache.original(root)
    previous, ledger = anchor._anchors(root, keys)
    receipts, states = run._adapters(root)
    require(
        sha(encode(receipts)) == run.RECEIPTS
        and encode(previous["training"]) == encode(receipts)
        and encode(previous["overlap"]) == encode(overlap),
        "wla6p_training",
    )
    torch = run.prior.model.runtime()
    net = run.prior.model.Decoder(torch, root)
    try:
        require(
            sha(net.adapter.export()) == receipts["wla1"]["initial"], "wla6p_initial"
        )
        tape, cost = run.decoder.predict(
            net, root / run.prior.enc.ASSETS, pins, keys, states
        )
        verified = _compare(
            keys, ledger, tape, (net.tokenizer, net.suppressed, net.begin)
        )
    finally:
        net.adapter.remove()
    require(
        source == run.enc._source()
        and anchor.cache.original(root) == (keys, pins, overlap)
        and anchor._anchors(root, keys) == (previous, ledger)
        and run._adapters(root) == (receipts, states),
        "wla6p_drift",
    )
    return dict(
        schema="wla6-reference-v1",
        synthetic_only=True,
        production_authorized_by_report=False,
        independent_validation=False,
        physical_actions_measured=False,
        source=source,
        encoder=anchor.cache.ENCODER,
        reference=anchor.cache.REFERENCE,
        recipe=run.decoder.RECIPE,
        training=run.RECEIPTS,
        resources=run.prior._times(cost),
        **verified,
    )


def main(argv=None):
    parser = exp.Parser(description=__doc__, allow_abbrev=False)
    parser.add_argument("root", type=Path)
    args = parser.parse_args(argv)
    try:
        print(encode(check(args.root)).decode("utf-8"), end="")
        return 0
    except (Exception, KeyboardInterrupt):
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
