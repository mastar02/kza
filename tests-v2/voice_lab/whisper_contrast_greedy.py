"""WLA2. Compare two synthetic adapter ledgers under the same frozen decoder."""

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
        return greedy._order(stream, order, signals.keys, tokenizer, skip, begin)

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
