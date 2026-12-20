"""WLA6. Apply the frozen WLA3 reader to an unshifted synthetic inventory.

The caller authenticates the model, adapters and ordered PCM-to-matrix mapping.
Decoder.hidden fetches one pinned FP16 file per pass. Only greedy generation
contributes to each arm's clocks. A failed flight never returns a partial tape.
"""

from io import BytesIO
import re
import resource
import sys
import time

import numpy as np

from experiment import require
from hybrid_run import encode, sha
import profile_stage as stage
import whisper_cache as cache
import whisper_greedy as greedy
import whisper_lateral_decode as prior
import whisper_lowrank as model

ARMS = prior.ARMS
ORDERS = greedy.ORDERS
# ce19b830. Includes the generation constants actually used by greedy(),
# in addition to the declared training configuration.
RECIPE = "7d6884fc299a777a90e89e2e04212d650e30f573fd6137d325475cece123f673"


def _recipe():
    settings = (
        model.CONFIG,
        model.PREFIX,
        model.END,
        model.LIMIT,
        model.VOCAB,
        model.D,
        model.RANK,
        model.SCALE,
        cache.SHAPE,
        cache.SIZE,
        greedy.ORDERS,
        greedy.CLOCKS,
        prior.ARMS,
    )
    require(
        sha(encode(settings)) == RECIPE
        and ARMS == prior.ARMS
        and ORDERS == greedy.ORDERS
        and cache.LEARN + cache.TEST == 4279
        and stage.LIMIT == 16 << 20,
        "wla6_recipe",
    )


def _hashes(items):
    return (
        type(items) is list
        and 1 <= len(items) <= cache.LEARN + cache.TEST
        and all(type(k) is str and re.fullmatch(cache.DIGEST, k) for k in items)
    )


def _catalog(keys, skip, begin):
    _recipe()
    require(_hashes(keys) and len(set(keys)) == len(keys), "wla6_pcm")
    require(
        type(skip) is tuple
        and all(type(v) is int and 0 <= v < model.END for v in skip)
        and type(begin) is tuple
        and all(type(v) is int for v in begin)
        and begin == (220, model.END),
        "wla6_masks",
    )
    return keys.copy()


def _schedule(count):
    for order in ORDERS:
        indices, _ = greedy.layout(order, count)
        step = 1 if order == "forward" else -1
        require(indices == range(count)[::step], "wla6_layout")
        arms = ARMS[::step]
        for i in indices:
            yield order, i, arms


def predict(net, folder, pins, keys, adapters):
    """Return canonical WLA3 JSONL bytes and total wall, CPU and RSS costs."""
    torch, adapter = net.torch, net.adapter
    skip, begin = net.suppressed, net.begin
    catalog = _catalog(keys, skip, begin)
    # Distinct PCM may quantize to the same matrix. Pin every slot independently.
    require(_hashes(pins) and len(pins) == len(catalog), "wla6_pins")
    require(
        type(adapters) is dict
        and adapters.keys() == set(ARMS[1:])
        and all(type(v) is bytes and v for v in adapters.values())
        and adapters["wla1"] != adapters["wla2"],
        "wla6_adapters",
    )
    loaded = pins.copy()
    body = bytearray()
    start, cpu = time.perf_counter_ns(), time.process_time_ns()
    initial, active = adapter.export(), adapter.active
    require(type(initial) is bytes and initial and type(active) is bool, "wla6_state")
    states = dict(base=initial, **adapters)
    matrices = [None] * len(catalog)

    def check(expected, enabled):
        _recipe()
        require(
            net.torch is torch
            and net.adapter is adapter
            and net.suppressed is skip
            and net.begin is begin
            and adapter.active is enabled
            and adapter.export() == expected,
            "wla6_state",
        )
        require(
            keys == catalog
            and loaded == pins
            and len(adapters) == 2
            and all(adapters.get(a) is states[a] for a in ARMS[1:]),
            "wla6_inventory",
        )

    expected, enabled = initial, active
    with torch.no_grad():
        try:
            for order, i, arms in _schedule(len(catalog)):
                position = [i]
                source = net.hidden(folder, loaded, position)
                require(position == [i], "wla6_position")
                check(expected, enabled)
                # Isolate the decoder's working copy even on failure. Bind
                # the converted BF16 bytes across passes, including signed zero.
                hidden = source.clone()
                before = source.view(torch.uint8)
                digest = (
                    source.dtype,
                    tuple(source.shape),
                    sha(np.ascontiguousarray(before)),
                )
                if order == "forward":
                    matrices[i] = digest
                else:
                    require(matrices[i] == digest, "wla6_repeat_matrix")
                for arm in arms:
                    expected, enabled = states[arm], arm != "base"
                    adapter.restore(torch, expected)
                    adapter.active = enabled
                    check(expected, enabled)
                    t0, c0 = time.perf_counter_ns(), time.process_time_ns()
                    ids = greedy.greedy(net, hidden, enabled)
                    wall = time.perf_counter_ns() - t0
                    used = time.process_time_ns() - c0
                    check(expected, enabled)
                    greedy._tokens(ids, skip, begin)
                    require(
                        source.dtype == hidden.dtype
                        and source.shape == hidden.shape
                        and torch.equal(before, hidden.view(torch.uint8)),
                        "wla6_matrix",
                    )
                    line = prior._line(order, i, catalog[i], arm, ids, wall, used)
                    require(
                        len(line) <= 1024 and len(body) + len(line) <= stage.LIMIT,
                        "wla6_size",
                    )
                    body.extend(line)
        finally:
            adapter.active = active
            try:
                adapter.restore(torch, initial)
            finally:
                for name, value in (
                    ("adapter", adapter),
                    ("torch", torch),
                    ("begin", begin),
                    ("suppressed", skip),
                ):
                    if getattr(net, name, None) is not value:
                        setattr(net, name, value)
    check(initial, active)
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    resources = dict(
        wall_ns=time.perf_counter_ns() - start,
        cpu_ns=time.process_time_ns() - cpu,
        peak_rss_kib=peak if sys.platform != "darwin" else (peak + 1023) // 1024,
    )
    require(all(type(t) is int and t > 0 for t in resources.values()), "wla6_time")
    return bytes(body), resources


class _Tokenizer:
    """At the token limit greedy passes the ledger's own list to decode."""

    def __init__(self, tokenizer):
        self.tokenizer = tokenizer

    def decode(self, ids, **options):
        pieces = ids.copy()
        text = self.tokenizer.decode(pieces, **options)
        require(
            pieces == ids and all(type(v) is int for v in pieces),
            "wla6_changed_tokens",
        )
        return text


def decode(ledger, keys, tokenizer, skip, begin):
    """Rebuild both passes by original slot, without selecting between them."""
    require(
        type(ledger) is bytes
        and 0 < len(ledger) <= stage.LIMIT
        and ledger.endswith(b"\n"),
        "wla6_size",
    )
    catalog = _catalog(keys, skip, begin)
    count = len(catalog)
    stream = BytesIO(ledger)
    tokenizer = _Tokenizer(tokenizer)
    rows = {o: {a: [None] * count for a in ARMS} for o in ORDERS}
    for order, i, arms in _schedule(count):
        for arm in arms:
            rows[order][arm][i] = prior._read(
                stream.readline(1025) or None,
                order,
                i,
                catalog[i],
                arm,
                tokenizer,
                skip,
                begin,
            )
    require(not stream.read(1) and catalog == keys, "wla6_traversal")
    _recipe()
    readings = {
        o: {a: [(r["text"], r["ended"]) for r in items] for a, items in arms.items()}
        for o, arms in rows.items()
    }
    cost = {
        o: {a: prior._cost(items) for a, items in arms.items()}
        for o, arms in rows.items()
    }
    drift = {}
    for arm in ARMS:
        pairs = list(zip(rows["forward"][arm], rows["reverse"][arm], strict=True))
        drift[arm] = {
            k: sum(x[k] != y[k] for x, y in pairs) for k in ("tokens", "text", "ended")
        }
    blocked = []
    if any(any(d.values()) for d in drift.values()):
        blocked.append("decoder_order")
    if any(c["limit"] for arms in cost.values() for c in arms.values()):
        blocked.append("token_limit")
    return readings, dict(
        signals=count,
        rows=count * len(ARMS) * len(ORDERS),
        ledger=sha(ledger),
        cost=cost,
        between_orders=drift,
        blocked_by=blocked,
    )
