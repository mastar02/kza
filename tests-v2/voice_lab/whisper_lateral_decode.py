"""WLA3. Paired CPU reads of frozen synthetic matrices, with no text selection."""

from io import BytesIO
import re
import resource
import sys
import time

from experiment import require
from hybrid_run import encode, sha
import profile_stage as stage
from spanish_adapter import stats
import whisper_cache as cache
import whisper_greedy as greedy
import whisper_lowrank as model

COUNT = 521
ARMS = ("base", "wla1", "wla2")


def _hashes(items):
    return (
        type(items) is list
        and len(items) == COUNT
        and all(type(x) is str and re.fullmatch(cache.DIGEST, x) for x in items)
    )


def _schedule(keys):
    require(_hashes(keys) and len(set(keys)) == COUNT, "wla3_pcm")
    for order in greedy.ORDERS:
        indices, _ = greedy.layout(order, COUNT)
        arms = ARMS if order == "forward" else ARMS[::-1]
        for i in indices:
            yield order, i, arms


def _line(order, i, key, arm, ids, wall, cpu):
    require(all(type(t) is int and 0 < t < 1 << 63 for t in (wall, cpu)), "wla3_time")
    return encode(
        dict(
            order=order, index=i, pcm=key, arm=arm, tokens=ids, wall_ns=wall, cpu_ns=cpu
        )
    )


def predict(net, folder, pins, keys, adapters):
    """Time only greedy generation per arm. The total includes loading and checks."""
    require(_hashes(pins), "wla3_pins")
    require(
        type(adapters) is dict
        and adapters.keys() == set(ARMS[1:])
        and all(type(b) is bytes and b for b in adapters.values()),
        "wla3_adapters",
    )
    torch, adapter = net.torch, net.adapter
    body = bytearray()
    start = time.perf_counter_ns()
    cpu = time.process_time_ns()
    original, active = adapter.export(), adapter.active
    states = dict(base=original, **adapters)
    with torch.no_grad():
        try:
            for order, i, arms in _schedule(keys):
                # Only the unshifted 521-slot cache is valid here.
                hidden = net.hidden(folder, pins, [i])
                # Compare the actual bytes, including the sign bit of zero.
                before = hidden.view(torch.uint8).clone()
                for arm in arms:
                    adapter.restore(torch, states[arm])
                    adapted = arm != "base"
                    adapter.active = adapted
                    t0 = time.perf_counter_ns()
                    c0 = time.process_time_ns()
                    ids = greedy.greedy(net, hidden, adapted)
                    elapsed = time.perf_counter_ns() - t0
                    used = time.process_time_ns() - c0
                    greedy._tokens(ids, net.suppressed, net.begin)
                    require(
                        adapter.active is adapted and adapter.export() == states[arm],
                        "wla3_changed_adapter",
                    )
                    require(
                        torch.equal(before, hidden.view(torch.uint8)),
                        "wla3_changed_matrix",
                    )
                    body.extend(_line(order, i, keys[i], arm, ids, elapsed, used))
        finally:
            adapter.active = active
            adapter.restore(torch, original)
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return bytes(body), dict(
        wall_ns=time.perf_counter_ns() - start,
        cpu_ns=time.process_time_ns() - cpu,
        peak_rss_kib=peak if sys.platform != "darwin" else (peak + 1023) // 1024,
    )


def _read(line, order, i, key, arm, tokenizer, skip, begin):
    # The complete canonical row binds even JSON types (e.g. false vs index 0).
    require(line is not None and len(line) <= 1024, "wla3_row")
    obj = stage.record(line, "wla3_ledger")
    ids = obj.get("tokens")
    wall, cpu = obj.get("wall_ns"), obj.get("cpu_ns")
    require(
        line == _line(order, i, key, arm, ids, wall, cpu),
        "wla3_slot",
    )
    text = greedy._decode(tokenizer, ids, skip, begin)
    require(type(text) is str, "wla3_text")
    return dict(
        tokens=ids, text=text, ended=ids[-1] == model.END, wall_ns=wall, cpu_ns=cpu
    )


def _cost(rows):
    return dict(
        **{k: stats([r[k] for r in rows]) for k in greedy.CLOCKS},
        empty=sum(not r["text"] for r in rows),
        limit=sum(not r["ended"] for r in rows),
    )


def decode(ledger, keys, tokenizer, skip, begin):
    """Reconstruct both passes in catalog order. The outer seal binds ledger bytes."""
    require(
        type(ledger) is bytes
        and 0 < len(ledger) <= stage.LIMIT
        and ledger.endswith(b"\n"),
        "wla3_size",
    )
    lines = BytesIO(ledger)
    readings = {o: {a: [None] * COUNT for a in ARMS} for o in greedy.ORDERS}
    for order, i, arms in _schedule(keys):
        for arm in arms:
            readings[order][arm][i] = _read(
                next(lines, None), order, i, keys[i], arm, tokenizer, skip, begin
            )
    require(next(lines, None) is None, "wla3_extra")
    passes = {
        o: {a: [(r["text"], r["ended"]) for r in rows] for a, rows in arms.items()}
        for o, arms in readings.items()
    }
    cost = {
        o: {a: _cost(rows) for a, rows in arms.items()} for o, arms in readings.items()
    }
    drift = {
        a: {
            k: sum(
                x[k] != y[k]
                for x, y in zip(
                    readings["forward"][a], readings["reverse"][a], strict=True
                )
            )
            for k in ("tokens", "text", "ended")
        }
        for a in ARMS
    }
    blockers = set()
    if any(any(d.values()) for d in drift.values()):
        blockers.add("decoder_order")
    if any(c["limit"] for arms in cost.values() for c in arms.values()):
        blockers.add("token_limit")
    return passes, dict(
        signals=COUNT,
        rows=COUNT * len(ARMS) * len(greedy.ORDERS),
        ledger=sha(ledger),
        cost=cost,
        between_orders=drift,
        blocked_by=sorted(blockers),
    )
