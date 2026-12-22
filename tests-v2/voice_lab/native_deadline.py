"""RV410. Additional native deadline gate for one verified RV394 traversal.

The caller binds the inventory, replica and clock attribution to the original
receipts. This gate supplements the historical score. It never reads a model
or decides whether a surface code is correct.
"""

from experiment import require
import parallel_run
import parallel_score


def _validate(rows, native):
    require(
        type(rows) is list
        and len(rows) == 24
        and all(
            type(r) is dict and type(r.get("slot")) is int and r["slot"] >= 0
            for r in rows
        ),
        "rv410_population",
    )
    slots = sorted({r["slot"] for r in rows})
    require(len(slots) == len(rows), "rv410_slots")
    # The reverse replica reverses both the 24 positions and each arm pair.
    # Consequently both traversals start with AB and alternate thereafter.
    if rows[0]["slot"] == slots[-1]:
        slots.reverse()
    for i, (row, slot) in enumerate(zip(rows, slots, strict=True)):
        parallel_score._check(row, slot, ("AB", "BA")[i % 2])
    return parallel_run._clocks(rows, native)


def _distribution(values):
    if not values:
        return dict(n=0)
    return dict(parallel_score._times(values), min=min(values), max=max(values))


def report(rows, native) -> dict:
    """Measure against B's probe window from before admission through finish.

    Slack is signed over all timed attempts. Zero is on time. Residual measures
    only overruns, even when the reader produced no codes. The margin census
    credits only delivered readings. It is not a forecast of a delayed start.
    A started ticket without a native clock counts as never_entered.
    """
    clocks = _validate(rows, native)
    slack, delivered = [], []
    returned = 0
    for row, tick in zip(rows, native, strict=True):
        if tick is None:
            continue
        remaining = row["probe_ns"] - tick["offset_ns"] - tick["ns"]
        slack.append(remaining)
        returned += int(tick["returned"])
        if row["marks"] is not None:  # Includes explicit silence.
            delivered.append(remaining)

    residual = [-value for value in slack if value < 0]
    started = clocks["n"] + clocks["never_entered"]
    missing = len(rows) - len(delivered)
    veto = []
    if residual:
        veto.append("late")
    if missing:
        veto.append("missing")
    return dict(
        n=len(rows),
        started=started,
        not_started=len(rows) - started,
        entered=clocks["n"],
        never_entered=clocks["never_entered"],
        returned=returned,
        no_result=clocks["n"] - returned,
        returned_without_delivery=returned - len(delivered),
        delivered=len(delivered),
        missing=missing,
        late=clocks["late"],
        residual_ns=dict(_distribution(residual), total=sum(residual)),
        slack_ns=_distribution(slack),
        margin_ms={
            str(ms): sum(value >= ms * 1_000_000 for value in delivered)
            for ms in (100, 150, 200, 500)
        },
        veto=veto,
    )
