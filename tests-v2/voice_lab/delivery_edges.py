"""FT67-I. Four shadow views of the first FT57-B pause on synthetic BA1.

Positions are absolute half-open sample indices at 16 kHz. onset is the first
opening vote, open_at is just after the confirming vote, last_end just after
the last positive, and closed_at just after the 14th negative. Missing margins
count 80 ms frames at the observed boundary. A cap or EOF never implies quiet.

Only a full, closed 2 x 2 comparison is eligible. Keep the sealed long view
even if unclosed. On a closed interval with insufficient lead, clip to sample
zero and record the shortfall. Neither native delivery flags nor the shorter
segmentation select a view. These rows do not estimate a tail or grant consent.
"""

from pathlib import Path

import causal_transfer as bank
import delivery_echo as echo
import delivery_signals as signals
import delivery_tail_observation as observation
from experiment import require
from hybrid_run import encode, sha
import journey_run as run
import transfer_pass as producer
import transfer_timing as timing

F = timing.F
_EDGES = ((3, 2), (3, 4), (6, 2), (6, 4))
NAMES = tuple(f"l{lead}k{keep}" for lead, keep in _EDGES)


def _state(part, size):
    if part["closed"]:
        return "closed"
    cap = part["end"] - part["start"] == 80 * F
    eof = part["end"] == size
    require(cap or eof, "ft67i_truncation")
    if cap and eof:
        return "cap_eof"
    return "cap" if cap else "eof"


def _cuts(pcm, samples, part, onset, last_end):
    # Every shorter view lies inside the original 6/4. Slice that exact PCM
    # instead of running another detector with a different cap or reset time.
    lo, hi = part["start"], part["end"]
    bank.voice._validate(samples)
    require(
        not samples.flags.writeable
        and samples.size == hi - lo
        and sha(samples) == part["key"],
        "ft67i_signal",
    )
    views = dict.fromkeys(NAMES)
    for name, (lead, keep) in zip(NAMES, _EDGES, strict=True):
        if part["closed"]:
            start = max(0, onset - lead * F)
            end = last_end + keep * F
        elif name == "l6k4":
            start, end = lo, hi
        else:
            continue
        require(lo <= start < end <= hi, "ft67i_bounds")
        exact = signals._freeze(samples[start - lo : end - lo], end - start)
        views[name] = dict(
            start=start, end=end, closed=part["closed"], key=bank.vd._add(pcm, exact)
        )
    require(views["l6k4"] == part, "ft67i_identity")
    return views


def _row(pcm, originals, seq, evidence, pause, short, entry):
    row = dict(
        state="absent",
        eligible=False,
        n_intervals=len(pause),
        onset=None,
        open_at=None,
        last_end=None,
        closed_at=None,
        lead_missing=None,
        trail_missing=None,
        quiet_missing=None,
        short_same=None,
        native_ambiguous=None if entry is None else entry["ambiguous"],
        native_leading_cut=None if entry is None else entry["leading_cut"],
        views=dict.fromkeys(NAMES),
    )
    require(
        bool(short) == bool(pause) == (evidence is not None)
        and (
            entry is None
            or all(
                type(row[k]) is bool for k in ("native_ambiguous", "native_leading_cut")
            )
        ),
        "ft67i_presence",
    )
    if not pause:
        return row

    part = pause[0]
    state = _state(part, len(seq) * F)
    a = evidence.onset
    observed = evidence.closed_at if part["closed"] else part["end"] // F
    b = max(i + 1 for i in range(a, observed) if seq[i].vad >= 0.5)
    negatives = observed - b
    require(
        part["start"] == max(0, a - 6) * F
        and a < evidence.open_at <= b
        and (
            (negatives == 14 and part["end"] == (b + 4) * F)
            if part["closed"]
            else negatives < 14 and evidence.closed_at is None
        ),
        "ft67i_clock",
    )
    views = _cuts(pcm, originals[part["key"]], part, a * F, b * F)
    same = None
    if part["closed"]:
        # A 6-frame break can split a single 14-frame island. The 3/2
        # corner reuses the short receipt only if both positions and bytes agree.
        first, corner = short[0], views["l3k2"]
        require(
            first["closed"]
            and first["start"] == corner["start"]
            and first["end"] <= corner["end"],
            "ft67i_short",
        )
        same = first["end"] == corner["end"]
        require(not same or first == corner, "ft67i_short_identity")
    row.update(
        state=state,
        eligible=part["closed"] and a >= 6,
        onset=a * F,
        open_at=evidence.open_at * F,
        last_end=b * F,
        closed_at=observed * F if part["closed"] else None,
        lead_missing=max(0, 6 - a),
        trail_missing=max(0, 4 - negatives),
        quiet_missing=14 - negatives,
        short_same=same,
        views=views,
    )
    return row


def load(root: Path):
    """Return FT63 cases, ledger, baseline, then immutable PCM and layout by case.

    Deduplicate keys in first appearance order across cases and NAMES.
    n_intervals counts all pause intervals, including any final uncertainty.
    short_same is undefined without a closed first pause. No later interval
    can substitute for an absent or incomplete first one.
    """
    with run._evidence():
        require(isinstance(root, Path) and root.is_absolute(), "ft67i_root")
        cases, ledger, baseline, items = echo.load(root)
        require(
            len(cases) == 1204
            and list(cases) == list(ledger) == list(baseline) == list(items)
            and sha(encode(list(items.items()))) == signals.ITEMS
            and sum(v is not None for v in ledger.values()) == 312
            and all((ledger[k] is None) == (items[k] is None) for k in cases),
            "ft67i_echo",
        )
        # FT58-W binds every vote to the same BA1 waves and FT57-B scores.
        # Rebuild both FT57-B columns, including unused late/uncertain parts.
        require(observation.INVENTORY == producer.INVENTORY, "ft67i_inventory")
        frames = observation._frames(root, cases)
        current = bank._source()
        source = dict(current, git=producer.PRODUCER)
        other, originals, columns = producer._rebuild(root, dict(inventory=source))
        require(bank._ledger(cases) == bank._ledger(other), "ft67i_schedule")
        evidence = timing.align(cases, columns, frames)["pause"]
        pcm = {}
        layout = {
            k: _row(
                pcm,
                originals,
                frames[k],
                evidence[i],
                columns["pause"][i],
                columns["short"][i],
                ledger[k],
            )
            for i, k in enumerate(cases)
        }
        require(
            current == bank._source()
            and all(not x.flags.writeable and sha(x) == k for k, x in pcm.items()),
            "ft67i_mutation",
        )
        return cases, ledger, baseline, pcm, layout
