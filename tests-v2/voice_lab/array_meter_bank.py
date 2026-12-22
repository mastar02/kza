"""AR380. Account for every AR226 and AR231 position, even with no clock.

Reconstruct AR378 before calling the meter. Only the registered synthetic
mixes reach the feature builder. Clocks in the results contain integer
indices and masks. No samples, levels or observation texts are saved.
"""

from copy import deepcopy
from itertools import chain

import array_causal_input as adapter
import array_corroborate as old
import array_meter_shift as shifted
import array_meter_wire as wire
from experiment import require
from hybrid_run import encode, sha

PARENT = "b088a715b0ddbe358dd2bb37619b88f18b94a287"
INDEX = "6ad5e06d79cd4553f8125becd39f70bf09dfb5366423680ce8a9d21adc6197be"
CLEAR = {"clear_tie", "clear_source", "clear_other"}


def _digest(value):
    return sha(encode(value))


def _room(case, slot, label, reserve):
    group = "control"
    if case["request"]:
        group = (
            "off_here"
            if not reserve and int(slot["id"].split("-")[2]) == 1
            else "request"
        )
    return dict(
        id=slot["id"],
        profile=slot["profile"],
        order=slot["order"],
        rotation=slot["rotation"] if reserve else 0,
        group=group,
        state=label,
        clock=None,
    )


def _variant_keys(winner):
    return (
        "trim",
        *(f"{way}{r}" for way in ("early", "late") for r in range(4) if winner != r),
    )


def _match(slot, mixes, hits, vads, vote, views):
    if views is None:
        require(not any(vote.values()), "ar380_exclusion")
        return
    base = views["base"]
    (e,) = slot["events"]
    w = e["winner"]
    at = hits[w][0]
    half, left = divmod(e["start"] + e["samples"], 640)
    n = len(vads[0])
    require(
        not left
        and type(base) is dict
        and base["winner"] == w
        and base["at"] == at
        and base["delivery"] == half // 2
        and len(base["signal"]) == min(at + 4, n) * wire.FRAME.size
        and vote["short"] == (half < 2 * (at + 4))
        and base["expected"] == vote["eligible"] + 2 * vote["one"] + 4 * vote["two"]
        and set(views) == {"base", *_variant_keys(w)},
        "ar380_views",
    )
    for name in _variant_keys(w):
        side = views[name]
        # In a late rival series all roles except that rival drop their
        # first frame. A crossing before the new start has no substitute.
        early = name.startswith("early")
        trim = name == "trim"
        r = None if trim else int(name[-1])
        discard = (
            range(4) if trim else [r] if early else [i for i in range(4) if i != r]
        )
        missing = (
            n < at + 4 + early
            or (not early and at == 0)
            or any(hits[i] and hits[i][0] == 0 for i in discard)
        )
        require((side is None) == missing, "ar380_support")
        if side is None:
            continue
        cut = int(not early)
        require(
            side["winner"] == w
            and side["at"] == at - cut
            and side["delivery"] == half // 2 - cut
            and len(side["signal"]) == (at + 4 - cut) * wire.FRAME.size,
            "ar380_offset",
        )
        # Cross-check ordinals and the copy of all *available* levels, even
        # when an offset would be immaterial to the presence of two rivals.
        for j, frame in enumerate(wire.FRAME.iter_unpack(side["signal"])):
            raw = base["signal"]
            for role in range(4):
                pos = j + (role in discard)
                require(
                    bool(frame[-1] & (1 << role)) == (pos in hits[role])
                    and frame[role + 4] == vads[role][pos],
                    "ar380_tracks",
                )
                if pos < at + 4:
                    require(
                        frame[role]
                        == wire.FRAME.unpack_from(raw, pos * wire.FRAME.size)[role],
                        "ar380_level",
                    )
                else:
                    start = pos * adapter.levels.FRAME
                    require(
                        frame[role]
                        == adapter.levels._rms(
                            mixes[role][start : start + adapter.levels.FRAME]
                        ),
                        "ar380_tail",
                    )


def _sample(slot, mixes, hits, vads):
    out = old.rule.assess(slot, mixes, hits, vads)
    base = adapter.build(slot, mixes, hits, vads)
    views = None
    if base is not None:
        sealed = (base.copy(), deepcopy(out))
        variants = shifted.shifts(slot, mixes, hits, vads, base)
        require("base" not in variants and sealed == (base, out), "ar380_modified")
        views = dict(base=base, **variants)
    _match(slot, mixes, hits, vads, out, views)
    if views is not None:
        e = slot["events"][0]
        half = (e["start"] + e["samples"]) // 640
        at = base["at"]
        views = (
            dict(
                winner=base["winner"], at=at, half=half, complete=len(vads[0]) >= at + 4
            ),
            views,
        )
    return out, views


def _tune(root):
    grid, context, _, _ = old.origin.baseline(root)
    cases, slots = grid[:2]
    tracks = []

    def inspect(slot, mixes, hits, vads):
        vote, item = _sample(slot, mixes, hits, vads)
        tracks.append(item)
        return vote

    flags = old.origin.measure(root, grid, inspect)
    require(
        len(tracks) == len(flags) == len(slots) == 1392
        and _digest(flags) == old.REPLAY["flags"]
        and _digest(old.origin.acoustic(cases, slots, flags)) == old.REPLAY["tune"],
        "ar380_tune",
    )
    for mode in old.MODES:
        old._prepare(grid, flags, mode)
    rows = [
        _room(cases[s["id"]], s, f["origin"], False)
        for s, f in zip(slots, flags, strict=True)
    ]
    return rows, tracks, context


def _reserve(root):
    a = old.reserve.ar
    folder = root / a.OUTPUT
    header, cases = a._source(root)
    raw = a.store.locked(folder / old.REPORT, old.reserve.SUMMARY)
    positions, _, _, _ = old.reserve._verified(root, folder, raw, header, cases)
    require(len(positions) == 11200, "ar380_reserve")
    rows = [_room(cases[r["id"]], r, a.score._state(r), True) for r in positions]
    # AR378 skips slots with a rejected clock *before* calling assess.
    # Do not advance the other positions or synthesize an empty crossing.
    active = iter((i, r) for i, r in enumerate(positions) if r["clock_ok"])
    tracks = [None] * len(positions)

    def inspect(slot, mixes, hits, vads):
        i, r = next(active)
        require(
            encode(dict(old.origin.minimal(r), clock_ok=True)) == encode(slot),
            "ar380_position",
        )
        vote, item = _sample(slot, mixes, hits, vads)
        tracks[i] = item
        return vote

    measured = old.reserve.analyze(root, inspect)
    require(
        next(active, None) is None and _digest(measured) == old.REPLAY["reserve"],
        "ar380_reconcile",
    )
    return rows, tracks


def _bind(root, rows, tracks):
    records = []
    order = []
    before = _digest(rows)
    for i, (row, item) in enumerate(zip(rows, tracks, strict=True)):
        require(
            row["clock"] is None and (row["state"] in CLEAR) == (item is not None),
            "ar380_clock",
        )
        if item is not None:
            for name in ("base", *_variant_keys(item[0]["winner"])):
                data = item[1][name]
                if data is not None:
                    records.append(data)
                    order.append(
                        [i, name, _digest(dict(data, signal=sha(data["signal"])))]
                    )
    require(len(records) > 0, "ar380_empty")
    results = []
    runs = []
    for start in range(0, len(records), 8192):
        # AR231 caps native trials at 146 frames. Bound the entire
        # batch by frame count too, independently checked in the codec.
        masks, proof = wire.compare(root, records[start : start + 8192])
        runs.append(proof)
        results.extend(masks)
    require(
        len(results) == len(records)
        and before == _digest(rows)
        and all(
            _digest(dict(x, signal=sha(x["signal"]))) == p[-1] and x["expected"] == mask
            for x, p, mask in zip(records, order, results, strict=True)
        ),
        "ar380_native_binding",
    )
    numbers = iter(zip(order, results, strict=True))

    def decision(i, name, views):
        if views[name] is None:
            return None
        key, mask = next(numbers)
        require(key[:2] == [i, name], "ar380_site")
        return mask

    outcome = deepcopy(rows)
    for i, item in enumerate(tracks):
        if item is None:
            continue
        clock, views = item
        value = decision(i, "base", views)
        offsets = {k: decision(i, k, views) for k in _variant_keys(clock["winner"])}
        outcome[i]["clock"] = dict(clock, base=value, offsets=offsets)
    require(next(numbers, None) is None, "ar380_surplus")
    return outcome, dict(
        calendar=before, order=_digest(order), runs=runs, positions=_digest(outcome)
    )


def measure(root):
    saved = old._stored(root / old.OUT, INDEX)
    doc = old.store.record(saved[old.INDEX], "ar380_prior")
    rows, tune, context = _tune(root)
    other, reserve = _reserve(root)
    require(
        doc["source"]["driver"] == PARENT
        and encode(doc["evidence"])
        == encode(
            dict(
                house_index=old.origin.INDEX,
                objection=old.origin.OBJECTION,
                reserve=old.reserve.SUMMARY,
                inputs=context,
                measurements=old.REPLAY,
                executable=old.old.HOUSE,
            )
        )
        and len(rows) == 1392
        and len(other) == 11200,
        "ar380_prior",
    )
    data = list(chain(rows, other))
    out, proof = _bind(root, data, list(chain(tune, reserve)))
    return out[: len(rows)], out[len(rows) :], proof
