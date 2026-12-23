"""HX936. Bind one authenticated HX904 reading pass to every publication.

The caller verifies HX927, the PCM and reader receipts. Even on a reverse
pass both columns arrive in first-use order. Occurrences stay separate even
when FT63 inputs or PCM digests coincide. No execution or authorization.
"""

from bridge_courtesy import literal
from bridge_proof_inputs import FRAME
from experiment import Invalid, require
from hybrid_run import encode, sha
from journey_identity import digest
import temporal_reads_bank as source
import temporal_reads_frame as hx
import temporal_reads_pcm as pcm
from voice_design_capture import BAD

_POSITION = {"id", "mode", "arm", "tick", "observation", "clips"}
_DELIVERY = {
    "id",
    "mode",
    "arm",
    "ordinal",
    "wave_sha256",
    "digest",
    "clip",
    "inverse_shadow_ms",
}


def _positions(bank):
    """Walk the HX927 calendar, including the positions with no publication."""
    require(
        type(bank) is source.Bank
        and type(bank.cases) is type(bank.deliveries) is dict
        and type(bank.positions) is type(bank.rows) is list
        and len(bank.positions)
        == len(bank.cases) * len(source.ep.MODES) * len(source.ARMS),
        "hx936_bank",
    )
    splits = {s: [] for s in source.ep.SPLITS}
    for key, case in bank.cases.items():
        hx._case(case)
        require(
            key == case["id"]
            and pcm._split(key) == case["split"]
            and digest(case["sha256"]),
            "hx936_case",
        )
        splits[case["split"]].append(key)
    require(
        list(bank.cases) == [k for keys in splits.values() for k in keys],
        "hx936_order",
    )
    schedule = (
        (key, mode, arm)
        for keys in splits.values()
        for mode in source.ep.MODES
        for arm in source.ARMS
        for key in keys
    )
    clocks = {}
    for p, (key, mode, arm) in zip(bank.positions, schedule, strict=True):
        require(
            type(p) is dict
            and p.keys() == _POSITION
            and (p["id"], p["mode"], p["arm"]) == (key, mode, arm)
            and digest(p["observation"])
            and type(p["clips"]) is list,
            "hx936_position",
        )
        # HX867 emits no budget pulse for an ineligible crossing. Geometry
        # still emits it. When both fire their clock must agree.
        tick = p["tick"]
        require(
            (
                tick is None
                or (
                    type(tick) is int
                    and 1 <= tick <= bank.cases[key]["samples"] // FRAME
                    and arm != "silent"
                    and (arm != "budget" or tick == clocks[key, "geometry"])
                )
            )
            and clocks.setdefault((key, arm), tick) == tick,
            "hx936_tick",
        )
        for ordinal, ref in enumerate(p["clips"], 1):
            require(digest(ref), "hx936_ref")
            item = bank.deliveries.get(ref)
            require(
                type(item) is dict
                and item.keys() == _DELIVERY
                and (item["id"], item["mode"], item["arm"]) == (key, mode, arm)
                and type(item["ordinal"]) is int
                and item["ordinal"] == ordinal
                and item["wave_sha256"] == bank.cases[key]["sha256"]
                and type(item["inverse_shadow_ms"]) is int
                and 0 <= item["inverse_shadow_ms"] < 2**32
                and digest(item["digest"])
                and ref == sha(encode(item)),
                "hx936_delivery",
            )
            yield ref, item


def _check(bank, wla, nano):
    refs, first, intervals, locations = [], {}, {}, {}
    for ref, item in _positions(bank):
        refs.append(ref)
        key, pin, clip = item["id"], item["digest"], item["clip"]
        start, end = clip["start"], clip["end"]
        # HX927 found a unique interval within each wave. Different waves
        # may share PCM and need not share their coordinates or metadata.
        require(
            intervals.setdefault((key, start, end), pin) == pin
            and locations.setdefault((key, pin), (start, end)) == (start, end),
            "hx936_interval",
        )
        first.setdefault(
            pin, [pin, key, item["wave_sha256"], bank.cases[key]["samples"], start, end]
        )
    require(refs == list(bank.deliveries), "hx936_order")
    # The pure HX926 plan check also binds the exact representative order.
    pcm._plan(bank.rows, sha(encode(list(first.values()))))
    whole = [pin for pin, *_, start, end in bank.rows if (end - start) % FRAME == 0]
    require(
        type(wla) is type(nano) is dict
        and list(wla) == list(first)
        and list(nano) == whole
        and all(
            digest(k) and type(row) is dict and row["key"] == k
            for k, row in wla.items()
        )
        and all(digest(k) for k in nano),
        "hx936_columns",
    )


def build(bank, wla, nano):
    """Return ordered FT63 plans, HX919 exclusions and full-text BA14 flags.

    WLA supplies complete WT102 rows including confidence. Nano supplies text
    for every whole-frame cut, including type 1 where it cannot change FT63.
    Only a missing Nano observation has a null flag. Empty text is observed.
    """
    plans = {"parakeet": {}, "nano": {}}
    reasons, literals = {}, {}
    try:
        _check(bank, wla, nano)
        for ref, item in bank.deliveries.items():
            key, pin, clip = item["id"], item["digest"], item["clip"]
            row, alternative = wla[pin], nano.get(pin)
            scripts = hx.frame(bank.cases[key], clip, row, alternative)
            for name, plan in plans.items():
                if scripts[name] is not None:
                    plan[ref] = (key, scripts[name])
            reasons[ref] = scripts["reason"]
            literals[ref] = dict(
                wla=literal(row["text"]) is not None,
                parakeet=literal(clip["shadow"]) is not None,
                nano=None if alternative is None else literal(alternative) is not None,
            )
    except BAD:
        raise Invalid("hx936_input") from None
    return plans, reasons, literals
