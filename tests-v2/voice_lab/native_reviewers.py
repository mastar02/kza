"""WT277-A. Link FT59 reviewers to the native BA1 view of a verified WT102-U.

The caller authenticates WT102-U, its reader checkout and the external pins.
FT59 verifies both traversals and restores their original key order. Neither
traversal substitutes for the other. No reader is run and no tail, veto,
permission or independence of errors transfers with a transcript.
"""

from collections import Counter
from pathlib import Path

import ct2_outcome
import ct2_reads
import delivery_replay as replay
from experiment import Invalid, require
from hybrid_run import encode, sha
from voice_design_capture import BAD
import voice_design_pass as vd

REVIEWERS = ("rnnte", "ctces", "q17", "nano", "cohere")


def _positions(slots, pcm, layout, cases, ledger):
    require(
        type(cases) is type(ledger) is dict
        and list(ledger) == list(cases)
        and encode(list(cases.items())) == encode([(c["id"], c) for c, _, _ in slots])
        and sha(encode(ledger)) == replay.LEDGER,
        "wt277a_inventory",
    )
    historical = {}
    native = Counter()
    excluded = set()
    counts = Counter()
    for (_, wave, _), row, old in zip(slots, layout, ledger.values(), strict=True):
        part = row["native"]
        if old is not None:
            # FT59 located this unique interval in the same verified solo WAV.
            # Reconstruct even unmatched old slices before classifying differences.
            begin, end = old["begin"], old["end"]
            require(
                type(begin) is type(end) is int
                and 0 <= begin < end <= wave.size
                and sha(wave[begin:end]) == old["key"],
                "wt277a_historical",
            )
            historical[old["key"]] = None
        if part is None:
            counts["both_missing" if old is None else "ft59_only"] += 1
            continue
        key = part["key"]
        native[key] += 1
        start, stop = part["start"], part["end"]
        require(
            pcm[key].tobytes() == wave[start:stop].tobytes(),
            "wt277a_bytes",
        )
        if old is None or (start, stop) != (old["begin"], old["end"]):
            counts["native_only" if old is None else "different_span"] += 1
            excluded.add(key)
        else:
            require(old["key"] == key, "wt277a_identity")
            counts["matched_positions"] += 1

    # A key-only mapping cannot safely express partial support for a shared
    # key. Abstain even on its matching positions and account for them.
    eligible = {k: k not in excluded for k in native}
    covered = sum(n for k, n in native.items() if eligible[k])
    return (
        tuple(historical),
        eligible,
        dict(
            slots=len(slots),
            ft59=len(slots) - counts["both_missing"] - counts["native_only"],
            native=sum(native.values()),
            both_missing=counts["both_missing"],
            ft59_only=counts["ft59_only"],
            native_only=counts["native_only"],
            different_span=counts["different_span"],
            matched_positions=counts["matched_positions"],
            shared_key_exclusions=counts["matched_positions"] - covered,
            covered_positions=covered,
            native_keys=len(native),
            covered_keys=sum(eligible.values()),
        ),
    )


def _pair(name, pair, historical, eligible):
    require(type(pair) is tuple and len(pair) == 2, "wt277a_pair")
    # FT59 checks reversed acquisition, then reverses that traversal back to
    # historical PCM order before returning either map.
    result = []
    stats = {}
    for direction, column in zip(("forward", "reverse"), pair, strict=True):
        require(
            type(column) is dict and tuple(column) == historical,
            "wt277a_order",
        )
        for item in column.values():
            vd._check(name, item)
        mapped = {k: column[k].copy() if ok else None for k, ok in eligible.items()}
        counts = Counter(x["status"] if x else "missing" for x in mapped.values())
        stats[direction] = {
            k: counts[k] for k in ("ok", "empty", "truncated", "missing")
        }
        result.append(mapped)
    stats["divergent"] = sum(result[0][k] != result[1][k] for k in eligible)
    return tuple(result), stats


def _load(root, slots, pcm, layout, pins):
    require(
        type(pins) is dict
        and pins.keys() == set(REVIEWERS)
        and all(type(k) is str for k in pins),
        "wt277a_pins",
    )
    pins = {name: pins[name] for name in REVIEWERS}
    ct2_outcome._grid("ba1", slots, pcm, layout)
    ct2_reads._plan(pcm, "forward")
    cases, ledger, _, source = replay.load(root, pins)
    historical, eligible, counts = _positions(slots, pcm, layout, cases, ledger)
    require(
        type(source) is dict and source.keys() == {"turbo", *REVIEWERS},
        "wt277a_reviewers",
    )
    # FT59 authenticates Turbo separately. Its two entries alias one
    # observation, so it is part of the envelope only.
    readings, reviewers = {}, {}
    for name in REVIEWERS:
        readings[name], reviewers[name] = _pair(
            name, source[name], historical, eligible
        )
    return readings, dict(
        synthetic_only=True,
        production_authorized_by_report=False,
        independent_validation=False,
        ledger_sha256=replay.LEDGER,
        pins=pins,
        reviewers=reviewers,
        **counts,
    )


def load(root: Path, slots, pcm, layout, pins):
    """Return paired native readings and aggregate coverage for BA1 only.

    Each map follows first occurrence in the native column, with None for
    unlinked keys. Items retain text, status and tokens exactly as checked
    by FT59. Directional and divergence counts are per distinct native key.
    """
    try:
        return _load(root, slots, pcm, layout, pins)
    except Invalid as error:
        # The validators report fixed codes. Keep only the code, never a
        # nested reader exception or its traceback with the source data.
        failure = Invalid(*error.args)
    except (OSError, *BAD):
        failure = Invalid("wt277a_invalid")
    finally:
        del root, slots, pcm, layout, pins
    try:
        raise failure from None
    finally:
        # Python may still attach an exception active in the caller.
        failure.__context__ = None
        del failure
