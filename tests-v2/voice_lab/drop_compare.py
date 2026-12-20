"""FT104-X. Diagnose nonrepeatable synthetic VD54 publications without reranking."""

from collections import Counter, defaultdict
import os
from pathlib import Path
import sys

import drop_receipts as receipts
import experiment as exp
from experiment import Invalid, require
from hybrid_run import encode, sha
import secondary_contrast as comparison

TARGET = "5d02694518f06da09455b50eb796b12c8aa9294d"
BINARY = "1f818ad3bc371b1d0cb0d02b48e7c3112c159ea64cb5728cfc2a30b37b78cc4c"
SUITE = "vd54"
NAMES = tuple(f"{k}.{suffix}" for k in comparison.RUNS for suffix in ("jsonl", "log"))
store = comparison.store
bank = comparison.bank
onset = comparison.onset


def _parts(attempt, seals):
    require(type(attempt) is int and 1 <= attempt <= 4, "ft104_attempt")
    require(type(seals) is list and len(seals) == len(NAMES), "ft104_seals")
    return (
        SUITE if attempt == 1 else f"{SUITE}-{attempt}",
        dict(zip(NAMES, map(bank._pin, seals), strict=True)),
    )


def _snapshot(folder):
    before = bank._snapshot(folder)
    require(before[1].keys() == {"build", *NAMES}, "ft104_files")
    require(
        store.locked(folder / "build") == f"{TARGET} {bank._pin(BINARY)}\n".encode(),
        "ft104_build",
    )
    return before, comparison._source() | {
        n: exp.digest(exp.LAB / (n + ".py")) for n in ("drop_compare", "drop_receipts")
    }


def _stream(folder, seals, arm, order, slots):
    name = f"{arm}.jsonl"
    path = folder / name
    store.private(path)
    raw = comparison.read(path, comparison.fresh.LIMIT)
    require(sha(raw) == seals[name], "ft104_stream")
    cases = {k: slots[i][2] for i, k in order}
    pcm = {k: slots[i][1] for i, k in order}
    events = comparison.prefix._events(raw, cases, pcm)
    log = f"{arm}.log"
    reasons = receipts.parse(store.locked(folder / log, seals[log]), events)
    # Join by submission ordinal before making either generation canonical.
    result = {}
    for (_, key), event, drops in zip(order, events, reasons, strict=True):
        require(event["id"] == key and key not in result, "ft104_ordinal")
        result[key] = event, drops
    require(len(result) == len(order) == 472, "ft104_count")
    return result


def _side(e, reasons):
    return dict(
        dropped=e["dropped"],
        reasons=reasons,
        selected=e["selected"],
        detected=e["detected"],
        kinds=[c["kind"] for c in e["clips"]],
        content=comparison.geometry._key(e),
    )


def _contrast(left, right):
    # Compare every field except the alias ID and the three timing columns
    # excluded in FT97-X. No matching on receipt, duration or output contents.
    a, ar = left
    e, br = right
    require(a["sha256"] == e["sha256"], "ft104_pcm")
    b = dict(e, id=a["id"])
    x, y = _side(a, ar), _side(b, br)
    changed = x["content"] != y["content"]
    different_reasons = ar is not None and br is not None and ar != br
    if not (changed or different_reasons):
        return None
    return dict(
        content_changed=changed,
        detector_changed=comparison._scores(a) != comparison._scores(b),
        receipt_changed=different_reasons
        if ar is not None and br is not None
        else None,
        left=x,
        right=y,
    )


def _report(slots, native, runs):
    readable = [i for i, (_, pcm, _) in enumerate(slots) if pcm is not None]
    require(
        len(slots) == len(native) == 240
        and len(readable) == 236
        and list(runs) == list(comparison.RUNS)
        and all(
            (e is None) == (pcm is None)
            for (_, pcm, _), e in zip(slots, native, strict=True)
        ),
        "ft104_slots",
    )
    tallies = {}
    for arm, replay in runs.items():
        counts = Counter(
            f"{stage}/{cause}" for _, drops in replay.values() for stage, cause in drops
        )
        require(
            sum(counts.values()) == sum(e["dropped"] for e, _ in replay.values()),
            "ft104_tally",
        )
        tallies[arm] = dict(
            waves=len(replay),
            with_drop=sum(bool(drops) for _, drops in replay.values()),
            counts=counts,
        )
    details, totals = defaultdict(list), Counter()

    def pair(tag, i, a, b):
        totals[tag] += 1
        change = _contrast(a, b)
        if change is not None:
            details[tag].append(
                dict(position=i, request=slots[i][0]["request"], **change)
            )

    for i in readable:
        first, other = [onset.adapter.label(i + offset) for offset in (0, 240)]
        old = native[i], None
        for arm, waves in runs.items():
            pair("twins_" + arm, i, waves[first], waves[other])
        for s, alias in (("first", first), ("other", other)):
            for arm in ("a", "b"):
                pair(
                    arm + arm + "_" + s,
                    i,
                    runs[arm + "f"][alias],
                    runs[arm + "r"][alias],
                )
            for arm in ("af", "ar"):
                pair("native_" + arm + "_" + s, i, old, runs[arm][alias])
    require(len(totals) == 12 and set(totals.values()) == {236}, "ft104_pairs")
    return dict(
        readable=readable,
        per_arm=tallies,
        pairs=totals,
        disagreements={tag: len(details.get(tag, [])) for tag in totals},
        details=dict(details),
    )


def run(root: Path, baseline, attempt, seals, verify=None):
    name, pins = _parts(attempt, seals)
    bank._pin(baseline)
    parent = store.private(root, folder=True)
    folder, out = root / ("ft104d-" + name), root / ("ft104x-" + name)
    if verify is None:
        require(not os.path.lexists(out), "ft104_exists")
    else:
        prior = onset._sealed(out, bank._pin(verify))
    before, sources = _snapshot(folder)
    slots, native, _, proof = comparison._reference(root, SUITE, baseline)
    fwd, rev = onset._schedule(SUITE, slots)
    require(fwd[::-1] == rev, "ft104_reverse")
    runs = {
        k: _stream(folder, pins, k, rev if k.endswith("r") else fwd, slots)
        for k in comparison.RUNS
    }
    panel = _report(slots, native, runs)
    raw = encode(
        dict(
            schema="nexa-synthetic-ft104x-v1",
            suite=SUITE,
            attempt=attempt,
            synthetic_only=True,
            diagnostic_only=True,
            independent_validation=False,
            production_authorized_by_report=False,
            physical_actions_measured=False,
            functional_success_measured=False,
            baseline=baseline,
            streams=pins,
            executable_declared_by_launcher=dict(revision=TARGET, sha256=BINARY),
            ignored_for_content=["id", *comparison.capture.TIMER_FIELDS],
            content_alias="left",
            source=sources,
            result=panel,
        )
    )
    require(
        len(raw) < store.LIMIT
        and os.path.samestat(parent, store.private(root, folder=True))
        and (before, sources) == _snapshot(folder)
        and proof == bank._snapshot(root / ("ft97-" + SUITE)),
        "ft104_binding",
    )
    seal = sha(raw)
    if verify is not None:
        require(verify == seal and prior == onset._sealed(out, verify), "ft104_verify")
    else:
        store.store_new(root, out, {onset.SUMMARY: raw})
    require(onset._sealed(out, seal)[1] == raw, "ft104_output")
    return seal


def main(argv=None):
    try:
        p = exp.Parser(description=__doc__, allow_abbrev=False)
        p.add_argument("root", type=Path)
        p.add_argument("baseline")
        p.add_argument("attempt", type=int, choices=(1, 2, 3, 4))
        p.add_argument("seals", nargs=8)
        p.add_argument("--verify", action="append")
        args = p.parse_args(argv)
        [args.verify] = args.verify or [None]
        print(run(**vars(args)))
        return 0
    except (Invalid, OSError, *comparison.capture.BAD):
        print("ft104_invalid", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
