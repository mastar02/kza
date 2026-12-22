"""AR378-B. Recheck AR231, then count objections without replaying a detector.

The unit is one synthetic WAV per mixture. Primary is 0_forward. Each change
is relative to that chronology. any_run is a union per counter, so a source
and another role may both be challenged for the same WAV. objection_changed
retains its original AR231 meaning. one_changed and two_changed compare clear
publications only. Per-role gains and losses also include a role becoming
available or disappearing. Neither actions nor independent validation follow.
"""

from pathlib import Path

import array_reserve as ar
from experiment import require
from hybrid_run import encode, sha

SUMMARY = "4bccb864cfa70a75bf9bf06a8fc88610e63cc11a9f8613a3034394ce2d7538e7"
PRODUCER = "de4bc83d78dd867d1acfad993deca96c13918f5a"
RUNNER = "ba3fdd5ee8a046b4d7b616c93aa63c7a7ab18e36f19c588d7f976c2688eb00cd"
SLOTS = "5fbfd79cbf6f70a50109d6dee1ead576a8a307c4481707d6316b1261614c2aaa"
_SIZE = (280, 11200, 4480)
_OLD = ("eligible", "relative", "joint")
_NEW = ("one", "two", "short")
_EVENT = ("winner", "start", "samples", "ambiguous", "recovered", "clipped", "solo")


def _verified(root, folder, raw, header, cases):
    original = ar.store.record(raw, "ar378b_summary")
    require(type(original) is dict, "ar378b_summary")
    source = original.get("source")
    require(
        type(source) is dict
        and source.get("git") == PRODUCER
        and source.get("dirty") is False
        and original.get("runner") == RUNNER
        and original.get("slots") == SLOTS,
        "ar378b_identity",
    )
    grid = ar.plan(cases)
    files = {k: ar._read(folder / k) for k in ar.FILES}
    hashes = {k: sha(v) for k, v in files.items()}
    plan, traces, observed = ar.FILES
    require(
        hashes == original.get("files") and files[plan] == encode(grid), "ar378b_files"
    )
    cache = ar._traces(files[traces])
    records = ar.prev._records(files[observed], ar.N)
    require((len(cases), len(records), len(cache)) == _SIZE, "ar378b_size")
    rows = ar._population(root, grid, records, cache)
    # The pinned producer predates changes to native tests. Only its source
    # object differs from the current header. Rebuild everything else.
    rebuilt = dict(
        header,
        source=source,
        runner=RUNNER,
        files=hashes,
        slots=sha(encode(rows)),
        trajectories=len(cache),
        stats=ar.score.report(cases, rows),
    )
    require(encode(rebuilt) == raw, "ar378b_replay")
    return rows, grid, cache, [r["hashes"] for r in records[::8]]


def _vote(assess, row, mixes, hits, vads):
    blank = dict.fromkeys((*_OLD, *_NEW), False)
    if not row["clock_ok"]:
        return blank
    # No source, label, reference coverage, programmed time or old verdict.
    slot = dict(
        detected=row["detected"].copy(),
        events=[{k: e[k] for k in _EVENT} for e in row["events"]],
        clock_ok=True,
    )
    vote = assess(
        slot,
        tuple(x.view() for x in mixes),
        tuple(h.copy() for h in hits),
        tuple(v.copy() for v in vads),
    )
    require(
        type(vote) is dict
        and vote.keys() == blank.keys()
        and all(type(v) is bool for v in vote.values())
        and vote["two"] <= vote["one"] <= vote["eligible"]
        and not (vote["short"] and vote["one"]),
        "ar378b_vote",
    )
    previous = row["objection"]
    require(
        vote == blank
        if previous is None
        else all(vote[k] == previous[k] for k in _OLD),
        "ar378b_baseline",
    )
    return vote.copy()


def _counts(row, vote):
    state = ar.score._state(row)
    counts = dict(cases=1, clock_disagreement=not row["clock_ok"])
    counts.update({s: state == s for s in ar.score._STATES})
    for label in ar.score._CLEAR:
        for key in (*_OLD, *_NEW):
            counts[f"{label}_{key}"] = state == label and vote[key]
    return counts


def _change(first, other, left, right):
    delta = ar.score._changes(first, other)
    # Keep loss of a clear interval distinct from a changed answer on two
    # clear publications. A change of role is visible even on equal votes.
    for key in _NEW:
        delta[f"{key}_changed"] = delta["both_clear"] and left[key] != right[key]
    for label in ar.score._CLEAR:
        was = ar.score._state(first) == label
        now = ar.score._state(other) == label
        for key in ("one", "two"):
            a, b = was and left[key], now and right[key]
            delta[f"{label}_{key}_gained"] = b and not a
            delta[f"{label}_{key}_lost"] = a and not b
    return delta


def _totals(cases, rows, votes):
    primary, changes, any_run = ({m: {} for m in ar.score.PROFILES} for _ in range(3))
    for i in range(0, len(rows), 8):
        block = rows[i : i + 8]
        first = block[0]
        profile = first["profile"]
        counts = [_counts(r, votes[i + j]) for j, r in enumerate(block)]
        deltas = {
            f"{r['rotation']}_{r['order']}": _change(first, r, votes[i], votes[i + j])
            for j, r in enumerate(block[1:], 1)
        }
        union = {k: any(c[k] for c in counts) for k in counts[0]}
        for delta in deltas.values():
            for k, value in delta.items():
                union[k] = union.get(k, False) or value
        for group in ("all", "request" if cases[first["id"]]["request"] else "control"):
            ar.score._add(primary[profile], group, counts[0])
            ar.score._add(any_run[profile], group, union)
            for traversal, delta in deltas.items():
                ar.score._add(changes[profile].setdefault(group, {}), traversal, delta)
    return dict(primary=primary, changes=changes, any_run=any_run)


def analyze(root: Path, assess) -> dict:
    """Read the frozen holdout only. The driver authenticates the current code."""
    ar.store.private(root, folder=True)
    folder = root / ar.OUTPUT
    stamp = ar.prev.bank._snapshot(folder)
    require(stamp[1].keys() == {*ar.FILES, "summary.json"}, "ar378b_inventory")
    raw = ar.store.locked(folder / "summary.json", SUMMARY)
    header, cases = ar._source(root)
    snapshot = encode((header, cases))
    rows, grid, cache, hashes = _verified(root, folder, raw, header, cases)

    # A second, bounded pass: verify all old decisions before the first new
    # vote, without retaining 1,400 four-channel mixtures in memory.
    votes = []
    for i, keys in enumerate(hashes):
        trial = grid["trials"][8 * i]
        sample = grid["samples"][trial["sample"]]
        if i % len(ar.score.PROFILES) == 0:
            wave = ar.load(root / "holdout" / (sample["id"] + ".wav"), sample)
        mixes = ar.signals.mixes(sample, wave, trial["profile"], trial["seed"])
        require([sha(x.tobytes()) for x in mixes] == keys, "ar378b_mixes")
        hits, vads = zip(*(cache[k] for k in keys), strict=True)
        for row in rows[8 * i : 8 * i + 8]:
            votes.append(_vote(assess, row, mixes, hits, vads))
    require(len(votes) == len(rows) == _SIZE[1], "ar378b_coverage")
    result = _totals(cases, rows, votes)
    require(
        encode(ar._source(root)) == snapshot
        and ar.store.locked(folder / "summary.json", SUMMARY) == raw
        and ar.prev.bank._snapshot(folder) == stamp,
        "ar378b_changed",
    )
    return dict(
        **ar.prev.FLAGS,
        summary=SUMMARY,
        producer=PRODUCER,
        runner=RUNNER,
        slots=SLOTS,
        cases=len(cases),
        trials=len(rows),
        trajectories=len(cache),
        **result,
    )
