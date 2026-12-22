"""AR369. Reconstruct the paired four-room publications from synthetic artifacts.

One release, two independent runs of the native simulation and two CT2
reading directions of the exact same samples. A different onset flag is
permitted, but never a substitute for a content or event check.
"""

from collections import Counter
import math
from pathlib import Path

import array_alternate as acoustic
import array_house as house
import array_listen as history
import experiment as exp
from experiment import require
from hybrid_run import encode, sha
import profile_stage as store
import voice_design_bank as bank

BASE = "6f5b40bb0336b8fb02f9acfe421ee48e657244c2"
LAB = "f92653748e2dc9df19d37025fdf6c66b43d59477"
PLAN = "1d14addf2ccc7cf2430b06240aeeaab55a800466e4ffeb03b71a25e98b33a22f"
NATIVE = "a551b187cc69132c12a79ec637a121105e204dba"
PROCESS = "e52a42837d1db1e4c75112ab67f9e9de28e211b7990b0f4556484754665df81a"
SCORER = "652829a2ce1f83796a1b5b11abd24f8e9e0e18ad"
PRIOR = "03f9e421ea147ca98b7b34d77840f3280ce4e6fc0c3e5c760bfea79c614d2ead"
ACOUSTIC = "212332d78b669a8fc4280c64202a31f4af17c08ff98cde898b68c790c698bb63"
SCHEDULE = "a25ea37fa29d7bdc522d520b0bdb209f547a970e6155b06b0538170a9e1f5418"
ARTIFACTS = acoustic.ARTIFACTS
COPIES = ("ar369-first", "ar369-replica")
OLD = acoustic.OUTPUT
RESULTS = history.PREFIX + "-results"
SIX = history.reader.SCHEDULE
FOLDERS = (*COPIES, OLD, RESULTS, *("-".join((history.PREFIX, o, a)) for o, a in SIX))


def _snapshot(root):
    store.private(root, folder=True)
    stamps = {}
    for name in FOLDERS:
        stamp = bank._snapshot(root / name)
        expected = set(ARTIFACTS) if name in COPIES else {"summary.json"}
        if name == OLD:
            expected.update(ARTIFACTS)
        require(stamp[1].keys() == expected, "ar369_artifacts")
        stamps[name] = stamp
    return stamps


def _copies(root, seal):
    first, second = ({k: store.locked(root / d / k) for k in ARTIFACTS} for d in COPIES)
    hashes = {k: sha(v) for k, v in first.items()}
    require(
        first == second and sha(encode(hashes)) == bank._pin(seal), "ar369_replication"
    )
    return first, hashes


def _old(root, state, grid, current):
    raw = store.locked(root / OLD / "summary.json", ACOUSTIC)
    doc = store.record(raw, "ar369_old")
    require(
        doc["source"]["git"] == history.PRODUCER
        and doc["runner"] == history.BINARY
        and state["protocol"] == doc["protocol"] == acoustic.PROTOCOL
        and all(
            encode(doc[k]) == encode(state[k])
            for k in ("bank", "assets", "schema", *acoustic.FLAGS)
        )
        and doc["distinct_pcm"] == 263
        and doc["tape"] == history.TAPE
        and doc["files"].keys() == set(ARTIFACTS),
        "ar369_bank",
    )
    plan, trace, results = ARTIFACTS
    old = {
        name: store.locked(root / OLD / name, doc["files"][name]) for name in ARTIFACTS
    }
    require(
        old[plan] == current[plan] == encode(grid) and old[trace] == current[trace],
        "ar369_trajectories",
    )
    return acoustic._records(old[results], 1392)


def _separate(rows, past):
    """Only tolerate a clip flag difference. Preserve the flag of the new capture."""
    require(len(rows) == len(past) == 1392, "ar369_positions")
    totals = Counter(
        {
            "flag_changed": 0,
            "now_clipped": 0,
            "now_clear": 0,
            "quiet": 0,
            "continued": 0,
            "unknown": 0,
        }
    )
    stripped = []
    metadata = []
    for i, (row, ref) in enumerate(zip(rows, past, strict=True)):
        require(
            all(
                type(r) is dict
                and type(r.get("index")) is int
                and type(r.get("observed")) is dict
                and type(r["observed"].get("publications")) is list
                for r in (row, ref)
            ),
            "ar369_record",
        )
        require(row["index"] == ref["index"] == i, "ar369_order")
        source = row["observed"]
        old = ref["observed"]
        events = source["publications"]
        require(
            type(events) is list and len(events) == len(old["publications"]),
            "ar369_publications",
        )
        group = []
        plain = []
        matched = []
        for e, prior in zip(events, old["publications"], strict=True):
            require(
                type(e) is dict
                and type(prior) is dict
                and "receipt" not in prior
                and e.keys() == prior.keys() | {"receipt"}
                and type(e.get("clipped")) is type(prior.get("clipped")) is bool
                and type(e.get("recovered")) is bool,
                "ar369_shape",
            )
            m = e["receipt"]
            require(
                type(m) is dict
                and m.keys() == {"score", "rms", "kind", "command_tail"}
                and type(m["kind"]) is int
                and m["kind"] == (4 if e["recovered"] else 1)
                and m["command_tail"] in ("quiet", "unknown", "continued")
                and all(
                    type(m[k]) is float
                    and 0 <= m[k] <= 1
                    and math.copysign(1, m[k]) > 0
                    for k in ("score", "rms")
                ),
                "ar369_meta",
            )
            copy = {k: e[k] for k in prior}
            plain.append(copy)
            matched.append(dict(copy, clipped=prior["clipped"]))
            group.append(m)
            totals[m["command_tail"]] += 1
            if e["clipped"] != prior["clipped"]:
                totals["flag_changed"] += 1
                totals["now_clipped" if e["clipped"] else "now_clear"] += 1
        check = dict(row, observed=dict(source, publications=matched))
        require(encode(check) == encode(ref), "ar369_position_change")
        stripped.append(dict(row, observed=dict(source, publications=plain)))
        metadata.append(group)
    return stripped, metadata, dict(totals)


def _historical(root, pcm):
    raw = store.locked(root / RESULTS / "summary.json", PRIOR)
    doc = store.record(raw, "ar369_history")
    info = doc["source"]
    require(
        info["scorer"] == SCORER
        and info["producer"] == history.PRODUCER
        and info["tape"] == history.TAPE
        and info["acoustic"] == ACOUSTIC
        and info["native"] == history.BINARY
        and info["protocol"] == acoustic.PROTOCOL
        and all(
            exp.digest(exp.LAB / k) == digest for k, digest in info["files"].items()
        ),
        "ar369_readers",
    )
    pins = [doc["runs"][o + "-" + a] for o, a in SIX]
    require(sha(("\n".join(pins) + "\n").encode()) == SCHEDULE, "ar369_pins")
    ordered = history.ct2_report._pins(pins)
    tapes = {
        (a, o): history._read(
            info,
            pcm,
            (o, a),
            store.locked(history._path(root, (o, a)) / "summary.json", pin),
        )
        for (o, a), pin in ordered.items()
    }
    return raw, info, tapes, pins


def load(root: Path, seal: str):
    before = _snapshot(root)
    state, cases = acoustic._scope(root)
    grid = acoustic.plan(cases)
    files, hashes = _copies(root, seal)
    past = _old(root, state, grid, files)
    rows = acoustic._records(files[ARTIFACTS[2]], 1392)
    events, metadata, delta = _separate(rows, past)
    cache = acoustic._cache(files[ARTIFACTS[1]])
    slots, pcm = acoustic._population(root, grid, events, cache)
    prior, original = acoustic._population(root, grid, past, cache)
    require(
        len(slots) == len(prior) == 1392
        and list(pcm) == list(original)
        and len(pcm) == 263
        and sha(encode(list(pcm))) == history.TAPE
        and all(pcm[k].tobytes() == original[k].tobytes() for k in pcm),
        "ar369_pcm",
    )
    raw, info, tapes, pins = _historical(root, pcm)
    require(
        history._comparison(root, info, (cases, prior, original), pins) == raw,
        "ar369_previous",
    )
    stamp = house._stamp(cases, slots, pcm, tapes, metadata)
    require(
        before == _snapshot(root) and acoustic._scope(root) == (state, cases),
        "ar369_changed",
    )
    return (cases, slots, pcm, tapes, metadata), dict(
        release=BASE,
        lab=LAB,
        plan=PLAN,
        acquisition=NATIVE,
        audiod=PROCESS,
        artifacts=hashes,
        capture=seal,
        metadata=sha(encode(metadata)),
        evidence=stamp,
        comparison=PRIOR,
        acoustic=ACOUSTIC,
        schedule=SCHEDULE,
        tape=history.TAPE,
        delta=delta,
    )
