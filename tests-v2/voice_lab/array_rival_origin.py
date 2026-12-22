"""AR378. Reconcile AR226, AR228 and both AR369 acquisitions before intervening.

Use one sealed copy of the original scripts. The newer AR228 reader checks
more file identities than the producer. Its diagnostic tables must still
reconstruct exactly. The classifier sees only levels, geometry and crossings.
"""

from collections import Counter
from copy import deepcopy
from itertools import product

import array_admission as evidence
import array_admission_run as previous
import array_challenge as challenge
import array_effects as effects
import array_house as house
from experiment import require
from hybrid_run import encode, sha
import profile_stage as store

PARENT = "5866a263b5517bc9e2d71bc3633a4aedbc955756"
INDEX = "c361d3b8ebe84766d140ac260c02385c291657e1ea6440025fb4b324003e104e"
OBJECTION = "6122be4c4d2925760daabdfd0236bd428f0fda3c1ed9adb30c65e60e747406f6"
SCORER = "ba08bab2ba3020e783fab4deee01472b4e0e1253"
PRIOR = "ar228-rival"
FLAGS = ("eligible", "relative", "joint", "short", "one", "two")
MODES = ("one", "two")
KEPT = ("winner", "start", "samples", "ambiguous", "recovered", "clipped", "solo")


def baseline(root):
    grid, context = evidence.load(root, previous.CAPTURE)
    previous._check_grid(root, grid, context)
    saved = previous._stored(root / previous.FOLDER, INDEX)
    source = store.record(saved[previous.INDEX], "ar378_parent")["source"]
    require(source["driver"] == PARENT, "ar378_revision")
    cases, slots, _, _, metadata = grid
    files, inputs, results = house.evaluate(
        *grid, None, {k: saved[k] for k in previous.FILES}
    )
    report = effects.report(cases, slots, results, metadata)
    require(
        previous._bind(files, inputs, report, source, context) == saved
        and context["delta"]["flag_changed"] == 0
        and previous.GRID == house._stamp(*grid),
        "ar378_original",
    )
    return grid, context, results, report


def _body(root, grid):
    cases, slots, pcm, _, _ = grid
    old = store.record(
        store.locked(root / PRIOR / previous.REPORT, OBJECTION), "ar378_228"
    )
    require(
        old["schema"] == "nexa-synthetic-ar228-v1"
        and old["source"]["scorer"] == SCORER
        and old["source"]["acoustic"] == evidence.ACOUSTIC
        and old["method"]["ARRAY_OBJECTION.md"] == challenge.PLAN,
        "ar378_record",
    )
    prior = root / evidence.OLD
    doc = store.record(
        store.locked(prior / previous.REPORT, evidence.ACOUSTIC), "ar378_226"
    )
    data = {k: store.locked(prior / k, doc["files"][k]) for k in evidence.ARTIFACTS}
    groups = challenge._summarize(root, (cases, slots, pcm), data)
    require(encode(groups) == encode(old["groups"]), "ar378_objections")
    return data


def minimal(slot):
    return dict(
        detected=list(slot["detected"]),
        events=[{k: e[k] for k in KEPT} for e in slot["events"]],
    )


def _validate(row, old):
    expected = old or dict(eligible=False, relative=False, joint=False)
    require(
        type(row) is dict
        and row.keys() == set(FLAGS)
        and all(type(v) is bool for v in row.values())
        and all(row[k] == expected[k] for k in ("eligible", "relative", "joint"))
        and row["joint"] <= row["relative"] <= row["eligible"]
        and row["two"] <= row["one"] <= row["eligible"]
        and not (row["short"] and row["one"])
        and (old is not None or not any(row.values())),
        "ar378_flags",
    )


def measure(root, grid, assess):
    cases, slots, *_ = grid
    rows = []
    for i, (slot, (trial, sample, mixes, hits, vads)) in enumerate(
        zip(
            slots,
            challenge._stream(root, challenge.a.plan(cases), _body(root, grid)),
            strict=True,
        )
    ):
        require(
            slot["id"] == sample["id"]
            and slot["profile"] == trial["profile"]
            and slot["order"] == house.ORDERS[i % 2],
            "ar378_alignment",
        )
        info = minimal(slot)
        label, old = challenge._observe(slot, mixes, hits, vads)
        # Each pair shares levels. The classifier may not mutate them.
        before = sha(encode([info, hits, vads]))
        row = assess(info, mixes, hits, vads)
        _validate(row, old)
        require(
            before == sha(encode([info, hits, vads]))
            and all(not m.flags.writeable for m in mixes),
            "ar378_classifier",
        )
        rows.append(dict(row, origin=label))
    require(len(rows) == 1392 and house._stamp(*grid) == previous.GRID, "ar378_rows")
    return rows


def _union(rows):
    item = dict(n=1)
    for label in (
        *challenge.LEVELS,
        "ambiguous",
        "unpublished",
        "protected",
        "multiple",
    ):
        cells = [r for r in rows if r["origin"] == label]
        item[label] = int(bool(cells))
        for name in FLAGS:
            item[label + "_" + name] = int(any(r[name] for r in cells))
    for name in FLAGS:
        item[name] = int(any(r[name] for r in rows))
        item[name + "_changed"] = int(rows[0][name] != rows[-1][name])
    return item


def acoustic(cases, slots, rows):
    require(len(slots) == len(rows) == 1392, "ar378_acoustic")
    tables = {k: {} for k in (*house.ORDERS, "any")}
    for i in range(0, len(rows), 2):
        first, second = slots[i : i + 2]
        key = first["id"]
        require(
            second["id"] == key
            and first["profile"] == second["profile"]
            and (first["order"], second["order"]) == house.ORDERS,
            "ar378_pair",
        )
        groups = list(
            effects._groups(cases[key], first["profile"], int(key.split("-")[2]))
        )
        if "implicit" in groups and "off_here" not in groups:
            groups.append("other_implicit")
        for view, interval in zip(
            tables.values(), ([rows[i]], [rows[i + 1]], rows[i : i + 2]), strict=True
        ):
            count = _union(interval)
            for g in groups:
                view.setdefault(g, Counter()).update(count)
    sizes = dict(previous.SIZES, other_implicit=24)
    for view in tables.values():
        require(
            view.keys() == sizes.keys()
            and all(view[k]["n"] == n for k, n in sizes.items()),
            "ar378_coverage",
        )
    return {
        k: {name: dict(c) for name, c in table.items()} for k, table in tables.items()
    }


def intervene(slots, rows, mode):
    require(mode in MODES and len(rows) == len(slots), "ar378_mode")
    copy = deepcopy(slots)
    for slot, mask in zip(copy, rows, strict=True):
        require(type(mask[mode]) is bool, "ar378_bool")
        if mask[mode]:
            events = slot["events"]
            require(
                len(events) == 1
                and not mask["short"]
                and mask["eligible"]
                and all(
                    events[0][k] is False for k in ("ambiguous", "recovered", "clipped")
                ),
                "ar378_ineligible",
            )
            events[0].update(solo=False, ambiguous=True)
    return copy


def check_scripts(grid, changed, rows, mode):
    cases, slots, _, tapes, metadata = grid
    old = house._plan(cases, slots, tapes, metadata)
    new = house._plan(cases, changed, tapes, metadata)
    schedule = list(product(house.ORDERS, house.ARMS, house.ROLES))
    require(
        list(old) == list(new) == schedule[:6] + schedule[6:][::-1], "ar378_schedule"
    )
    for key, (requests, body, digest) in new.items():
        expected = []
        for i, r in old[key][0]:
            expected.append(
                (i, dict(r, solo=False, ambiguous=True) if rows[i][mode] else r)
            )
        require(
            requests == expected
            and body == house._batch(expected)
            and sha(body) == digest,
            "ar378_script",
        )
    return {"-".join(k) + ".jsonl": v[2] for k, v in new.items()}
