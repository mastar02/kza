"""WT453. Reopen the 18 WT307 synthetic acquisitions behind all 14 checks.

Run with the WT307 checkout *first* on PYTHONPATH and this driver's directory
last. The original reader rebuilds each RPC, schedule and clock observation.
Only scripts for the simulator leave this stage. No PCM is persisted.
"""

from collections import Counter
from pathlib import Path
import sys

import adapted_pair as wt
import experiment as exp
from experiment import require
import hybrid_run
from hybrid_run import encode, sha
import journey_join
import profile_stage as stage

PLAN = "3845b67532082f480365f3db22c8d8123c6ea837870632dabd4cae023b836632"
ORIGINAL = "ec117db73177247384b7e71f3ff71788559f9aac"
# SHA256 of 'label SP sha256 LF' for each comparison in the three sealed
# inventories, in protocol order, without local installation paths.
REPORTS = "138fa70427e644e619a709cd65bbb786f9421f0f380d9ab860678fc8433f3b6e"
COHORTS = ("reference", "variant")
ORDERS = ("forward", "reverse")
ENGINES = ("base", "wla1", "wla2")
SCHEMA = "nexa-synthetic-wt453-inputs-v1"
OUT = "wt453-source"
FILE = "index.json"


def _schedule():
    for arm in COHORTS:
        label = f"p81-{arm[:3]}"
        for order in ORDERS:
            for engine in ("wla2", "wla1"):
                yield (
                    f"{label}-{order[0]}-b-{engine}",
                    arm,
                    ("base", order),
                    (engine, order),
                )
        repeat = ("base", "wla2", "wla1") if arm == "reference" else ENGINES
        for engine in repeat:
            yield (
                f"{label}-f-rep-{engine}",
                arm,
                (engine, "forward"),
                (engine, "reverse"),
            )


def _reports(root):
    # Read only the fixed filenames. Check the set of seals before consuming
    # a comparison as a source of acquisition pins.
    records = {}
    for label, *_ in _schedule():
        folder = root / ("wt136-score-" + label)
        stage.private(folder, folder=True)
        require({f.name for f in folder.iterdir()} == {wt.pair.REPORT}, "wt453_files")
        records[label] = stage.locked(folder / wt.pair.REPORT)
    manifest = "".join(f"{k} {sha(v)}\n" for k, v in records.items())
    require(len(records) == 14 and sha(manifest.encode()) == REPORTS, "wt453_seals")
    return {k: stage.record(v, "wt453_json") for k, v in records.items()}


def _sides(reports):
    require(list(reports) == [k for k, *_ in _schedule()], "wt453_order")
    sides = {}
    for label, arm, left, right in _schedule():
        r = reports[label]
        require(
            r["schema"] == wt.SCHEMA
            and r["source"] == ORIGINAL
            and r["plan"] == wt.PJ81_PLAN
            and r["matrix"] == wt.inputs.MATRIX
            and r["discard"] is False
            and all(r[k] is v for k, v in wt.score._SCOPES.items()),
            "wt453_origin",
        )
        for side, (engine, order) in zip(
            ("before", "after"), (left, right), strict=True
        ):
            item = r[side]
            opts = dict(wt.inputs.DEFAULTS, arm=arm, order=order)
            del opts["batch"]
            key = (arm, engine, order)
            require(
                item["engine"] == engine
                and encode(item["options"]) == encode(opts)
                and item["binary"] == wt.PJ81
                and item["sha256"] == wt.PJ81_BINARY
                and len(item["acquisitions"]) == wt.pair.BATCHES[arm]
                and encode(sides.setdefault(key, item)) == encode(item),
                "wt453_series",
            )
    pins = [a["pin"] for item in sides.values() for a in item["acquisitions"]]
    require(
        len(sides) == 12
        and len(pins) == len(set(pins)) == 18
        and all(wt.identity.digest(p) for p in pins),
        "wt453_pins",
    )
    return sides


def _batch(root, cases, guides, folder, pin, original, binary, args):
    import verifier_clip

    bank, raw, calls, doc = wt.reader.verified(
        root, folder, pin, original, binary, *args
    )
    require(
        encode(list(bank.items())) == encode(list(cases.items()))
        and sha(encode(doc)) == pin
        and doc["journey"]["source"]["git"] == ORIGINAL
        and doc["journey"]["binary"]["git"] == wt.PJ81
        and doc["files"][wt.reader.ASR] == sha(encode(calls)),
        "wt453_batch",
    )
    rows = wt._bound_rows(cases, folder, doc, raw)
    items = wt.prompt.analyze(root, cases, rows, calls)
    joined = journey_join.join(rows, calls)
    out = []
    for row, item, joins in zip(rows, items, joined, strict=True):
        k = row["case"]["id"]
        base = wt.pj._reading(cases[k], row, item, guides)
        bracket = wt.reader.adapted_bracket.check(row)
        require(not (bracket["has_uncertain"] or bracket["has_after"]), "wt453_bracket")
        fixed, reading = wt._bounded(row, item, base, bracket)
        clip = verifier_clip.extract(root, cases[k], row, joins, reading)
        require(reading["bits"]["command"] is (clip is not None), "wt453_delivery")
        if clip is not None:
            clip = dict(clip)
            pcm = clip.pop("pcm")
            require(sha(pcm.tobytes()) == clip["entry"]["key"], "wt453_pcm")
        out.append(
            (
                k,
                fixed,
                dict(bits=reading["bits"], condition=reading["condition"], clip=clip),
            )
        )
    return out


def _column(root, cases, guides, original, binary, side):
    opts = side["options"]
    arm, order, engine = opts["arm"], opts["order"], side["engine"]
    joined = []
    for n, a in enumerate(side["acquisitions"]):
        name = f"wt136-p81-{arm}-{order[0]}{n}-{engine}"
        joined.extend(
            _batch(
                root,
                cases,
                guides,
                root / name,
                a["pin"],
                original,
                binary,
                (engine, arm, order, n),
            )
        )
    ordered = [k for k, c in cases.items() if c["cohort"] == arm]
    if order == "reverse":
        ordered.reverse()
    require([k for k, _, _ in joined] == ordered, "wt453_ordinals")
    counts, bits = wt.score.summarize(cases, [i for _, i, _ in joined])
    require(
        encode(counts) == encode(side["counts"])
        and all(encode(row["bits"]) == encode(bits[k]) for k, _, row in joined),
        "wt453_recount",
    )
    return {k: row for k, _, row in joined}


def _positions(cases, columns):
    counts = Counter()
    positions = []
    for key, c in cases.items():
        arm = c["cohort"]
        if arm not in COHORTS:
            continue
        reads = {e: {o: columns[arm, e, o][key] for o in ORDERS} for e in ENGINES}
        rows = [r for block in reads.values() for r in block.values()]
        entry = None if rows[0]["clip"] is None else rows[0]["clip"]["entry"]
        ok = True
        for row in rows:
            clip = row["clip"]
            require(
                encode(row["condition"]) == encode(rows[0]["condition"])
                and (clip is None) is (entry is None)
                and row["bits"]["command"] is (entry is not None),
                "wt453_selection",
            )
            if clip is not None:
                require(
                    encode(clip["entry"]) == encode(entry)
                    and type(entry["kind"]) is int
                    and entry["kind"] in (1, 5)
                    and entry["complete"] is True,
                    "wt453_interval",
                )
                if clip["item"]["trace"]["unrepresentable"]:
                    ok = False
        kind = (
            "absent" if entry is None else {1: "primary", 5: "secondary"}[entry["kind"]]
        )
        counts[kind] += 1
        if not ok:
            counts[kind + "_unrepresented"] += 1
        positions.append(dict(id=key, kind=kind, representable=ok, readings=reads))
    return positions, dict(counts)


def _driver():
    import verifier_clip

    parent = Path(__file__).parent
    files = [Path(__file__), Path(verifier_clip.__file__)]
    origin = [Path(m.__file__) for m in (wt, exp, journey_join, hybrid_run, stage)]
    plan = parent / "VERIFIER_REPLAY.md"
    require(
        all(p == p.resolve() and p.parent == parent for p in files)
        and parent != exp.LAB
        and all(p == p.resolve() and p.parent == exp.LAB for p in origin)
        and plan == plan.resolve()
        and exp.digest(plan) == PLAN
        and exp.source()["git"] == ORIGINAL,
        "wt453_path",
    )
    return {p.name: exp.digest(p) for p in files}


def build(root, original, binary):
    with wt.run._evidence():
        stage.private(root, folder=True)
        driver = _driver()
        sides = _sides(_reports(root))
        cases = wt.inputs.bank(root)
        matrix = encode(list(cases.items()))
        guides = {
            wt.prompt.oracle(c)["reply"]: c["expected"].removeprefix("ask_")
            for c in cases.values()
            if c["expected"] in ("ask_climate", "ask_scene")
        }
        require(
            len(guides) == 2 and set(guides.values()) == {"climate", "scene"},
            "wt453_guides",
        )
        cols = {
            k: _column(root, cases, guides, original, binary, v)
            for k, v in sides.items()
        }
        positions, counts = _positions(cases, cols)
        require(
            len(positions) == 222
            and counts.get("absent") == 90
            and counts.get("primary", 0) + counts.get("secondary", 0) == 132
            and encode(list(wt.inputs.bank(root).items())) == matrix
            and _driver() == driver
            and _sides(_reports(root)) == sides,
            "wt453_changed",
        )
        return encode(
            dict(
                schema=SCHEMA,
                **wt.score._SCOPES,
                plan=PLAN,
                driver=driver,
                source=ORIGINAL,
                reports=REPORTS,
                matrix=wt.inputs.MATRIX,
                positions=positions,
                counts=counts,
            )
        )


def run(root, original, binary, verify=None):
    folder = root / OUT
    stage.private(root, folder=True)
    if verify is not None:
        require(wt.identity.digest(verify), "wt453_pin")
        stage.private(folder, folder=True)
        stage.locked(folder / FILE, verify)
    raw = build(root, original, binary)
    if verify is None:
        stage.store_new(root, folder, {FILE: raw})
        verify = sha(raw)
    stage.private(folder, folder=True)
    require(
        {p.name for p in folder.iterdir()} == {FILE}
        and stage.locked(folder / FILE, verify) == raw,
        "wt453_rebuild",
    )
    return verify


def main(argv=None):
    p = exp.Parser()
    for name in ("root", "original", "binary"):
        p.add_argument(name, type=Path)
    p.add_argument("--verify", action="append")
    a = p.parse_args(argv)
    with wt.run._evidence():
        [pin] = a.verify or [None]
        print(run(a.root, a.original, a.binary, pin))


if __name__ == "__main__":
    try:
        main()
    except (exp.Invalid, OSError, RuntimeError, ValueError):
        sys.exit("WT453 input verification failed")
