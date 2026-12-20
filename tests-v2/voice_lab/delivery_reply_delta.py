"""FT109-S. Isolate the two exact F12 clarification contracts in synthetic BA1.

python -BsuP -m delivery_reply_delta ROOT --ft63 INDEX_SHA \
    --left REV60 BIN60 INDEX60 --right REV61 BIN61 INDEX61 \
    --summary FT109C_SHA [--verify SUPPLEMENT_SHA]

Each model and order is a separate comparison. Positions are joined on the
authenticated case keys. A byte change can leave all parsed fields unchanged.
Only a change confined to reply on F12 can explain the historical discrepancy.
The two replies then have to meet their own exact contract, including FT63-J
receipts and FT63-M coverage. No alternative wording, live playback, household
permission or action is inferred. The sealed FT109-C scores stay unchanged.
The single-scene claim concerns only the changed position across all six
comparisons. Unchanged F12 replies are outside that claim.
"""

import os
from pathlib import Path
import sys

import delivery_repeat_score as compare
from delivery_repeat_score import echo, stage
import experiment as exp
from experiment import require
import function_journey as fj
from hybrid_run import encode, sha
from journey_identity import digest
import prompt_reference as pj

LEFT = "d32e6ea456f6402a0a3a295907f4c492d6e8b526"
RIGHT = "96b0f0c69990ec072072ddc8bed7b7758a06dc02"
# Full external FT109-C source identity from the reviewed c5671ae1 checkout.
HISTORY = dict(
    git="c5671ae1841e13352873c6dcc3811899abfe63e4",
    reader="a4c156b7371eab8b6e1b1c7285c788c7a7e65550bfed9fab9643a6c4f4f76476",
    scorer="502d16ef93a41dbcf5f7a5170d07a986eae67d5d269113762cd812ad82ea3835",
    driver={
        "delivery_repeat": "9f00042ca34c263703431928f38315777e198eeebfa4bf1144379820e2b6571d",
        "delivery_echo": "1b75df11af1fd2aeebf759ab67d65d3ff6281d8f601160e24e2e8417a1a49777",
        "delivery_echo_run": "eee6d78146bb55e65c30da199a62444e8449552a1b37c779343985d2e7d89b54",
        "delivery_echo_tables": "68bbefeab4e791e539d212a6a67c536dabe10a4bda71717e12b739c37e333461",
        "delivery_echo_receipts": "ec117be02fab21f2e66346c763b5d74d3e429116d94bf226c2cda91171b88a1c",
    },
)
# The same checkout's complete reader inventory excluding only reader.git.
FILES = "f0366ecaa3d1974932707c285b9c624f2d608d7d8836a62c781b09cc266de84a"
ORACLES = {
    "function_journey": "4f1e0c4bfbdf729c373e1a0ab9422965d83749b0c188814578535d8069d85247",
    "prompt_reference": "0f1005fe02c572b15531ba52ad48bf42280711485a940e3bdee76b85fc859598",
}


def _source():
    # Keep both revisions visible. Check consistency of the on-disk sources
    # under trusted imports, without changing a module or a producer identity.
    require(
        Path(__file__).resolve() == exp.LAB / "delivery_reply_delta.py"
        and Path(compare.__file__).resolve() == exp.LAB / "delivery_repeat_score.py"
        and Path(echo.inputs.offline.__file__).resolve()
        == exp.LAB / "delivery_reads.py",
        "ft109s_source",
    )
    live = compare._source()
    source = echo.inputs.offline._source()
    reader = dict(source["reader"])
    historical = dict(source, reader=dict(reader, git=HISTORY["git"]))
    require(
        live["scorer"] == HISTORY["scorer"]
        and live["driver"] == HISTORY["driver"]
        and live["reader"] == sha(encode(source))
        and sha(encode(historical)) == HISTORY["reader"]
        and reader.pop("git") == live["git"]
        and sha(encode(dict(source, reader=reader))) == FILES,
        "ft109s_source",
    )
    for module in (fj, pj):
        path = exp.LAB / (module.__name__ + ".py")
        require(
            Path(module.__file__).resolve() == path
            and exp.digest(path) == ORACLES[module.__name__],
            "ft109s_oracle",
        )
    return dict(
        git=live["git"],
        reader=live["reader"],
        oracles=ORACLES.copy(),
        supplement=exp.digest(Path(__file__)),
    )


def _scene(case):
    return (
        case["request"]
        and not case["action"]
        and case["goal"] == "f12"
        and case["expected"] == "ask_scene"
    )


def _check_scene(case, item, original, payload, a, b):
    """The caller has already validated both unmodified rows through evaluate."""
    old = fj.oracle(case, payload["initial"])
    new = pj.oracle(case, payload["initial"])
    require(
        old["kind"] == "clarification"
        and old["initial"] == payload["initial"]
        and type(new["reply"]) is str
        and new["reply"].strip()
        and new["reply"] != old["reply"]
        and encode(new) == encode(dict(old, reply=new["reply"])),
        "ft109s_contract",
    )
    if a["reply"] != old["reply"] or b["reply"] != new["reply"]:
        return None

    def valid(row, expected):
        turn = echo.receipts._wire(payload, row)
        counts = echo.receipts._score(case, payload, row, turn, expected)
        bits = compare.tables._projection(case, item, original, counts)
        return bits["success"]

    return valid(a, old), valid(b, new)


def _lines(raw, n):
    require(
        type(raw) is bytes
        and 0 < n <= echo.BATCH
        and 0 < len(raw) <= stage.LIMIT
        and raw.endswith(b"\n")
        and b"\r" not in raw,
        "ft109s_row",
    )
    rows = raw[:-1].split(b"\n")
    require(
        len(rows) == n and all(0 < len(row) <= echo.LINE for row in rows),
        "ft109s_row",
    )
    return rows


def _cell(data, original, payloads, left, right):
    cases, _, _, items = data
    n = len(payloads)
    scheduled = sum(_scene(c) for c in cases.values())
    delivered = sum(_scene(cases[k]) for k in payloads)
    cell = dict(
        n=len(cases),
        delivered=n,
        absent=len(cases) - n,
        scene_scheduled=scheduled,
        scene_delivered=delivered,
        scene_absent=scheduled - delivered,
        wire_changed=0,
        serialization_only=0,
        reply_only=0,
        reply_and_other=0,
        other_only=0,
        changed_controls=0,
        non_scene_reply_only=0,
        scene_unexpected_reply_only=0,
        scene_expected_reply_only=0,
        scene_left_meets_fj=0,
        scene_right_meets_pj87=0,
        scene_both_meet=0,
        scene_obligation_failed=0,
        other_fields={f: 0 for f in echo.receipts._OUTPUT.split() if f != "reply"},
    )
    positions = {
        k: set()
        for k in (
            "wire_changed",
            "reply_only",
            "scene_expected_reply_only",
            "scene_both_meet",
        )
    }
    # The exact same immutable byte strings and ordered payloads were bound by
    # compare._rebuild, including counts, keys, terminating LF and input SHA.
    for (k, payload), x, y in zip(
        payloads.items(), _lines(left, n), _lines(right, n), strict=True
    ):
        if x == y:
            continue
        positions["wire_changed"].add(k)
        case = cases[k]
        cell["changed_controls"] += int(not case["request"])
        a, b = (stage.record(line, "ft109s_row") for line in (x, y))
        require(
            type(a) is type(b) is dict
            and a.keys() == b.keys() == set(echo.receipts._OUTPUT.split()),
            "ft109s_row",
        )
        fields = {f for f in cell["other_fields"] if encode(a[f]) != encode(b[f])}
        for field in fields:
            cell["other_fields"][field] += 1
        if a["reply"] == b["reply"]:
            cell["other_only" if fields else "serialization_only"] += 1
            continue
        if fields:
            cell["reply_and_other"] += 1
            continue
        positions["reply_only"].add(k)
        if not _scene(case):
            cell["non_scene_reply_only"] += 1
            continue
        valid = _check_scene(case, items[k], original[k], payload, a, b)
        if valid is None:
            cell["scene_unexpected_reply_only"] += 1
            continue
        positions["scene_expected_reply_only"].add(k)
        cell["scene_left_meets_fj"] += int(valid[0])
        cell["scene_right_meets_pj87"] += int(valid[1])
        if all(valid):
            positions["scene_both_meet"].add(k)
        else:
            cell["scene_obligation_failed"] += 1
    cell.update({field: len(ids) for field, ids in positions.items()})
    return cell, positions


def _report(data, schedule, left, right):
    original, _, batches = schedule
    models, sets = {}, {}
    for model, order, name in echo.series(False):
        cell, positions = _cell(data, original, batches[name], left[name], right[name])
        models.setdefault(model, {})[order] = cell
        for field, ids in positions.items():
            sets.setdefault(field, []).append(ids)
    # Compare positions across the six observations without pooling their counts.
    overlap = {}
    for field, groups in sets.items():
        union = set.union(*groups)
        common = set.intersection(*groups)
        overlap[field] = dict(
            unique=len(union),
            common=len(common),
            same_nonempty=bool(common) and union == common,
        )
    return dict(
        models=models,
        positions=overlap,
        same_single_scene_reply_only=(
            overlap["wire_changed"]["unique"] == 1
            and overlap["scene_both_meet"]["common"] == 1
        ),
    )


def _inventory_seals(data):
    # Retain only digests. Dict equality alone misses changes in position and
    # considers booleans equal to integers. Include unpublished cases too.
    return tuple(sha(encode(list(column.items()))) for column in data)


def _schedule_seal(schedule):
    original, selected, batches = schedule
    return sha(
        encode(
            [
                list(original.items()),
                selected,
                [(name, list(rows.items())) for name, rows in batches.items()],
            ]
        )
    )


def run(root, ft63, left, right, summary, verify=None):
    with echo.inputs.run._evidence():
        bindings = dict(
            ft63=(ft63, None), left=compare._arm(left), right=compare._arm(right)
        )
        require(
            left[0] == LEFT
            and right[0] == RIGHT
            and ft63 == compare.FT63
            and len({ft63, left[2], right[2]}) == 3
            and digest(summary)
            and (verify is None or digest(verify)),
            "ft109s_pins",
        )
        source = _source()
        base = stage.private(root, folder=True)
        folder = root / f"ft109-score-{LEFT}-{RIGHT}"
        out = root / f"ft109-reply-{LEFT}-{RIGHT}"
        if verify is None:
            require(not os.path.lexists(out), "ft109s_new")
        else:
            prior = compare._summary(out, verify)
        historical = compare._summary(folder, summary)
        paths = dict(
            ft63=root / "ft63-echo1",
            left=compare.repeat.folder(root, LEFT),
            right=compare.repeat.folder(root, RIGHT),
        )
        snapshots = {s: compare._snapshot(p) for s, p in paths.items()}
        files = {s: echo._saved(p, False, bindings[s][0]) for s, p in paths.items()}
        data = echo._load(root)
        inventory = _inventory_seals(data)
        schedule = compare._schedule(data)
        schedule_pin = _schedule_seal(schedule)
        panels = {
            s: compare._rebuild(f, *bindings[s], data, schedule)
            for s, f in files.items()
        }
        require(left[1] != right[1], "ft109s_binary")
        # Rebuild every FT109-C cell under its original source binding, separate
        # from this supplement's reviewed checkout and PJ87 oracle.
        report = compare._report(data, panels, HISTORY)
        require(encode(report) == historical[0], "ft109s_history")
        raw = encode(
            dict(
                schema="nexa-synthetic-ft109s-v1",
                synthetic_only=True,
                physical_actions_measured=False,
                source=source,
                ft109c=summary,
                historical_source=HISTORY,
                inputs=report["inputs"],
                **_report(data, schedule, files["left"], files["right"]),
            )
        )
        seal = sha(raw)
        require(len(raw) < stage.LIMIT, "ft109s_size")
        after = echo._load(root)
        for side, path in paths.items():
            echo._saved(path, False, bindings[side][0], files[side])
            require(compare._snapshot(path) == snapshots[side], "ft109s_files")
        require(
            _inventory_seals(data) == inventory == _inventory_seals(after)
            and echo.selected(after[0], after[3], False) == schedule[1]
            and _schedule_seal(schedule)
            == schedule_pin
            == _schedule_seal(compare._schedule(after))
            and compare._summary(folder, summary) == historical
            and os.path.samestat(base, stage.private(root, folder=True))
            and _source() == source,
            "ft109s_drift",
        )
        if verify is None:
            stage.store_new(root, out, {compare.SUMMARY: raw})
            require(compare._summary(out, seal)[0] == raw, "ft109s_output")
        else:
            require(
                seal == verify
                and prior[0] == raw
                and compare._summary(out, verify) == prior,
                "ft109s_recheck",
            )
        return seal


def main(argv=None):
    parser = exp.Parser(description=__doc__, allow_abbrev=False)
    parser.add_argument("root", type=Path)
    for side in ("left", "right"):
        parser.add_argument(
            "--" + side,
            required=True,
            action="append",
            nargs=3,
            metavar=("REVISION", "BINARY_SHA", "INDEX_SHA"),
        )
    for name in ("ft63", "summary", "verify"):
        parser.add_argument("--" + name, required=name != "verify", action="append")
    args = vars(parser.parse_args(argv))
    mask = os.umask(0o077)
    try:
        for name, value in args.items():
            if name != "root" and value is not None:
                require(len(value) == 1, "ft109s_duplicate")
                args[name] = value[0]
        print(run(**args))
        return 0
    except KeyboardInterrupt:
        return 130
    except exp.Invalid:
        return 1
    except Exception:
        print("ft109s_error", file=sys.stderr)
        return 2
    finally:
        os.umask(mask)


if __name__ == "__main__":
    raise SystemExit(main())
