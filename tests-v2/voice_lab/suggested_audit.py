"""HV344. Audit lexical carryover on the historical FA1 synthetic reads."""

import os
from pathlib import Path
import sys

import experiment as exp
from experiment import require
import factor_audit as fa
import hybrid_run
from hybrid_run import sha
import profile_stage as stage
import suggested_span as span

AUDIT = "3aa45d474ec5197db036f362c78fe175ef268618698a2cb93bd880931a871389"
DRIVER = "c2fbd5dbe81d7bfd489874950d1ae6a303a38d1d"
PLAN = "4b7463cc7908f9c13f5d107619d9947785132ffc7d4b3f93e1625d846813a02e"
OUTPUT = "hv344-synthetic.json"
SI1 = "si1-rc37si1full1"
FA1 = "fa1-rc38fa1r1"


def _historical(root):
    # Both reports are external anchors. The original FA1 driver itself is
    # replayed on DRIVER, whose native sources differ from the current tree.
    audit = stage.record(stage.locked(root / "fa1-audit.json", AUDIT), "hv344_audit")
    base = stage.record(
        stage.locked(root / SI1 / "report.json", fa.si.REPORT), "hv344_si1"
    )
    for d in (audit, base):
        require(
            d["synthetic_only"] is True
            and d["production_authorized_by_report"] is False
            and d["groups"].keys() == set(fa.fr.SPLITS),
            "hv344_scope",
        )
    require(
        audit["schema"] == "fa1-audit-v1"
        and audit["source"]["git"] == DRIVER
        and audit["source"]["dirty"] is False
        and audit["producer"] == fa.ORIGIN
        and audit["protocol"] == fa.fr.PROTOCOL
        and audit["baseline_drift"] is False
        and audit["reference"] == fa.si.REPORT
        and audit["evaluator"] == fa._evaluator(),
        "hv344_history",
    )
    return audit, base


def _snapshot(root):
    names = [root / "fa1-audit.json", root / SI1 / "report.json"]
    for split in fa.fr.SPLITS:
        names.append(root / FA1 / (split + ".json"))
        names.extend(root / SI1 / split / n for n in fa.fr.si.FILES)
    for path in names:
        stage.private(path)
    return exp.stamps({str(i): p for i, p in enumerate(names)})


def _source():
    require(
        os.environ.get("CUDA_VISIBLE_DEVICES") == ""
        and exp.digest(exp.LAB / "SUGGESTED_SPAN.md") == PLAN,
        "hv344_offline",
    )
    files = {}
    for mod, name in (
        (sys.modules[__name__], "suggested_audit.py"),
        (span, "suggested_span.py"),
        (stage, "profile_stage.py"),
        (hybrid_run, "hybrid_run.py"),
    ):
        path = exp.LAB / name
        require(Path(mod.__file__) == path.resolve(strict=True) == path, "hv344_module")
        files[name] = exp.digest(path)
    return dict(driver=exp.source()["git"], modules=files, plan=PLAN)


def _anchors(historical, view, key, level):
    # FA1 also recorded all-cut results, but only for the control groups.
    if key == "off_literal":
        return {}
    control = key in fa.scorer.CONTROLS
    scores = historical[view][key]
    if level == "first":
        fields = ["initial_nexa", "exact_text"]
        if control:
            fields.extend(("exposed", "any_exposed"))
    elif control:
        scores = scores.get("by_cut", {})
        fields = ["initial_nexa", "exposed"]
    else:
        return {}
    require(set(fields) <= scores.keys(), "hv344_anchors")
    return {field: scores[field] for field in fields}


def _validate(report, historical):
    require(
        report.keys() == historical["coverage"].keys() | {"off_literal"}, "hv344_groups"
    )
    for key, group in report.items():
        scope = group["coverage"]
        require(
            group.keys() == {"raw", "filtered", "coverage"}
            and scope.keys() == historical["coverage"]["all"].keys()
            and all(type(v) is int and v >= 0 for v in scope.values())
            and scope["waves"] == scope["with_cut"] + scope["no_cut"]
            and (scope["with_cut"] == 0) == (scope["cuts"] == 0)
            and scope["multiple"] <= scope["with_cut"]
            and scope["multiple"] + scope["with_cut"] <= scope["cuts"]
            and (scope["multiple"] == 0) == (scope["with_cut"] == scope["cuts"])
            and scope["with_cut_words"] <= scope["ref_words"],
            "hv344_scope_counts",
        )
        if key != "off_literal":
            require(
                fa.encoded(scope) == fa.encoded(historical["coverage"][key]),
                "hv344_coverage",
            )
        else:
            require(
                all(
                    v <= historical["coverage"]["off_here"][field]
                    for field, v in scope.items()
                ),
                "hv344_literal",
            )
        for view in ("raw", "filtered"):
            require(group[view].keys() == {"first", "clips"}, "hv344_views")
            for level, n in (("first", scope["with_cut"]), ("clips", scope["cuts"])):
                data = group[view][level]
                anchors = _anchors(historical, view, key, level)
                values = data["cells"]
                require(
                    data.keys() == {"cells", "pairs"}
                    and set(values) == set(fa.fr.CELLS)
                    and len(data["pairs"]) == 4,
                    "hv344_cells",
                )
                fields = {"n", *span._COUNTS}
                if level == "first":
                    fields.update(("suppress", "any_exposed"))
                for i, k in enumerate(fa.fr.CELLS):
                    row = values[k]
                    require(
                        row.keys() == fields
                        and type(row["n"]) is int
                        and row["n"] == n
                        and all(
                            type(v) is int and 0 <= v <= n
                            for m, v in row.items()
                            if m != "suppress"
                        ),
                        "hv344_range",
                    )
                    for metric, scores in anchors.items():
                        require(row[metric] == scores["counts"][i], "hv344_counts")
                    if level != "first":
                        continue
                    require(row["exposed"] <= row["any_exposed"], "hv344_exposure")
                    require(set(row["suppress"]) == set(span.FLAGS), "hv344_suppress")
                    for flag, z in row["suppress"].items():
                        require(
                            z.keys()
                            == {
                                "exact_lost",
                                "exposed_removed",
                                "exposed_remaining",
                                "any_exposed_remaining",
                            }
                            and all(type(v) is int and 0 <= v <= n for v in z.values())
                            and z["exact_lost"] <= min(row[flag], row["exact_text"])
                            and z["exposed_removed"] <= row[flag]
                            and z["exposed_removed"] + z["exposed_remaining"]
                            == row["exposed"]
                            and z["exposed_remaining"]
                            <= z["any_exposed_remaining"]
                            <= row["any_exposed"]
                            and row["any_exposed"] - z["any_exposed_remaining"]
                            <= z["exposed_removed"],
                            "hv344_cost",
                        )
                for j, (a, b) in enumerate(
                    zip(fa.fr.CELLS[::2], fa.fr.CELLS[1::2], strict=True)
                ):
                    pairs = data["pairs"][a + "_" + b]
                    require(
                        set(pairs)
                        == values[a].keys() - {"suppress", "n"}
                        == values[b].keys() - {"suppress", "n"},
                        "hv344_fields",
                    )
                    for field, p in pairs.items():
                        lost, gained = p["lost"], p["gained"]
                        require(
                            p.keys() == {"lost", "gained"}
                            and type(lost) is type(gained) is int
                            and 0 <= lost <= min(values[a][field], n - values[b][field])
                            and 0
                            <= gained
                            <= min(values[b][field], n - values[a][field])
                            and values[b][field] - values[a][field] == gained - lost,
                            "hv344_pair",
                        )
                        if field in anchors:
                            require(
                                [gained, lost] == anchors[field]["edges"][-4 + j],
                                "hv344_edges",
                            )


def _split(root, split, audit, base):
    original = audit["groups"][split]
    binding = base["groups"][split]
    cases, grid, meta = fa.fr.load(root, root / FA1, split, original["input_sha256"])
    linked, _, _, rows = fa.si.restore(root, root / SI1, split, binding)
    require(
        meta["source"]["git"] == fa.ORIGIN
        and cases == linked
        and list(cases) == list(linked) == list(grid)
        and meta["inputs"]["segments_sha256"] == binding["pins"]["segments.jsonl"]
        and fa.parity(rows, grid) == original["baseline"]
        and fa.costs(meta) == original["performance"]
        and fa.encoded(fa.scorer.summarize(cases, grid))
        == fa.encoded(original["scores"]),
        "hv344_rebuild",
    )
    result = span.report(cases, grid)
    _validate(result, original["scores"])
    return result


def run(root: Path, verify=None):
    node = stage.private(root, folder=True)
    out = root / OUTPUT
    if verify is None:
        require(not os.path.lexists(out), "hv344_new")
    else:
        saved = stage.locked(out, verify)
    source, stamps = _source(), _snapshot(root)
    audit, base = _historical(root)
    groups = {s: _split(root, s, audit, base) for s in fa.fr.SPLITS}
    raw = fa.encoded(
        dict(
            schema="nexa-hv344-span-v1",
            synthetic_only=True,
            production_authorized_by_report=False,
            retrospective=True,
            actions_measured=False,
            source=source,
            audit=AUDIT,
            reference=fa.si.REPORT,
            groups=groups,
        )
    )
    require(0 < len(raw) <= stage.LIMIT, "hv344_length")

    def check():
        require(
            os.path.samestat(node, stage.private(root, folder=True))
            and source == _source()
            and stamps == _snapshot(root)
            and (audit, base) == _historical(root),
            "hv344_changed",
        )

    pin = sha(raw)
    if verify is None:
        fa.publish(out, raw, check=check)
    else:
        check()
        require(saved == raw and pin == verify, "hv344_replay")
    require(stage.locked(out, pin) == raw, "hv344_check")
    return pin


def main(argv=None):
    parser = exp.Parser(description=__doc__, allow_abbrev=False)
    parser.add_argument("root", type=Path)
    parser.add_argument("--verify")
    try:
        args = parser.parse_args(argv)
        digest = run(args.root, args.verify)
    except (Exception, KeyboardInterrupt):
        # Synthetic input errors and library diagnostics stay off the CLI.
        print("HV344 failed", file=sys.stderr)
        return 2
    print(digest)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
