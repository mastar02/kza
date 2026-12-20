"""FT113-I. Compare two semantic reports on an authenticated FT93-R replay.

Only synthetic BA1 and VD54. Keep the actual reader passes separate, including
disagreements invisible in aggregate counts. This driver calls the local metric
and checks input consistency. It neither launches inference nor rewrites FT93.
Source checks assume a trusted Python environment, without sandboxing imports.
"""

from pathlib import Path
import sys

import experiment as exp
from experiment import Invalid, require
from hybrid_run import encode, sha
import prefix_replay as replay
import profile_stage as store
from voice_design_bank import _pin, _snapshot
from voice_design_capture import BAD

FT93 = "3de182c7aa43cf535c04abdea1e24839b09bb744"
FT93_SOURCE = "b4a9dc8fe08ba2a7cb8efc3b433d42fbe3f9e434516d87cb02f9e4f65b4f6851"
SLOTS = {"ba1": 1204, "vd54": 240}
FLAGS = dict(
    synthetic_only=True,
    production_authorized_by_report=False,
    independent_validation=False,
    physical_actions_measured=False,
    functional_success_measured=False,
)


def _metric():
    import prefix_semantics

    filename = getattr(prefix_semantics, "__file__", None)
    require(
        isinstance(filename, (str, Path))
        and Path(filename).resolve() == exp.LAB.resolve() / "prefix_semantics.py",
        "ft113_metric",
    )
    return prefix_semantics


def _source(metric):
    # Replay checks both producer trees. Replace only the revision of the
    # evaluator and require the entire original seven-reader source record.
    current = replay._sources(True)
    original = dict(current, git=FT93)
    require(sha(encode(original)) == FT93_SOURCE, "ft113_source")
    return dict(
        git=current["git"],
        driver=exp.digest(Path(__file__)),
        metric=exp.digest(Path(metric.__file__)),
        ft93=original,
    )


# Bind classes and keys, not just a union of possible technical words.
_FAMILIES = dict(replay.consensus._FAMILY)
_QUORUMS = ("families_2", "families_3", "families_4")
_SIDES = ("a", "b")
_MODES = ("literal", "semantic")
_LABELS = replay.consensus._OUTCOMES


def _stamp(inputs):
    """Transient content check. Keep neither references nor arrays in reports."""
    slots, runs, pcm = inputs

    def signature(x):
        return None if x is None else (x.shape, x.dtype.str, x.flags.writeable, sha(x))

    return (
        sha(encode([(case, signature(wave), marks) for case, wave, marks in slots])),
        tuple((arm, sha(encode(rows))) for arm, rows in runs.items()),
        tuple(pcm),
    )


def _keys(body, names):
    require(
        type(body) is dict
        and body.keys() == set(names)
        and all(type(k) is str for k in body),
        "ft113_report",
    )


def _positions(observed, original, n):
    """Only these leaves are ordered global positions. No text or slot IDs."""
    _keys(observed, _SIDES)
    result = {}
    for side, rules in observed.items():
        _keys(rules, _QUORUMS)
        result[side] = {}
        for key, panel in rules.items():
            _keys(panel, _MODES)
            require(panel["literal"] == original[side][key]["guarded"], "ft113_report")
            result[side][key] = {}
            for mode, labels in panel.items():
                _keys(labels, _LABELS)
                for ids in labels.values():
                    require(
                        type(ids) is list
                        and len(ids) <= n
                        and all(type(i) is int and 0 <= i < n for i in ids)
                        and ids == sorted(set(ids)),
                        "ft113_report",
                    )
                sets = {f: set(v) for f, v in labels.items()}
                require(
                    all(v <= sets["exposed"] for v in sets.values()), "ft113_report"
                )
                result[side][key][mode] = sets
    return result


def _paired(ids, left, right):
    def change(k):
        x, y = left[k] & ids, right[k] & ids
        return dict(gained=len(y - x), lost=len(x - y), both=len(x & y))

    return {k: change(k) for k in _LABELS}


def _rule(row, prior, ids, positions, key):
    # Reconcile every count and paired delta that is backed by positions.
    # The remaining objection reasons can overlap, so bind their budgets.
    _keys(row, (*_SIDES, "paired"))
    a, b = (positions[s][key] for s in _SIDES)
    require(
        encode(row["paired"]) == encode({m: _paired(ids, a[m], b[m]) for m in _MODES}),
        "ft113_report",
    )
    for side, panel in zip(_SIDES, (a, b), strict=True):
        cell = row[side]
        typed = prior[side]["typed"]
        objections = cell["objections"]
        _keys(objections, replay.consensus._VETO)
        veto, cut, tail = (cell[k] for k in ("vetoed", "blocked_cut", "blocked_tail"))
        require(
            all(type(c) is int and 0 <= c <= typed for c in (veto, cut, tail))
            and all(type(c) is int and 0 <= c <= veto for c in objections.values())
            and veto <= sum(objections.values()),
            "ft113_report",
        )
        counts = {
            m: {k: len(ids & v) for k, v in labels.items()}
            for m, labels in panel.items()
        }
        blocked = typed - veto - counts["semantic"]["exposed"]
        expected = dict(
            typed=typed,
            multiple_literal=prior[side]["multiple"],
            vetoed=veto,
            objections=objections,
            blocked_cut=cut,
            blocked_tail=tail,
            **counts,
            paired=_paired(ids, panel["literal"], panel["semantic"]),
        )
        require(
            type(cell) is dict
            and max(cut, tail) <= blocked <= cut + tail
            and encode(cell) == encode(expected),
            "ft113_report",
        )


def _checked(result, header, prior, cohorts):
    _keys(result, (*header, "groups", "positions"))
    require(encode({k: result[k] for k in header}) == encode(header), "ft113_report")
    positions = _positions(result["positions"], prior["positions"], header["slots"])
    _keys(result["groups"], cohorts)
    for name, ids in cohorts.items():
        group = result["groups"][name]
        previous = prior["groups"][name]
        _keys(group, previous)
        _keys(group["rules"], _QUORUMS)
        require(
            encode({k: v for k, v in group.items() if k != "rules"})
            == encode({k: v for k, v in previous.items() if k != "rules"}),
            "ft113_report",
        )
        for key, row in group["rules"].items():
            _rule(row, previous["rules"][key], ids, positions, key)


def _reports(metric, inputs, columns, prior, ft93, source, original):
    slots, runs, pcm = inputs
    parent = store.record(prior["index.json"], "ft113_index")
    header = dict(
        schema="nexa-synthetic-ft113-semantics-v1",
        **FLAGS,
        slots=len(slots),
        distinct_pcm=len(pcm),
        order_sha256=sha(encode(list(pcm))),
        families=dict(_FAMILIES),
    )
    require(
        type(parent) is dict
        and parent.keys()
        == set(FLAGS)
        | {
            "schema",
            "source",
            "bank",
            "geometry",
            "slots",
            "distinct_pcm",
            "order_sha256",
            "readers",
            "divergent",
            "reports_differ",
            "files",
        }
        and encode(parent) == prior["index.json"]
        and parent["schema"] == "nexa-synthetic-ft93r-v1"
        and all(parent[k] is v for k, v in FLAGS.items())
        and all(type(parent[k]) is bool for k in ("divergent", "reports_differ"))
        and parent["order_sha256"] == header["order_sha256"]
        and all(
            type(parent[k]) is int and parent[k] == header[k]
            for k in ("slots", "distinct_pcm")
        )
        and type(parent["readers"]) is dict
        and parent["readers"].keys() == columns.keys() == _FAMILIES.keys()
        and replay.ORDERS == ("forward", "reverse"),
        "ft113_parent",
    )
    eligible, proof = replay.base.words._views(slots, runs)
    cohorts = replay.consensus._groups(slots, runs, set(eligible), proof)

    def score(i, expected=None):
        order = replay.ORDERS[i]
        reads = {k: pair[i] for k, pair in columns.items()}
        try:
            result = metric.report(slots, runs, reads)
        except Invalid:
            raise
        except Exception:
            raise Invalid("ft113_metric_error") from None
        require(
            replay.consensus._FAMILY == _FAMILIES and _stamp(inputs) == original,
            "ft113_mutation",
        )
        require(
            reads.keys() == _FAMILIES.keys()
            and all(
                type(observed) is dict
                and observed.keys() == pcm.keys()
                and sha(encode([(k, observed[k]) for k in pcm]))
                == parent["readers"][name][order + "_sha256"]
                for name, observed in reads.items()
            ),
            "ft113_reads",
        )
        try:
            raw = encode(result)
            require(len(raw) <= store.LIMIT, "ft113_size")
            require(expected is None or raw == expected, "ft113_repeat")
            _checked(
                result,
                header,
                store.record(prior[order + ".json"], "ft113_prior"),
                cohorts,
            )
        except BAD:
            raise Invalid("ft113_report") from None
        return raw

    forward = score(0)
    reverse = score(1, None if parent["divergent"] else forward)
    if parent["divergent"]:
        # An actual reader difference cannot prove or excuse unstable scoring.
        score(1, reverse)
        score(0, forward)
    files = {"forward.json": forward, "reverse.json": reverse}
    files["index.json"] = encode(
        dict(
            parent,
            **FLAGS,
            schema="nexa-synthetic-ft113-v1",
            source=source,
            ft93_sha256=ft93,
            ft93_reports_differ=parent["reports_differ"],
            reports_differ=forward != reverse,
            files={k: sha(v) for k, v in files.items()},
        )
    )
    require(all(0 < len(v) <= store.LIMIT for v in files.values()), "ft113_size")
    return files


def _run(root, suite, geometry, ft93, readers, verify):
    require(type(suite) is str and suite in SLOTS, "ft113_bank")
    _pin(geometry)
    _pin(ft93)
    pins = replay._specs(readers)
    require(len(pins) == 7, "ft113_readers")
    store.private(root, folder=True)
    out = root / f"ft113-{suite}"
    if verify is None:
        require(not out.exists() and not out.is_symlink(), "ft113_exists")
    else:
        _pin(verify)
        output_stamp = _snapshot(out)
    history = root / f"ft93r-{suite}-7"
    folders = {k: root / f"{replay._kind(k)}-{suite}-{k}" for k in pins}

    def stamps():
        return [
            _snapshot(path)
            for path in (
                history,
                root / ("ft85r-" + suite),
                root / replay.base.bank.FOLDERS[suite],
                *folders.values(),
            )
        ]

    before = stamps()
    store.locked(history / "index.json", ft93)
    metric = _metric()
    source = _source(metric)
    inputs = replay.base._inventory(root, suite, geometry)
    original = _stamp(inputs)
    require(len(inputs[0]) == SLOTS[suite], "ft113_slots")
    columns, readers_info = {}, {}
    for name, folder in folders.items():
        columns[name], readers_info[name] = replay._reader(
            folder, pins[name], suite, geometry, name, inputs
        )
    prior = replay._outputs(
        inputs, columns, readers_info, suite, geometry, source["ft93"]
    )
    replay.vd._verify(history, ft93, prior)
    require(stamps() == before, "ft113_history")
    files = _reports(metric, inputs, columns, prior, ft93, source, original)
    del inputs, columns, prior
    require(
        _stamp(replay.base._inventory(root, suite, geometry)) == original
        and _source(metric) == source
        and stamps() == before,
        "ft113_drift",
    )
    if verify is None:
        store.store_new(root, out, files)
        verify = sha(files["index.json"])
        output_stamp = _snapshot(out)
    replay.vd._verify(out, verify, files)
    require(_snapshot(out) == output_stamp and stamps() == before, "ft113_changed")
    return verify


def run(
    root: Path, suite: str, geometry: str, ft93: str, readers: list[str], verify=None
):
    try:
        return _run(root, suite, geometry, ft93, readers, verify)
    except BAD:
        raise Invalid("ft113_input") from None
    except (RuntimeError, ImportError):
        raise Invalid("ft113_runtime") from None


def main(argv=None):
    p = exp.Parser(description=__doc__, allow_abbrev=False)
    p.add_argument("root", type=Path)
    p.add_argument("suite", choices=tuple(SLOTS))
    p.add_argument("geometry")
    p.add_argument("ft93")
    p.add_argument("readers", nargs="+", metavar="NAME=SHA")
    p.add_argument("--verify", action="append", default=[])
    a = p.parse_args(argv)
    try:
        require(len(a.verify) <= 1, "ft113_args")
        print(run(a.root, a.suite, a.geometry, a.ft93, a.readers, *a.verify))
    except Exception:
        # Paths and diagnostic details, including unexpected exceptions, must
        # stay off the CLI. Library callers retain the distinct reason codes.
        print("FT113-I invalid", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
