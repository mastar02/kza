"""FT113-I. Compare two semantic reports on an authenticated FT93-R replay.

Only synthetic BA1 and VD54. Keep the actual reader passes separate, including
disagreements invisible in aggregate counts. Never run a model or rewrite FT93.
"""

from pathlib import Path
import subprocess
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

    require(
        Path(prefix_semantics.__file__).resolve() == exp.LAB / "prefix_semantics.py",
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


# Use the fixed FT93 labels and the few additional FT113 counters. A raw
# single word or an identifier could also look like a valid technical key.
_FIELDS = {
    *replay.consensus._FAMILY,
    *replay.consensus._OUTCOMES,
    *replay.consensus._VETO,
    *"""a b all blocked_cut blocked_tail both changed complete_a complete_b
    continued control/changed cut eligible empty f02 families_2 families_3
    families_4 gained imperative ineligible literal lost multiple_literal
    objections off_literal ok open open_complete_a open_complete_b paired
    quiet readers recupera_inicio_sin_marca reference request request/changed
    rules scheduled semantic truncated typed unavailable unchanged uncut
    unknown unpublished variant vd54_literal vetoed""".split(),
}
for _splits in replay.consensus.prefix._SPLITS.values():
    for _split in _splits:
        _FIELDS.add("split/" + _split)
        _FIELDS.update(f"{_split}/{k}" for k in ("request", "control", "off_literal"))


def _counts(value, slots):
    if type(value) is dict:
        return all(
            type(k) is str and k in _FIELDS and _counts(v, slots)
            for k, v in value.items()
        )
    if type(value) is list:
        return all(type(i) is int and 0 <= i < slots for i in value)
    return type(value) is bool or (type(value) is int and value >= 0)


def _reports(metric, inputs, columns, parent, ft93, source):
    slots, runs, pcm = inputs
    header = dict(
        schema="nexa-synthetic-ft113-semantics-v1",
        **FLAGS,
        slots=len(slots),
        distinct_pcm=len(pcm),
        order_sha256=sha(encode(list(pcm))),
        families=replay.consensus._FAMILY,
    )
    files = {}
    for i, order in enumerate(replay.ORDERS):
        reads = {k: c[i] for k, c in columns.items()}
        report = metric.report(slots, runs, reads)
        require(
            type(report) is dict
            and report.keys() == header.keys() | {"groups", "positions"}
            and encode({k: report[k] for k in header}) == encode(header)
            and all(
                type(report[k]) is dict and report[k] and _counts(report[k], len(slots))
                for k in ("groups", "positions")
            ),
            "ft113_report",
        )
        for name, pair in columns.items():
            observed = pair[i]
            require(
                observed.keys() == pcm.keys()
                and sha(encode([(k, observed[k]) for k in pcm]))
                == parent["readers"][name][order + "_sha256"],
                "ft113_reads",
            )
        files[order + ".json"] = encode(report)
    different = files["forward.json"] != files["reverse.json"]
    require(parent["divergent"] or not different, "ft113_repeat")
    # The verified parent already carries the bank, geometry, order, reader
    # seals, divergent counts and the full set of restrictions.
    files["index.json"] = encode(
        dict(
            parent,
            schema="nexa-synthetic-ft113-v1",
            source=source,
            ft93_sha256=ft93,
            ft93_reports_differ=parent["reports_differ"],
            reports_differ=different,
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
    keys = list(inputs[-1])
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
    parent = store.record(prior["index.json"], "ft113_index")
    del prior
    require(stamps() == before, "ft113_history")
    files = _reports(metric, inputs, columns, parent, ft93, source)
    del inputs, columns
    require(
        list(replay.base._inventory(root, suite, geometry)[-1]) == keys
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
    except (*BAD, RuntimeError, ImportError):
        raise Invalid("ft113_input") from None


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
    except (Invalid, OSError, subprocess.SubprocessError):
        print("FT113-I invalid", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
