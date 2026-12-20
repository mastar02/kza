"""FT116-I. Bind a synthetic VD86 W-18 comparison to its original acquisition.

Pin raw files in af, bf, br, ar order. The four file seals are distinct even
when the two observations of one arm differ only in timing. A launcher declares
the executable. This offline check cannot identify the process that ran it.
"""

from collections import Counter
import os
from pathlib import Path
import sys

from boundary_audit import read
import experiment as exp
from experiment import Invalid, require
import fresh_measure as fresh
from hybrid_run import encode, sha
import measure
import onset_evidence as onset
import prefix_measure as prefix
import profile_stage as store
import voice_design_bank as bank


BASELINE = "8b334090ebe3013c21c1159dfb98b653c3f842610af4d6c8bc372d6100e0a6b1"
BUILDS_SHA = "311db168ae0195343c744b8d81fef6a2050147abc853abf6eda361bd1f55c1af"
FOLDER = "ft116-abba"
OUT = "ft116-vd86"
RUNS = ("af", "bf", "br", "ar")
FLAGS = dict(
    synthetic_only=True,
    binary_identity_verified=False,
    production_authorized_by_report=False,
    functional_success_measured=False,
    independent_validation=False,
    physical_actions_measured=False,
)


def _metric():
    import fresh_prefix

    origin = getattr(fresh_prefix, "__file__", None)
    require(
        type(origin) is str and Path(origin).resolve() == exp.LAB / "fresh_prefix.py",
        "ft116_metric",
    )
    return fresh_prefix


def _source(metric):
    # The authenticated VD86 receipt and adapter already bind their own
    # acquisition and scoring dependencies. Add the new comparison here.
    # Source identity is by content. Unlike acquired inputs it is not tied
    # to an inode and does not attest to code already loaded in the process.
    return dict(
        fresh_prefix_run=exp.digest(Path(__file__)),
        fresh_prefix=exp.digest(Path(metric.__file__)),
        **{
            k: exp.digest(exp.LAB / (k + ".py"))
            for k in (
                "prefix_measure",
                "prefix_geometry",
                "signal_views",
                "onset_evidence",
                "voice_design_bank",
                "voice_design_adapter",
                "fresh_acoustic",
            )
        },
    )


def _schedule(pins):
    require(type(pins) in (tuple, list) and len(pins) == len(RUNS), "ft116_pins")
    seals = dict(zip(RUNS, map(bank._pin, pins), strict=True))
    require(len(set(seals.values())) == len(RUNS), "ft116_duplicate")
    return seals


def _snapshot(root, state, native, metric):
    folder = root / FOLDER
    inventory = bank._snapshot(folder)
    require(
        inventory[1].keys() == {"builds", *(k + ".jsonl" for k in RUNS)}
        and store.locked(folder / "builds", BUILDS_SHA) == prefix.BUILDS,
        "ft116_inventory",
    )
    return inventory, fresh._snapshot(root, state, native), _source(metric)


def _keys(rows):
    return measure.capture_keys({r["id"]: r for r in rows if r is not None})


# Numeric group labels are fixed as well. A free-form key could reveal
# an identifier even if every counter below it were an integer.
_FIELDS = frozenset(
    """1 2 3 a active added_frames added_samples b both changed
    changed_cut complete covered_samples cut disjoint early_end first_command
    first_multi_rate gained late lost lost_end_samples lost_start_samples marked
    marked_samples multiple neither nonquiet onset onset_covered outside_marks_samples
    published readable restored_samples restored_slots scheduled unavailable unpublished""".split()
)


def _counts(value):
    if type(value) is dict:
        return bool(value) and all(
            type(k) is str and k in _FIELDS and _counts(v) for k, v in value.items()
        )
    return type(value) is int and value >= 0


def _check(metric, slots, baseline, original, seals, runs, report):
    # Keep the native VD86 tuple order, including every synthesis gap.
    known = original["result"]
    readable = known["readable"]
    expected = known["captures"]["forward"]
    reference = {k: expected[k] for k in ("asr_input_sha256", "capture_content_sha256")}
    require(
        type(runs) is dict
        and tuple(runs) == RUNS
        and type(baseline) is list
        and len(baseline) == len(slots)
        and all(
            (a is None) == (pcm is None)
            for a, (_, _, pcm) in zip(baseline, slots, strict=True)
        )
        and 0 < readable == sum(x is not None for x in baseline)
        and _keys(baseline) == reference,
        "ft116_reference",
    )
    captures = {}
    for k in RUNS:
        rows = runs[k]
        require(
            type(rows) is list
            and len(rows) == len(slots)
            and all(
                a is b is None
                or (
                    type(a) is type(b) is dict
                    and (a["id"], a["sha256"]) == (b.get("id"), b.get("sha256"))
                )
                for a, b in zip(baseline, rows, strict=True)
            ),
            "ft116_positions",
        )
        captures[k] = dict(sha256=seals[k], **_keys(rows))
    header = dict(
        schema="nexa-synthetic-ft116g-v1",
        **FLAGS,
        slots=len(slots),
        readable=readable,
        matrix_sha256=known["matrix_sha256"],
        repeats_match=True,
        baseline_match=True,
        captures=captures,
        baseline_keys=reference,
        ignored_for_content=list(prefix.capture.TIMER_FIELDS),
    )
    require(
        type(report) is dict
        and report.keys() == header.keys() | {"groups", "changed_slots"}
        and encode({k: report[k] for k in header}) == encode(header)
        and all(captures[k][f] == reference[f] for k in ("af", "ar") for f in reference)
        and all(captures["bf"][f] == captures["br"][f] for f in reference),
        "ft116_receipt",
    )
    changed, groups = report["changed_slots"], report["groups"]
    # Derive the edit list independently from the first starts. The scorer
    # has already compared both orders and every remaining event field.
    edits = {}
    scheduled, present = Counter(), Counter()
    published, extensions = Counter(), Counter()
    for i, (case, marks, pcm) in enumerate(slots):
        if pcm is not None:
            a, b = runs["af"][i]["clips"], runs["bf"][i]["clips"]
            require(len(a) == len(b), "ft116_positions")
            if a and a[0]["start"] != b[0]["start"]:
                edits[i] = a[0]["start"] - b[0]["start"]
        for group in metric._groups(case, marks):
            scheduled[group] += 1
            present[group] += int(pcm is not None)
            published[group] += int(pcm is not None and bool(baseline[i]["clips"]))
            extensions[group] += int(i in edits)
    require(
        type(changed) is list
        and all(
            type(i) is int and 0 <= i < len(slots) and baseline[i] is not None
            for i in changed
        )
        and changed == list(edits)
        and all((captures["bf"][f] != reference[f]) == bool(edits) for f in reference)
        and type(groups) is dict
        and groups.keys() == scheduled.keys()
        and all(
            type(cell) is dict
            and _counts(cell)
            and cell.get("scheduled") == scheduled[group]
            and cell.get("readable") == present[group]
            and cell.get("unavailable") == scheduled[group] - present[group]
            and cell.get("published") == published[group]
            and cell.get("unpublished") == present[group] - published[group]
            and cell.get("changed") == extensions[group]
            for group, cell in groups.items()
        )
        and groups == metric._aggregate(slots, runs, edits),
        "ft116_groups",
    )


def _run(root, baseline, pins, verify, publish):
    require(
        isinstance(root, Path) and bank._pin(baseline) == BASELINE, "ft116_baseline"
    )
    seals = _schedule(pins)
    state = store.private(root, folder=True)
    out = root / OUT
    if verify is not None:
        prior = onset._sealed(out, bank._pin(verify))
    elif publish:
        require(not os.path.lexists(out), "ft116_exists")
    folder, stamp, raw, inputs = onset._input(root, "vd86", baseline)
    native = fresh._inputs(inputs)["native"]
    metric = _metric()

    def snapshot():
        return _snapshot(root, state, native, metric), onset._sealed(folder, baseline)

    before = _snapshot(root, state, native, metric)
    slots, events, original = fresh._read(root, inputs)
    require(
        encode(original) == raw and len(slots) == len(events) == 1536,
        "ft116_rebuild",
    )
    streams = []
    for name, seal in seals.items():
        path = root / FOLDER / (name + ".jsonl")
        store.private(path)
        body = read(path, fresh.LIMIT)
        require(sha(body) == seal, "ft116_stream")
        streams.append(body)
    runs, result = metric.validated(slots, events, *streams)
    del streams, body
    _check(metric, slots, events, original, seals, runs, result)
    summary = dict(
        schema="nexa-synthetic-ft116-v1",
        **FLAGS,
        baseline=baseline,
        streams=seals,
        builds_sha256=BUILDS_SHA,
        executable_declared_by_launcher=dict(
            revision=prefix.TARGET, sha256=prefix.BINARY
        ),
        source=before[-1],
        result=result,
    )
    encoded = encode(summary)
    require(len(encoded) < store.LIMIT, "ft116_size")
    require(snapshot() == (before, (stamp, raw)), "ft116_changed")
    if verify is None and publish:
        store.store_new(root, out, {onset.SUMMARY: encoded})
        verify = sha(encoded)
        prior = onset._sealed(out, verify)
    if verify is not None:
        require(
            prior[1] == encoded
            and onset._sealed(out, verify) == prior
            and snapshot() == (before, (stamp, raw))
            and bank._snapshot(out) == prior[0],
            "ft116_report",
        )
    return slots, events, runs, summary


def verified(root: Path, baseline, pins, verify=None):
    """Return native (case, marks, PCM) slots, baseline events, runs and summary.

    Read-only. An optional pin also requires the existing result to match.
    """
    try:
        return _run(root, baseline, pins, verify, False)
    except (*prefix.capture.BAD, ImportError, RuntimeError):
        raise Invalid("ft116_input") from None


def evaluate(root: Path, baseline, pins, verify=None):
    try:
        return sha(encode(_run(root, baseline, pins, verify, True)[3]))
    except (*prefix.capture.BAD, ImportError, RuntimeError):
        raise Invalid("ft116_input") from None


def main(argv=None):
    p = exp.Parser(description=__doc__, allow_abbrev=False)
    p.add_argument("root", type=Path)
    p.add_argument("baseline")
    p.add_argument("pins", nargs=4, metavar="SHA")
    p.add_argument("--verify", action="append", default=[])
    a = p.parse_args(argv)
    try:
        require(len(a.verify) <= 1, "ft116_args")
        print(evaluate(a.root, a.baseline, a.pins, *a.verify))
    except (Invalid, OSError):
        print("FT116-I invalid", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
