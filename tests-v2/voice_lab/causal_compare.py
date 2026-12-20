"""FT57-E. Compare two independent FT56-C receipts on the same first segment.

Run without engines or a socket. Retain the order of the readers and verify
the full FT56 inventory from the original scored frames. Every (0, 160 ms)
left/right combination is reported, without choosing one on the test set.
An ASR disagreement between runs stays visible in both directions.
With --loss, FT57-N also binds the safety metric and reports missing cues.
"""

from itertools import product
from pathlib import Path
import sys

import causal_inputs as basis
import causal_pair as pair
import causal_reads as reads
import causal_safety as safety
import experiment as exp
from experiment import Invalid, require
from hybrid_run import encode, sha
import profile_stage as stage
from voice_design_capture import BAD
from voice_design_cross import CONTEXT
import voice_design_pass as vd


PRODUCER = "3101c24cb0ca2d396d47f7a45d6c02cf9a16094d"
INVENTORY = "9908780ef5535ed6791649f493ce72c5b9ce37dd634156e00574f423ba412f39"
SOURCE = "ddad2e2240e40f2b0aed8dfd57ab50b4f2eee879d9592f4dd4859d811b54e35b"


def _source():
    # Reconstruct only this historical producer. The actual evaluator's
    # identity remains separate. All bound software must still match.
    source = reads._source()
    base = source["basis"]["base"]
    evaluator = dict(
        git=base["git"],
        metric=exp.digest(Path(pair.__file__)),
        runner=exp.digest(Path(__file__)),
    )
    original = dict(source, basis=dict(source["basis"], base=dict(base, git=PRODUCER)))
    require(sha(encode(original)) == SOURCE, "ft57e_source")
    return original, evaluator


def _receipt(path, pin):
    stage.private(path, folder=True)
    index = stage.record(stage.locked(path / "index.json", pin), "ft57e_index")

    def load(name):
        digest = index["files"][name]
        require(type(digest) is str and vd.PINS.fullmatch(digest), "ft57e_file")
        return stage.record(stage.locked(path / name, digest), "ft57e_data")

    return index, load


def _inventory(root, source):
    folder = root / basis.FOLDER
    index, get = _receipt(folder, INVENTORY)
    require(encode(index["source"]) == encode(source["basis"]), "ft57e_basis")
    inventory = basis._load(root)
    scores = get("scores.json")["scores"]
    pcm, columns = basis.views(inventory, scores)
    files = basis._files(inventory, scores, columns, pcm, source["basis"])
    vd._verify(folder, INVENTORY, files)
    return inventory, pcm, columns


def _passes(root, source, data, spec):
    name, pin = spec
    folder = root / ("ft56c-" + name)
    index, get = _receipt(folder, pin)
    context = index["engine"]
    require(
        index["inventory"] == INVENTORY
        and index["name"] == name
        and encode(index["source"]) == encode(source)
        and sha(encode(context)) == CONTEXT[name],
        "ft57e_reader_source",
    )
    measured = get("passes.json")
    # Rebuild all six condition reports, for both orders, before use.
    files = reads._outputs(INVENTORY, name, source, context, *data, measured)
    vd._verify(folder, pin, files)
    results = [{r["key"]: r["read"] for r in run} for run in measured["passes"]]
    return results, index["summary"]["divergent"]


def _spec(value):
    require(type(value) is str, "ft57e_receipt")
    name, _, pin = value.partition("=")
    require(
        name in CONTEXT and name in vd.MODELS and vd.PINS.fullmatch(pin), "ft57e_spec"
    )
    return name, pin


def run(root, left, right, *, loss=False):
    require(type(loss) is bool, "ft57n_option")
    a, b = _spec(left), _spec(right)
    require(a[0] != b[0] and a[1] != b[1], "ft57e_duplicate")
    stage.private(root, folder=True)

    def source_files():
        base, evaluator = _source()
        if loss:
            evaluator = dict(evaluator, safety=exp.digest(Path(safety.__file__)))
        return base, evaluator

    source, consumer = source_files()
    data = _inventory(root, source)
    (lr, ld), (rr, rd) = (_passes(root, source, data, item) for item in (a, b))
    inv, _, columns = data

    def series(index):
        evaluate = safety.report if loss else pair.report
        return [
            evaluate(
                inv.slots,
                columns,
                view,
                a[0],
                lr[index],
                b[0],
                rr[index],
                left_160=first,
                right_160=second,
            )
            for view, first, second in product(
                ("native", "pause"), (False, True), (False, True)
            )
        ]

    forward = series(0)
    reverse = series(1)
    if not ld and not rd:
        require(encode(forward) == encode(reverse), "ft57e_repeat")
    require(source_files() == (source, consumer), "ft57e_drift")
    return dict(
        schema="nexa-synthetic-ft57n-pair-v1" if loss else "nexa-synthetic-ft57e-v1",
        synthetic_only=True,
        production_authorized_by_report=False,
        physical_actions_measured=False,
        independent_validation=False,
        inventory=INVENTORY,
        source_sha256=SOURCE,
        evaluator=consumer,
        receipts=dict([a, b]),
        divergent={a[0]: ld, b[0]: rd},
        forward=forward,
        reverse=reverse,
    )


def main(argv=None):
    p = exp.Parser(description=__doc__, allow_abbrev=False)
    p.add_argument("root", type=Path)
    p.add_argument("--left", required=True)
    p.add_argument("--right", required=True)
    p.add_argument("--loss", action="store_true")
    args = p.parse_args(argv)
    try:
        line = encode(run(args.root, args.left, args.right, loss=args.loss))
    except (Invalid, OSError, *BAD):
        print('{"error":"ft57e_invalid"}', file=sys.stderr)
        return 2
    sys.stdout.buffer.write(line)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
