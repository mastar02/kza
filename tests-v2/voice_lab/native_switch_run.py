"""WT277. Reproduce paired native proposals without loading a model.

Use the WT102 checkout and offline environment from CT2_RESCUE.md. The
only external executable is the pinned FT58 synthetic router. The output
has neither audio nor hypotheses and cannot be used to perform an action.
"""

import logging
import os
from pathlib import Path
import sys

import cross_reader_run as cr
from experiment import Invalid, require
from hybrid_run import encode, sha
import native_reviewers as peers
import native_switch as rules
import native_switch_score as score

cs = cr.cs
PLAN = "7fe2516c3462f07873f3af9a62c6d61f317c9b97e4b25a5abab7c5c9cb3567f6"
FT59 = {
    "ctces": "bdac346b12a52e36b4fadf37f5e951d1de477d334f5e9e46f8d3047950e2e30e",
    "rnnte": "d5cc0f2a4a17aa86f94bfce6026ae07f76c658bd75a340d4f2ef536267dc0736",
    "nano": "5e2e16df56d444b4fc84c17207a5a06245779eefe5741a894049254dc4c61c95",
    "cohere": "ccf03b3853cb7aeaf92017b81b771819011fcc4038a81da9987621881b57fe04",
    "q17": "4e93f5f04a042b87325f6eb7d460c50bd76ff02147d84180cc38007815c81a71",
}
SIZES = {"vd54": 240, "ba1": 1204}


def _source(root, binary):
    identity = cr._source(root, binary)
    here = Path(cs.__file__).parent
    plan = here / "NATIVE_SWITCH.md"
    local = (peers, rules, score, cr, cr.score)
    require(
        Path(__file__) == here / "native_switch_run.py"
        and Path(__file__).resolve(strict=True) == Path(__file__)
        and plan == plan.resolve(strict=True)
        and cs.exp.digest(plan) == PLAN
        and all(
            Path(module.__file__) == folder / (module.__name__ + ".py")
            and Path(module.__file__) == Path(module.__file__).resolve(strict=True)
            for modules, folder in (
                (local, here),
                ((peers.replay, peers.vd, peers.ct2_reads), cs.exp.LAB),
            )
            for module in modules
        )
        and score.cs is cs.scoring
        and score.rules is rules
        and score.cross is cr.score
        and score.decisions is rules.decisions
        and rules.router is cr.score.router
        and rules.typed is cs.scoring.typed
        and peers.ct2_outcome is cs.prior.observer
        and score.READERS == cr.REVIEWERS
        and set(peers.REVIEWERS) == set(score.READERS) == FT59.keys()
        and len(set(FT59.values())) == len(score.READERS)
        and cr.WT102
        == "33755bc7517d026ed1077874c07d056311bb25fab6fb754aa542ce59bf3b8bae",
        "wt277_sources",
    )
    state, source = identity[0]
    paths = [Path(m.__file__) for m in local] + [Path(__file__)]
    hashes = {p.name: cs.exp.digest(p) for p in paths}
    return ((state, dict(source, wt277=hashes)), *identity[1:])


def _primary(root, binary, suite, pin):
    # Unlike CR187, retain the original overlap object for the WLA2 strata.
    folder = root / ("wt102-comparison-" + suite)
    original = cs.ft97._sealed(folder, pin)
    row = cs.store.record(original[1], "wt277_json")
    pins = cs._inputs(row, suite)
    args = (suite, cs.BASELINES[suite], cs.EXPORTED)
    require(
        cs.prior.run(root, binary, *args, list(pins.values()), verify=pin) == pin,
        "wt277_prior",
    )
    scope, columns, data = cs.reader.inventory(root, *args)
    require(
        all(encode(row[k]) == encode(v) for k, v in {**scope[1], **columns}.items()),
        "wt277_header",
    )
    stamps, tapes, telemetry = cs.prior._tapes(root, scope[1], columns, data[1], pins)
    proof = cs.prior._proof(tapes, telemetry, pins)
    receipts = cs.prior.link.inspect(root, binary, cs.BINARY, data[1], tapes)
    require(
        row["receipts"] == sha(encode(receipts))
        and row["distinct_texts"] == len(receipts)
        and encode(row["telemetry"]) == encode(telemetry),
        "wt277_primary",
    )

    def confirm():
        require(
            row["receipts"] == sha(encode(receipts))
            and proof == cs.prior._proof(tapes, telemetry, pins)
            and columns == cs.reader._columns(suite, *data)
            and scope == cs.reader._scope(root, *args)
            and original == cs.ft97._sealed(folder, pin)
            and all(
                cs.ft97._sealed(cs.reader.destination(root, suite, o, a), key)[0]
                == stamp
                for ((o, a), key), stamp in zip(pins.items(), stamps, strict=True)
            ),
            "wt277_drift",
        )

    return (
        data,
        tapes,
        receipts,
        dict(comparison=pin, inputs=row["inputs"], receipts=row["receipts"], **columns),
        confirm,
    )


def _vd54(root, binary, identity, data, receipts):
    full, alternate, review = cr._review(root, binary, identity, *data)
    cr.score._validate(data[1], full, alternate, receipts)
    keys = {r["native"]["key"] for r in data[2] if r["native"]}
    readings = {
        n: tuple({k: v for k, v in col.items() if k in keys} for col in pair)
        for n, pair in full.items()
    }
    selected = (
        {k: alternate[k] for k in cr.score.router._texts(readings)} if keys else {}
    )

    def confirm():
        cr.alt._recheck(root, identity[1][0], identity[2])
        require(
            review["readings"] == sha(encode(full))
            and review["proposals"] == sha(encode(alternate)),
            "wt277_ft56",
        )

    return readings, selected, review, confirm


def _ba1(root, binary, data):
    readings, review = peers.load(root, *data, dict(FT59))
    # Bind exact bytes, including empty strings. Truncated text is unusable.
    before = sha(encode((readings, review)))
    visible = score.present(readings)
    alternate = (
        cr.score.router.inspect(root, binary, cs.BINARY, visible) if visible else {}
    )

    def confirm():
        require(
            before
            == sha(encode((readings, review)))
            == sha(encode(peers.load(root, *data, dict(FT59)))),
            "wt277_ft59",
        )

    return readings, alternate, review, confirm


def _replay(root, binary, suite, comparison):
    identity = _source(root, binary)
    data, tapes, receipts, primary, confirm = _primary(root, binary, suite, comparison)
    readings, alternate, review, check = (
        _vd54(root, binary, identity, data[:3], receipts)
        if suite == "vd54"
        else _ba1(root, binary, data[:3])
    )
    if suite == "ba1":
        require(
            review.get("synthetic_only") is True
            and review.get("production_authorized_by_report") is False
            and review.get("independent_validation") is False
            and review.get("pins") == FT59,
            "wt277_review",
        )
    proof = dict(
        readings=sha(encode(readings)),
        receipts=sha(encode(alternate)),
        texts=len(alternate),
    )
    panel = score.report(
        suite, *data[:3], tapes, receipts, data[3], readings, alternate
    )
    require(
        type(panel) is dict
        and panel.get("schema") == "nexa-synthetic-wt277-v1"
        and panel.get("suite") == suite
        and panel.get("slots") == primary["slots"] == SIZES[suite]
        and panel.get("room_scored") is (suite == "ba1")
        and type(panel.get("reviews")) is dict
        and panel["reviews"].keys() == set(cr.REVIEWERS)
        and score.FLAGS.get("production_authorized_by_report") is False
        and score.FLAGS.get("physical_actions_measured") is False
        and score.FLAGS.get("synthetic_only") is True
        and all(panel.get(k) is v for k, v in score.FLAGS.items())
        and panel.get("production_authorized_by_report") is False
        and panel.get("physical_actions_measured") is False
        and panel.get("synthetic_only") is True,
        "wt277_panel",
    )
    check()
    confirm()
    require(
        identity == _source(root, binary)
        and proof["readings"] == sha(encode(readings))
        and proof["receipts"] == sha(encode(alternate)),
        "wt277_changed",
    )
    return encode(
        dict(
            schema="nexa-synthetic-wt277-comparison-v1",
            suite=suite,
            **score.FLAGS,
            room_scored=suite == "ba1",
            plan=PLAN,
            source=identity[0][1],
            baseline=cs.BASELINES[suite],
            exported=cs.EXPORTED,
            primary=primary,
            review=review,
            native=proof,
            panel=panel,
        )
    )


def _run(root: Path, binary: Path, suite, comparison, verify=None):
    cs.store.private(root, folder=True)
    require(
        type(suite) is str
        and suite in SIZES
        and (suite != "vd54" or comparison == cr.WT102),
        "wt277_scope",
    )
    cs.reader.bank._pin(comparison)
    folder = root / ("wt277-native-" + suite)
    if verify is None:
        require(not os.path.lexists(folder), "wt277_exists")
    else:
        existing = cs.ft97._sealed(folder, cs.reader.bank._pin(verify))
    raw = _replay(root, binary, suite, comparison)
    require(len(raw) < cs.store.LIMIT, "wt277_limit")
    pin = sha(raw)
    if verify is None:
        cs.store.store_new(root, folder, {cs.ft97.SUMMARY: raw})
    else:
        require(
            verify == pin and existing == cs.ft97._sealed(folder, pin), "wt277_verify"
        )
    require(cs.ft97._sealed(folder, pin)[1] == raw, "wt277_saved")
    return pin


def run(root: Path, binary: Path, suite, comparison, verify=None):
    """Only expose fixed status codes at the public Python boundary."""
    try:
        return _run(root, binary, suite, comparison, verify)
    except Invalid as exc:
        # Only caller-facing statuses, never a nested parser message.
        allowed = (
            "wt277_scope",
            "wt277_exists",
            "wt277_verify",
            "wt277_saved",
            "wt277_limit",
            "wt277_ft59",
            "wt277_drift",
        )
        code = next((s for s in allowed if exc.args == (s,)), "wt277_invalid")
    except Exception:
        code = "wt277_invalid"
    finally:
        del root, binary, suite, comparison, verify
    error = Invalid(code)
    try:
        raise error from None
    finally:
        error.__context__ = None
        del error


def main(argv=None):
    mask = os.umask(0o077)
    level = logging.root.manager.disable
    logging.disable(logging.CRITICAL)
    try:
        p = cs.exp.Parser(description=__doc__, allow_abbrev=False)
        p.add_argument("root", type=Path)
        p.add_argument("binary", type=Path)
        p.add_argument("suite", choices=tuple(SIZES))
        p.add_argument("comparison")
        p.add_argument("--verify", action="append")
        args = p.parse_args(argv)
        [args.verify] = args.verify or [None]
        print(run(**vars(args)))
        return 0
    except KeyboardInterrupt:
        return 130
    except Exception:
        print("wt277_invalid", file=sys.stderr)
        return 1
    finally:
        os.umask(mask)
        logging.disable(level)


if __name__ == "__main__":
    sys.exit(main())
