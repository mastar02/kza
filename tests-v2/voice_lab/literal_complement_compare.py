"""WN15-Q. Compare two authenticated orders of one synthetic bank, offline."""

import os
from pathlib import Path
import re
import signal
import sys

import experiment as exp
from experiment import require
from hybrid_run import encode, sha
import profile_stage as store

PLAN = dict(
    git="9e20afe72c5c1b66d1df73ef7ea44fab807341a5",
    sha256="2e2c82f6b14f79b5e2e3c14ce127108eb8cbfb11ebfaa46d5890e30b24df0366",
)
SCHEMA = "nexa-synthetic-wn15-compare-v1"
ORDERS = ("forward", "reverse")
ARMS = {"ba15": ("current", "observe", "veto"), "fj1": ("solo",)}
SIZES = {2: 142, 3: 222, 16: 1204}
_TIMING = (
    "semantic_sha256",
    "counts",
    "cold_ns",
    "cold_cpu_ns",
    "cold_includes_preparation",
    "total",
    "warm",
    "warm_cpu_ms",
    "process",
)


def _pin(value):
    return type(value) is str and re.fullmatch("[a-f0-9]{64}", value) is not None


def _source(adapter):
    # BA15 must import experiment from its old producer, not the comparison WT.
    import literal_complement as contract
    import literal_complement_score as score

    here = Path(__file__).resolve().parent

    def git(*args):
        return exp.version(["git", "-C", str(here.parents[1]), *args])

    head = git("rev-parse", "--verify", "HEAD")
    files = [Path(__file__), *(Path(m.__file__) for m in (adapter, contract, score))]
    plan = here / "LITERAL_COMPLEMENT.md"
    require(
        re.fullmatch("[a-f0-9]{40}", head)
        and not git("status", "--porcelain", "--untracked-files=all")
        and all(p.parent == here and p.is_file() and not p.is_symlink() for p in files)
        and not plan.is_symlink()
        and exp.digest(plan) == PLAN["sha256"],
        "wn15q_source",
    )
    return dict(git=head, files={p.name: exp.digest(p) for p in files})


def _fj_order(waves, vs):
    import literal_complement_score as score

    picks = [None if w.slot is None else vs[w.slot] for w in waves]
    return dict(
        score=score.summarize("fj1", waves, picks),
        observations_sha256=sha(
            encode(
                [
                    [w.index, w.status, w.cut, w.samples, w.pcm_sha256, w.first]
                    for w in waves
                ]
            )
        ),
        votes_sha256=sha(
            encode([[w.index, v] for w, v in zip(waves, picks, strict=True)])
        ),
    )


def _fj1(f, root, blocks, pins):
    require(f.reader.store is store, "wn15q_store")
    bank, source = f.load(root, blocks)
    reader = f.reader
    votes = reader.verified(root, bank, pins, producer=f.READER)
    passes = {
        order: {"solo": _fj_order(waves, vs)}
        for order, waves, vs in zip(
            ORDERS, (bank.forward, bank.reverse), votes, strict=True
        )
    }
    f.recheck(root, blocks, bank, source)
    timings = {}
    for n, (order, pin, vs) in enumerate(zip(ORDERS, pins, votes, strict=True), 1):
        # verified reconstructed these exact bytes, including all timing fields.
        raw = store.locked(reader._path(root, bank, n), pin)
        row = store.record(raw, "wn15q_review")
        require(
            row["semantic_sha256"]
            == sha(
                encode([[*slot, v] for slot, v in zip(bank.slots, vs, strict=True)])
            ),
            "wn15q_alignment",
        )
        timings[order] = {key: row[key] for key in _TIMING}
        timings[order]["budgets_ms"] = row["identity"]["budgets_ms"]
    origin = dict(
        bank=bank.seal,
        blocks=[b.split("=")[1] for b in blocks],
        reviews=pins,
        inputs_source=source,
        reader_source=f.READER,
        acquisition_git=f.inputs.lp5.PRODUCER,
    )
    changed = sum(a != b for a, b in zip(*votes, strict=True))
    return dict(inputs=origin, passes=passes, timings=timings, changed_slots=changed)


def _ba15(ba, root):
    require(ba.previous.stage is store, "wn15q_store")
    passes = ba.verified(root)
    origin = dict(
        prior=ba.VERIFY,
        reviews=ba.REVIEWS,
        analysis_git="80e82b51e0aae8a2e4d43b0cc3c6f6440495cdca",
        reader_git=ba.previous.PRODUCER,
    )
    return dict(inputs=origin, passes=passes)


def _compare(bench, n, data):
    passes = data["passes"]
    arms = ARMS[bench]
    require(
        passes.keys() == set(ORDERS)
        and all(p.keys() == set(arms) for p in passes.values()),
        "wn15q_grid",
    )
    blocked = set()
    if bench == "fj1":
        if n != 1204:
            blocked.add("partial_inventory")
        if data["changed_slots"]:
            blocked.add("slot_order")
    comparisons = {}
    for arm in arms:
        pair = [passes[order][arm] for order in ORDERS]
        for item in pair:
            s = item["score"]
            require(
                item.keys() == {"observations_sha256", "votes_sha256", "score"}
                and _pin(item["observations_sha256"])
                and _pin(item["votes_sha256"])
                and _pin(s["decisions_sha256"])
                and s["bench"] == bench
                and s["waves"] == s["all"]["n"] == n
                and s["synthetic_only"] is True
                and s["production_authorized_by_report"] is False
                and s["primary"] == "anchored"
                and s["discard"] is bool(s["blockers"]),
                "wn15q_cell",
            )
        a, b = pair
        same = dict(
            observations=a["observations_sha256"] == b["observations_sha256"],
            votes=a["votes_sha256"] == b["votes_sha256"],
            decisions=a["score"]["decisions_sha256"] == b["score"]["decisions_sha256"],
            score=encode(a["score"]) == encode(b["score"]),
        )
        reasons = {name + "_order" for name, ok in same.items() if not ok}
        for item in pair:
            reasons.update(item["score"]["blockers"])
        comparisons[arm] = dict(same=same, blockers=sorted(reasons))
        blocked.update(reasons)
    return dict(
        comparisons=comparisons, blockers=sorted(blocked), discard=bool(blocked)
    )


def discard(ba15=None, fj1=None):
    """Global veto over two separately verified reports, never an authorization."""
    for bench, n, result in (("ba15", 1152, ba15), ("fj1", 1204, fj1)):
        if (
            type(result) is not dict
            or result.get("schema") != SCHEMA
            or result.get("plan") != PLAN
            or result.get("bench") != bench
            or result.get("waves") != n
            or result.get("primary") != "anchored"
            or result.get("synthetic_only") is not True
            or result.get("production_authorized_by_report") is not False
            or result.get("discard") is not False
            or result.get("blockers") != []
        ):
            return True
        try:
            revision = result["source"]["git"]
            checks = _compare(bench, n, result)
            if (
                not re.fullmatch("[a-f0-9]{40}", revision)
                or checks["discard"]
                or checks["comparisons"] != result["comparisons"]
            ):
                return True
        except (exp.Invalid, KeyError, TypeError, ValueError, AttributeError):
            return True
    return ba15["source"]["git"] != fj1["source"]["git"]


def evaluate(root: Path, *, ba15=False, blocks=None, reviews=None, verify=None):
    """Rebuild the report from pinned inputs. Verification never creates a file."""
    require(type(ba15) is bool and (verify is None or _pin(verify)), "wn15q_mode")
    if ba15:
        require(blocks is reviews is None, "wn15q_exclusive")
        import literal_complement_ba as adapter

        bench, n, filename = "ba15", 1152, "wn15-ba15.json"
    else:
        require(
            type(blocks) is list
            and len(blocks) in SIZES
            and type(reviews) in (list, tuple)
            and len(reviews) == 2
            and all(map(_pin, reviews))
            and reviews[0] != reviews[1],
            "wn15q_fj1",
        )
        import literal_complement_collect as adapter

        bench, n = "fj1", SIZES[len(blocks)]
        filename = f"wn15-fj1-{n}.json"
    folder = store.private(root, folder=True)
    path = root / filename
    if verify is None:
        require(not os.path.lexists(path), "wn15q_new")
    else:
        store.locked(path, verify)
    source = _source(adapter)
    data = _ba15(adapter, root) if ba15 else _fj1(adapter, root, blocks, reviews)
    raw = encode(
        dict(
            schema=SCHEMA,
            synthetic_only=True,
            production_authorized_by_report=False,
            independent_validation=False,
            physical_actions_measured=False,
            primary="anchored",
            plan=PLAN,
            source=source,
            bench=bench,
            waves=n,
            **data,
            **_compare(bench, n, data),
        )
    )
    require(
        len(raw) <= store.LIMIT
        and source == _source(adapter)
        and os.path.samestat(folder, store.private(root, folder=True)),
        "wn15q_changed",
    )
    pin = sha(raw)
    if verify is None:
        store.publish(path, raw)
    else:
        require(verify == pin, "wn15q_drift")
    require(store.locked(path, pin) == raw, "wn15q_saved")
    return pin


def main(argv=None):
    p = exp.Parser(description=__doc__, allow_abbrev=False)
    p.add_argument("root", type=Path)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--ba15", action="count", default=0)
    mode.add_argument("--block", action="append")
    p.add_argument("--reviews", nargs=2, action="append")
    p.add_argument("--verify", action="append")
    args = p.parse_args(argv)
    if (
        args.ba15 > 1
        or len(args.reviews or []) != (0 if args.ba15 else 1)
        or len(args.verify or []) > 1
    ):
        p.error("mode")
    try:
        print(
            evaluate(
                args.root,
                ba15=bool(args.ba15),
                blocks=args.block,
                reviews=args.reviews[0] if args.reviews else None,
                verify=args.verify[0] if args.verify else None,
            )
        )
    except KeyboardInterrupt:
        return 130
    except Exception:
        print("wn15q_invalid", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, exp.terminate)
    sys.exit(main())
