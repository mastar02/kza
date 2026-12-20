"""FT122. Repeat the same ten BA1 control waves with and without drop receipts.

One host, four chronological child processes. The active service is local
to each synthetic trial. Never infer a historical cause or a release gate
from a drop observed on another pass.
"""

from collections import Counter
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from types import MappingProxyType

import delivery_tail_drops as drops
import delivery_tail_run as ft
import delivery_tail_selection as selection
import experiment as exp
from experiment import require
from hybrid_run import encode, sha
import journey_inputs as inputs
from journey_signal import ROOMS, TIMINGS
import profile_stage as stage
from transfer_router import _stamp

# Fixed before observing the first event with the extended subscriber.
# The first member lost a delivery. The second retained a secondary.
PAIRS = (
    ("tune-0-056-0", "guard-1-028-0"),
    ("holdout-0-015-0", "holdout-1-018-0"),
    ("holdout-0-017-0", "holdout-1-021-1"),
    ("guard-0-000-0", "guard-1-012-0"),
    ("guard-0-014-0", "guard-1-014-0"),
)
# Paired control comparison, not the new result. Same rules on both sides.
SELECTION = selection.SELECTION
TARGETS = MappingProxyType(
    {
        "original": (
            "d32e6ea456f6402a0a3a295907f4c492d6e8b526",
            "3292119c3b14014558b395c7af53079cf8e543f185ef17f805a20f7b6f9599dd",
        ),
        "trace": (
            "d95de29484191663e2523be8d3588aa987b81a53",
            "4c430678c340a6b2af7567ebacddf58441cd330bf52432b70e06f8ca80706e4d",
        ),
    }
)
RUNS = (
    ("af", "original", False),
    ("bf", "trace", False),
    ("br", "trace", True),
    ("ar", "original", True),
)
OUT = "ft122-repeat"
NAMES = (
    *(tag + ".jsonl" for tag, _, _ in RUNS),
    "timings.json",
    "per_case.json",
    "summary.json",
)
FLAG = "FT122_DROP_RECEIPT"


def _schedule(panel):
    cases, _, baseline, _, _ = panel
    keys = [k for pair in PAIRS for k in pair]
    require(
        len(PAIRS) == 5
        and all(len(p) == 2 for p in PAIRS)
        and len(set(keys)) == 10
        and len({k.rsplit("-", 1)[0] for k in keys}) == 10
        and set(keys) <= set(ft._select(panel, "forward"))
        and all(cases[k]["request"] is False for k in keys),
        "ft122_selection",
    )
    batches = {}
    for tag, arm, reverse in RUNS:
        order = keys[::-1] if reverse else keys.copy()
        body = ft._batch(baseline, order)
        batches[tag] = order, body
    return batches


def _release(wt, name):
    git, pin = TARGETS[name]
    require(
        isinstance(wt, Path)
        and wt.is_absolute()
        and wt.resolve(strict=True) == wt
        and wt.is_dir()
        and inputs.git(wt, "rev-parse", "--show-toplevel") == str(wt)
        and inputs.git(wt, "rev-parse", "HEAD") == git
        and not inputs.git(wt, "status", "--porcelain", "--untracked-files=all"),
        "ft122_tree",
    )
    # Never select the newest build. Require exactly one full digest match.
    matches = []
    for pattern in ("deps/voice_lab-*", "build/nexa-brain/*/out/voice_lab-*"):
        for path in (wt / "target/release").glob(pattern):
            if not ft.echo._PATH.fullmatch(path.relative_to(wt).as_posix()):
                continue
            stamp = _stamp(path)
            if exp.digest(path) == pin:
                require(_stamp(path) == stamp, "ft122_drift")
                matches.append((path, stamp))
    require(len(matches) == 1, "ft122_target")
    return matches[0]


def _source():
    files = [
        Path(m.__file__).resolve(strict=True)
        for m in (
            ft,
            ft.scoring,
            ft.records,
            ft.observations,
            ft.echo,
            drops,
            selection,
            sys.modules[__name__],
        )
    ]
    require(all(p.parent == exp.LAB and p.is_file() for p in files), "ft122_paths")
    return dict(
        reader=ft.journey.source(), modules={p.name: exp.digest(p) for p in files}
    )


def _plan(panel, root):
    batches = _schedule(panel)
    require(
        selection.recover(
            root, panel[0], ft._select(panel, "forward"), TARGETS["original"]
        )
        == PAIRS,
        "ft122_pairs",
    )
    plan = dict(
        schema="ft122-ordered-abba-v1",
        pilot=False,
        synthetic_only=True,
        diagnostic_only=True,
        historical_causes_measured=False,
        independent_validation=False,
        actions_measured=False,
        production_authorized_by_report=False,
        selection=SELECTION,
        observations=ft.OBSERVED,
        pairs=PAIRS,
        test=ft.TEST,
        targets={k: dict(git=g, binary=p) for k, (g, p) in TARGETS.items()},
        blocks=[
            dict(tag=t, arm=a, reverse=r, input=sha(batches[t][1])) for t, a, r in RUNS
        ],
        assets=inputs.native_assets(root),
        source=_source(),
    )
    return batches, plan


def _execute(root, target, arm, body, n):
    # Like FT68, run with an allowlisted environment; no inherited switch,
    # credentials, GPU, recognizer endpoint, dashboard or house client.
    binary, stamp = target
    require(arm in TARGETS and _stamp(binary) == stamp, "ft122_start")
    with tempfile.TemporaryDirectory(prefix="fj1-", dir="/tmp") as tmp:
        runtime = Path(tmp).resolve()
        node = stage.private(runtime, folder=True)
        source = runtime / "input.json"
        result = runtime / "receipts.jsonl"
        stage.publish(source, body)
        before = exp.stamps({"input": source})
        env = inputs.environment(root, runtime, sha(body))
        require(FLAG not in env and stage.locked(source) == body, "ft122_env")
        if arm == "trace":
            env[FLAG] = "1"
        meta = ft._child(binary, env, runtime, n)
        raw = stage.locked(result)
        require(
            _stamp(binary) == stamp
            and stage.locked(source) == body
            and exp.stamps({"input": source}) == before
            and os.path.samestat(node, stage.private(runtime, folder=True))
            and set(runtime.iterdir()) == {source, result},
            "ft122_after",
        )
        return raw, meta


def _project(row, proof, trace):
    commands = row["commands"]
    rooms = {}
    for name, m in zip(ROOMS, row["audio"]["rooms"], strict=True):
        counts = {
            k: m[k]
            for k in (
                "detected",
                "selected",
                "primary_high",
                "extra_high",
                "published",
                "dropped",
                "frames_complete",
            )
        }
        observed = trace["rooms"][name] if trace is not None else None
        rooms[name] = dict(
            **counts,
            drops=None if observed is None else observed["drops"],
            **{
                k: drops._timing(m[k]) if observed is None else observed[k]
                for k in TIMINGS
            },
        )
    return dict(
        sequence=[[p["room"], p["kind"]] for p in commands],
        commands=proof["commands"],
        probe=proof["probe"],
        first_secondary=bool(commands and commands[0]["kind"] == 5),
        warnings=[k for k in ft.scoring._WARNINGS if proof[k]],
        rooms=rooms,
    )


def _verify_block(panel, arm, order, body, raw):
    rows = ft._read(raw, len(order))
    require(encode([r["case"] for r in rows]) == body and arm in TARGETS, "ft122_order")
    if arm == "trace":
        proofs, events = drops.verify(panel, order, rows)
    else:
        proofs = ft.scoring.verify(*panel, order, rows)
        events = dict.fromkeys(order)
    require(list(proofs) == list(events) == order, "ft122_coverage")
    return {
        key: _project(row, proofs[key], events[key])
        for key, row in zip(order, rows, strict=True)
    }


def _summary(by_tag):
    require(
        {"incomplete_frames", "publication_mismatch"} <= set(ft.scoring._WARNINGS),
        "ft122_warnings",
    )

    def cell(tag, arm, keys):
        rows = [by_tag[tag][k] for k in keys]
        counts = Counter()
        for r in rows:
            for name, m in r["rooms"].items():
                for e in m["drops"] or ():
                    counts[(name, e["stage"], e["cause"])] += 1
        traced = arm == "trace"
        return dict(
            n=len(rows),
            no_receipt=sum(not r["commands"] for r in rows),
            multiple=sum(r["commands"] > 1 for r in rows),
            first_secondary=sum(r["first_secondary"] for r in rows),
            publication_mismatch=sum(
                "publication_mismatch" in r["warnings"] for r in rows
            ),
            incomplete=sum("incomplete_frames" in r["warnings"] for r in rows),
            drops=sum(m["dropped"] for r in rows for m in r["rooms"].values()),
            causes=[[*k, n] for k, n in sorted(counts.items())] if traced else None,
        )

    return {
        kind: {tag: cell(tag, arm, keys) for tag, arm, _ in RUNS}
        for kind, keys in zip(
            ("lost", "retained"), zip(*PAIRS, strict=True), strict=True
        )
    }


def _measure(root, panel, batches, targets, cached):
    output, metrics, by_tag = {}, {}, {}
    if cached is not None:
        timing = stage.record(cached["timings.json"], "ft122_timing")
        require(type(timing) is dict and timing.keys() == batches.keys(), "ft122_names")
    for tag, arm, _ in RUNS:
        order, body = batches[tag]
        name = tag + ".jsonl"
        if cached is None:
            raw, meta = _execute(root, targets[arm], arm, body, len(order))
        else:
            raw, meta = cached[name], timing[tag]
        ft.identity.native(meta, ft.journey.CLOCK)
        by_tag[tag] = _verify_block(panel, arm, order, body, raw)
        metrics[tag] = meta
        output[name] = raw
    output["timings.json"] = encode(metrics)
    output["per_case.json"] = encode(by_tag)
    output["summary.json"] = encode(_summary(by_tag))
    require(all(0 < len(b) <= stage.LIMIT for b in output.values()), "ft122_size")
    return output


def run(root, *, original=None, trace=None, acquire=None, verify=None):
    live = verify is None
    require(
        (
            live
            and original is not None
            and trace is not None
            and (acquire is None or ft.identity.digest(acquire))
        )
        or (
            not live
            and original is trace is acquire is None
            and ft.identity.digest(verify)
        ),
        "ft122_mode",
    )
    node = stage.private(root, folder=True)
    folder = root / OUT
    require(not live or not os.path.lexists(folder), "ft122_new")
    trees = dict(original=original, trace=trace) if live else {}
    targets = {k: _release(p, k) for k, p in trees.items()}
    panel = ft._panel(root)
    batches, plan = _plan(panel, root)
    pin = sha(encode(plan))
    if live and acquire is None:
        return pin
    cached = None
    if live:
        require(acquire == pin, "ft122_preflight")
    else:
        cached = ft.records._stored(folder, verify, False, names=NAMES)
        prior = stage.record(cached[ft.INDEX], "ft122_index")
        prior.pop("outputs")
        require(encode(prior) == encode(plan), "ft122_plan")
    files = _measure(root, panel, batches, targets, cached)
    # Re-read the pinned inputs, including all unselected items.
    after, new_plan = _plan(ft._panel(root), root)
    require(
        batches == after
        and encode(plan) == encode(new_plan)
        and targets == {k: _release(p, k) for k, p in trees.items()}
        and os.path.samestat(node, stage.private(root, folder=True)),
        "ft122_drift",
    )
    files[ft.INDEX] = encode(dict(plan, outputs={k: sha(v) for k, v in files.items()}))
    seal = sha(files[ft.INDEX])
    if cached is None:
        stage.store_new(root, folder, files)
    else:
        require(verify == seal and files == cached, "ft122_verify")
    require(
        ft.records._stored(folder, seal, False, names=NAMES) == files, "ft122_stored"
    )
    return seal


def main(argv=None):
    parser = exp.Parser(description=__doc__, allow_abbrev=False)
    parser.add_argument("root", type=Path)
    parser.add_argument("--original", type=Path)
    parser.add_argument("--trace", type=Path)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--preflight", action="store_true")
    mode.add_argument("--acquire")
    mode.add_argument("--verify")
    args = parser.parse_args(argv)
    try:
        print(
            run(
                args.root,
                original=args.original,
                trace=args.trace,
                acquire=args.acquire,
                verify=args.verify,
            )
        )
        return 0
    except KeyboardInterrupt:
        return 130
    except subprocess.TimeoutExpired:
        print("ft122_timeout", file=sys.stderr)
    except exp.Invalid:
        print("ft122_invalid", file=sys.stderr)
    except Exception:
        print("ft122_failed", file=sys.stderr)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
