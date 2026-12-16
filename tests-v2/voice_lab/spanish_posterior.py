"""SC1. Compare Spanish CTC paths on SI1 clips, preserving every source and cut."""

from __future__ import annotations

import hashlib
import os
import re
import resource
import time
from collections import defaultdict
from pathlib import Path

import experiment as exp
import measure
import phase_repeat_inputs as strict
import recognize
import solo_literal as si
import spanish_frontend as front
import spanish_inputs as inputs
from experiment import Invalid, require
from solo_island import encoded

PLAN = "76c618cd6f6c2ee0c5aed3a00514bfa226603845"
COUNTS = {"tune": 348, "guard": 601, "holdout": 281}


def bind(cuts, rows):
    """Check equality of the samples passed to the two implementations."""
    records = []
    for key, group in cuts.items():
        for i, cut in enumerate(group):
            slot = key, i
            row = rows[slot]
            pcm = front.samples(cut.pcm)
            pin = recognize.pcm_digest(pcm)
            require(
                cut.start == row["start"]
                and cut.end == row["end"]
                and cut.end - cut.start == len(pcm)
                and pin == row["pcm_f32le_sha256"],
                "sc1_pcm_disagreement",
            )
            records.append((slot, pcm, pin))
    require(len(records) == len(rows), "sc1_coverage")
    return records


class Timings:
    def __init__(self):
        self.pairs = defaultdict(list)

    def run(self, name, f, *args):
        cpu = time.process_time_ns()
        start = time.perf_counter_ns()
        result = f(*args)
        wall = time.perf_counter_ns() - start
        used = time.process_time_ns() - cpu
        require(wall > 0 and used >= 0, "sc1_clock")
        self.pairs[name].append((wall / 1e6, used / 1e6))
        return result

    def stats(self):
        return {
            k: dict(
                wall_ms=measure.percentiles([p[0] for p in a]),
                cpu_ms=measure.percentiles([p[1] for p in a]),
            )
            for k, a in self.pairs.items()
        }


def paths(clock, model, pcm):
    from spanish_lattice import score

    p = clock.run("frontend_encoder", model.logprobs, pcm)
    mass = clock.run("lattice", score, p, model.tokens)
    greedy = front.decode(p.argmax(axis=1), model.tokens)
    return greedy, mass


def both(clock, model, pcm):
    greedy, mass = clock.run("direct_with_lattice", paths, clock, model, pcm)
    sherpa = clock.run("sherpa", front.models.stream, model.sherpa, pcm)
    return dict(greedy=greedy, mass=mass, sherpa=sherpa)


def observe(model, cuts, rows, reverse):
    clock = Timings()
    readings = {}
    items = bind(cuts, rows)
    if reverse:
        items.reverse()
    for slot, pcm, pin in items:
        d = both(clock, model, pcm)
        require(
            not pcm.flags.writeable and recognize.pcm_digest(pcm) == pin,
            "sc1_input_changed",
        )
        readings[slot] = dict(turbo=rows[slot]["reads"][0]["text"], **d)
    ordered = {
        k: [readings[k, i] for i in range(len(group))] for k, group in cuts.items()
    }
    seal = hashlib.sha256()
    for k, group in ordered.items():
        seal.update(encoded((k, group)))
    return ordered, seal.hexdigest(), clock.stats()


def evaluate(root, si1, split, prior, model, reverse):
    from spanish_score import summarize

    cases, cuts, pins = inputs.load(root, split)
    # Validate SI1 Turbo reads independently. Do not use them for segmentation.
    linked, _, _, rows = si.restore(root, si1, split, prior)
    require(
        list(cases) == list(linked)
        and cases == linked
        and len(rows) == COUNTS[split]
        and pins["segments_sha256"] == prior["pins"]["segments.jsonl"],
        "sc1_baseline",
    )
    items, seal, timings = observe(model, cuts, rows, reverse)
    scores = summarize(cases, items)
    require(pins == inputs.load(root, split)[2], "sc1_drift")
    return dict(
        n=len(rows),
        inputs_sha256=hashlib.sha256(encoded(pins)).hexdigest(),
        segments_sha256=pins["segments_sha256"],
        sequence_sha256=pins["sequence_sha256"],
        readings_sha256=seal,
        results=scores,
    ), timings


def destination(root, si1, out, expected):
    require(
        all(p.is_absolute() and exp.outside(p) == p for p in (root, si1, out))
        and root.is_dir()
        and si1.parent == root
        and si1.is_dir()
        and si1.name.startswith("si1-")
        and out.parent == root
        and re.fullmatch(r"sc1-[A-Za-z0-9_-]+\.json", out.name)
        and not out.is_symlink(),
        "sc1_location",
    )
    if expected is None:
        require(not out.exists(), "sc1_destination")
        return None
    require(
        re.fullmatch("[0-9a-f]{64}", expected)
        and out.is_file()
        and out.stat().st_nlink == 1
        and out.stat().st_size <= 16 * 1024 * 1024,
        "sc1_report",
    )
    data = out.read_bytes()
    require(hashlib.sha256(data).hexdigest() == expected, "sc1_report_pin")
    obj = strict.parse(data)
    require(set(obj) == {"evidence", "performance"}, "sc1_report_keys")
    return obj["evidence"]


def verdict(groups):
    require(list(groups) == list(COUNTS), "sc1_split")
    reasons = defaultdict(set)
    for key, n in COUNTS.items():
        require(groups[key]["n"] == n, "sc1_rows")
        result = groups[key]["results"]
        if key != "tune":
            require(set(reasons) == set(result["blockers"]), "sc1_candidates")
        for method, codes in result["blockers"].items():
            reasons[method].update(codes)
    require(bool(reasons), "sc1_methods")
    return dict(
        attribution_blocked=any(
            g["results"]["parity"]["attribution_blocked"] for g in groups.values()
        ),
        blockers={k: sorted(v) for k, v in reasons.items()},
    )


def run(root, si1, out, expected):
    prior = destination(root, si1, out, expected)
    reverse = expected is not None
    a = front.identity()
    src, report = si.bound_report(si1 / "report.json")
    setup = Timings()
    model = setup.run("load", front.Spanish, root)
    # Warm both decoders on digital silence. Discard the words and scores.
    both(setup, model, front.samples(bytes(2 * 16 * front.FRAME)))
    groups, performance = {}, {}
    for split, n in COUNTS.items():
        groups[split], performance[split] = evaluate(
            root, si1, split, report["groups"][split], model, reverse
        )
        print("checked", split, n, flush=True)
    evidence = dict(
        schema="sc1",
        synthetic_only=True,
        production_authorized_by_report=False,
        preregistration=PLAN,
        source=src,
        engine=a,
        weights=model.verify(),
        reference=si.REPORT,
        groups=groups,
        verdict=verdict(groups),
    )
    require(
        a == front.identity() and si.bound_report(si1 / "report.json")[0] == src,
        "sc1_runtime_changed",
    )
    if reverse:
        require(
            encoded(evidence) == encoded(prior)
            and destination(root, si1, out, expected) == prior,
            "sc1_order_drift",
        )
    else:
        data = encoded(
            dict(
                evidence=evidence,
                performance=dict(
                    setup=setup.stats(),
                    groups=performance,
                    max_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                ),
            )
        )
        with out.open("xb") as f:
            f.write(data)
        expected = hashlib.sha256(data).hexdigest()
        require(exp.digest(out) == expected, "sc1_write")
    print(expected)


def main(argv=None):
    os.umask(0o077)
    parser = exp.Parser(description=__doc__, allow_abbrev=False)
    parser.add_argument("root", type=Path)
    parser.add_argument("si1", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--verify", metavar="SHA256")
    args = parser.parse_args(argv)
    try:
        run(args.root, args.si1, args.out, args.verify)
    except Invalid as exc:
        code = exc.args[0] if len(exc.args) == 1 else None
        print(
            code
            if type(code) is str and re.fullmatch(r"sc1_[a-z_]{1,48}", code)
            else "invalid evidence"
        )
        return 2
    except Exception:
        print("failed comparison")
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
