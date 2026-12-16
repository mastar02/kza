"""TD1 synthetic verifier. Two complete passes, no per-clip publication."""

from __future__ import annotations

import resource
import sys
import time
from collections import defaultdict
from pathlib import Path

import experiment as exp
import measurement_check
import q17_tape as tape
import spanish_adapter_inputs as inputs
import tdt_engine as model
import tdt_score
from experiment import require
from fresh_bank import publish
from hybrid_run import encode, sha
from phase_repeat_inputs import parse
from spanish_adapter import stats

PROTOCOL = "dd2d537c6a70f38bab900c6d6836debadb97064c95894d74afd158f5ab87534c"
TARGET = r"td1-report-[a-z0-9]{1,24}\.json"


def source():
    doc = exp.LAB / "TDT_SEARCH.md"
    require(not doc.is_symlink() and exp.digest(doc) == PROTOCOL, "td1_protocol")
    return dict(tape.source(), td1=PROTOCOL)


def measure(net, data, expected, reverse):
    values = defaultdict(list)
    track = {}
    indices = list(expected)
    if reverse:
        indices.reverse()
    for position, i in enumerate(indices):
        if not position % 50:
            print(
                "reverse" if reverse else "forward",
                position,
                file=sys.stderr,
                flush=True,
            )
        matrix, encoding = net.features(data.pcm[i], data.keys[i])
        values["encoder"].append(encoding)
        row = {"steps": len(matrix)}
        for wide in (reverse, not reverse):
            text, signature, ns = net.recognize(matrix, wide)
            key = "alternative" if wide else "base"
            require(
                type(text) is str and (wide or text == expected[i]), "td1_historical"
            )
            row[key] = (text, signature)
            values[key + "_decoder"].append(ns)
            values[key + "_total"].append(encoding + ns)
        track[i] = row
    return track, {key: stats(v) for key, v in values.items()}


def paired(net, data, expected):
    left, fwd = measure(net, data, expected, False)
    right, rev = measure(net, data, expected, True)
    require(
        left == right and set(left) == set(expected) and len(left) == 637, "td1_order"
    )
    candidates = {i: r["alternative"][0] for i, r in left.items()}
    scores = tdt_score.summarize(data.rows, candidates)
    require(scores.get("production_authorized_by_report") is False, "td1_score")
    return dict(
        visibility="synthetic_aggregates",
        intervals=len(left),
        publications=690,
        changed=sum(t != expected[i] for i, t in candidates.items()),
        identity=sha(encode([(i, left[i]) for i in sorted(left)])),
        drift=0,
        frames=sum(r["steps"] for r in left.values()),
        queries={
            k: sum(r[k][1]["calls"] for r in left.values())
            for k in ("base", "alternative")
        },
        comparison=scores,
    ), dict(forward=fwd, reverse=rev)


def experiment(root):
    origin = source()
    data = inputs.evaluation(root)
    inventory = model.inventory(data)
    start = time.perf_counter_ns()
    cpu = time.process_time_ns()
    net = model.Network(root)
    loading = time.perf_counter_ns() - start
    result, latency = paired(net, data, inventory)
    elapsed = time.perf_counter_ns() - start
    used = time.process_time_ns() - cpu
    closing = inputs.evaluation(root)
    require(
        origin == source()
        and model.identity(root) == net.origin
        and model.inventory(closing) == inventory
        and encode(closing.meta) == encode(data.meta)
        and closing.keys == data.keys
        and encode(closing.rows) == encode(data.rows),
        "td1_drift",
    )
    return dict(
        schema="nexa-td1-v1",
        synthetic_only=True,
        production_authorized_by_report=False,
        independent_validation=False,
        source=origin,
        model=net.origin,
        inventory=model.META,
        configuration=dict(
            beam=3,
            blank=model.BLANK,
            pad=model.PAD,
            forward="base_first",
            reverse="alternative_first",
        ),
        result=result,
        measurements=dict(
            total_ns=elapsed,
            load_ns=loading,
            process_ns=used,
            peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            **latency,
        ),
    )


def run(root, out, verify=None):
    prior = tape.location(root, out, TARGET, verify)
    report = experiment(root)
    measurement_check.td1(report.get("measurements"))
    raw = encode(report)
    require(
        report["production_authorized_by_report"] is False and len(raw) <= tape.LIMIT,
        "td1_result",
    )
    if prior is None:
        publish(out, raw)
        pin = sha(raw)
    else:
        previous = parse(prior)
        measurement_check.td1(previous.get("measurements"))
        require(
            encode(previous) == prior
            and encode(dict(previous, measurements=report["measurements"])) == raw,
            "td1_recompute",
        )
        pin = verify
    require(
        tape.location(root, out, TARGET, pin) == (raw if prior is None else prior),
        "td1_result",
    )
    return pin


def main(argv=None):
    parser = exp.Parser(description=__doc__, allow_abbrev=False)
    parser.add_argument("root", type=Path)
    parser.add_argument("label")
    parser.add_argument("--verify")
    args = parser.parse_args(argv)
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    try:
        print(run(args.root, args.root / (args.label + ".json"), args.verify))
    except exp.Invalid as exc:
        reasons = {
            "td1_protocol",
            "td1_historical",
            "td1_order",
            "td1_score",
            "td1_recompute",
            "td1_result",
            "td1_measurements",
            "td1_drift",
            "td1_file",
            "td1_dir",
            "td1_inventory",
            "td1_population",
            "td1_pcm",
            "td1_shape",
            "td1_logits",
            "td1_encoder",
            "td1_state",
            "td1_runtime",
            "td1_vocabulary",
            "td1_provider",
            "td1_reuse",
            "td1_row",
            "td1_completion",
        }
        print(str(exc) if str(exc) in reasons else "td1_rejected")
        return 2
    except (ImportError, OSError):
        print("td1_unavailable")
        return 3
    except Exception:
        print("td1_internal")
        return 4
    return 0


if __name__ == "__main__":
    sys.exit(main())
