"""WN8-V. Two fixed scoring contracts on an authenticated transfer population.

The caller compares semantic_sha256 with cache.verified()[2] and the entire
canonical science record across replicas. Neither step depends on timing.
Historical keys probs and wn6 hold WN8 votes, never new WN4 or CTC outputs.
"""

from copy import deepcopy
import math
import time

import numpy as np

from experiment import Invalid, require
from hybrid_run import encode, sha
import measure
import wake_encoder_inputs as inputs
import wake_encoder_model as model
import wake_journey_run as journey
import wake_posterior_pairs as pairs

_BASE = journey.wn6.old.fit
_N_FJ = 1099
_N_PAIR = 1468
_N = _N_FJ + _N_PAIR
_STAGES = dict(mel=_N_FJ, baseline=_N_FJ, complete=_N)


def check_cost(performance):
    """Check the separate, bounded timing summaries in milliseconds."""
    require(
        type(performance) is dict and performance.keys() == _STAGES.keys(), "wn8v_cost"
    )
    for name, n in _STAGES.items():
        row = performance[name]
        require(
            type(row) is dict
            and row.keys() == {"n", "p50", "p95", "p99"}
            and type(row["n"]) is int
            and row["n"] == n,
            "wn8v_count",
        )
        q = [row[k] for k in ("p50", "p95", "p99")]
        require(
            all(
                type(v) in (int, float)
                and 0 <= v <= (2**63 - 1) / 1e6
                and math.isfinite(v)
                for v in q
            )
            and q == sorted(q),
            "wn8v_times",
        )


def _population(bank):
    require(
        type(bank) is inputs.Population
        and type(bank.slots) is list
        and len(bank.slots) == inputs.COUNTS["transfer"] == _N
        and type(bank.journey_rows) is list
        and len(bank.journey_rows) == journey.TOTAL
        and pairs.BENCHES == ("ba15", "wn4v")
        and model.LABELS == _BASE.model.LABELS == ("on", "off", "reject")
        and pairs.score.CUT == _BASE.data.CUT == 0.99,
        "wn8v_transfer",
    )
    split = bank.split
    require(
        sha(encode(split.inventory)) == inputs.front.INVENTORY
        and type(split.exposures) is set
        and type(split.windows) is set
        and split.inventory["exposure_sha256"] == sha(encode(sorted(split.exposures)))
        and split.inventory["windows_sha256"] == sha(encode(sorted(split.windows))),
        "wn8v_fit",
    )
    # Check canonical order, historical marks, gates and closure masks before
    # spending a vote. The final two scorers also verify all output rows.
    pairs._validated(bank.before)
    journey.score._population(bank.cases)
    require(
        journey._inventory(bank.journey_rows) == inputs.FJ
        and journey.fj._matrix(list(bank.cases.values()))[1]["matrix_sha256"]
        == journey.MATRIX,
        "wn8v_fj",
    )
    for c, r in zip(bank.cases.values(), bank.journey_rows, strict=True):
        require(
            type(r) is dict
            and r.keys() == {"id", "trace", "pcm_sha256"}
            and r["id"] == c["id"]
            and pairs.score._trace(r["trace"]) * inputs.FRAME == c["samples"],
            "wn8v_row",
        )
    ready = {}
    offset = 0
    for name, rows in (
        ("ba15", bank.before["ba15"]),
        ("wn4v", bank.before["wn4v"]),
        ("fj1", bank.journey_rows),
    ):
        count = 0
        for i, r in enumerate(rows):
            require(r["pcm_sha256"] not in split.exposures, "wn8v_exposure")
            t = r["trace"]
            if t["result"] != "closed":
                continue
            slot = bank.slots[offset]
            require(type(slot) is tuple and len(slot) == 4, "wn8v_slot")
            part, index, pin, clip = slot
            require(
                type(part) is str
                and part == name
                and type(index) is int
                and index == i
                and type(pin) is str
                and pin == inputs.key(clip)
                and pin not in split.windows
                and len(clip) == (t["end"] - t["start"]) * inputs.FRAME,
                "wn8v_order",
            )
            offset += 1
            count += 1
        ready[name] = count
    require(offset == _N and ready["fj1"] == _N_FJ, "wn8v_coverage")
    return ready


def _view(value, steps):
    # Work on a single immutable snapshot. The cache authenticated F16LE, so
    # reject any f32 value that did not survive the exact round trip.
    model._window(value)
    require(len(value) == steps, "wn8v_steps")
    x = np.frombuffer(value.tobytes(), dtype="<f4").reshape(value.shape)
    with np.errstate(over="ignore"):
        half = x.astype("<f2")
    require(np.array_equal(half, x), "wn8v_precision")
    return x, sha(half.tobytes())


def _predict(torch, bank, values, models, reverse, costs):
    after = deepcopy(bank.before)
    rows = [dict(deepcopy(r), wn5=None, wn6=None) for r in bank.journey_rows]
    seals = [None] * _N
    for k in reversed(range(_N)) if reverse else range(_N):
        part, i, pin, clip = bank.slots[k]
        value, digest = _view(values[k], len(clip) // 320)
        seals[k] = [part, i, pin, len(value), digest]
        if part == "fj1":
            x = np.frombuffer(clip.tobytes(), dtype="<f4")
            require(sha(x.tobytes()) == pin, "wn8v_input")
            if not reverse:
                rows[i]["wn5"] = journey._baseline(torch, models[0], x, costs)
        start = time.perf_counter_ns()
        p = model.classify(torch, *models[1], value)
        costs["complete"].append((time.perf_counter_ns() - start) / 1e6)
        _BASE.data.decision(p)
        if part == "fj1":
            rows[i]["wn6"] = p
            if reverse:
                rows[i]["wn5"] = journey._baseline(torch, models[0], x, costs)
        else:
            after[part][i]["probs"] = p
    return after, rows, sha(encode(seals))


def evaluate(torch, bank, values, models, *, reverse):
    """Return (science, performance) without opening a file or selecting a model."""
    try:
        require(
            type(reverse) is bool
            and type(values) is list
            and len(values) == _N
            and type(models) is tuple
            and len(models) == 2
            and all(type(m) is tuple and len(m) == 2 for m in models),
            "wn8v_inputs",
        )
        ready = _population(bank)
        costs = {k: [] for k in _STAGES}
        after, rows, seal = _predict(torch, bank, values, models, reverse, costs)
        report = pairs.compare(bank.before, after)
        summary = journey.score.summarize(bank.cases, rows)
        require(
            report["before"]["wave_results_sha256"] == sha(encode(bank.before))
            and report["after"]["wave_results_sha256"] == sha(encode(after))
            and summary["wave_results_sha256"] == sha(encode(rows))
            and journey._inventory(rows) == inputs.FJ
            and all(
                report["arms"][a][b]["total"][s]["closed"] == ready[b]
                for a in pairs.ARMS
                for b in pairs.BENCHES
                for s in ("before", "after")
            )
            and all(
                summary["total"][s]["closed"] == ready["fj1"]
                for s in ("before", "after")
            ),
            "wn8v_fidelity",
        )
        performance = {k: measure.percentiles(v) for k, v in costs.items()}
        check_cost(performance)
        return dict(
            semantic_sha256=seal,
            ready=ready,
            observations=after,
            journey_rows=rows,
            pairs=report,
            journey=summary,
        ), performance
    except (
        LookupError,
        TypeError,
        ValueError,
        AttributeError,
        ArithmeticError,
        RuntimeError,
    ):
        raise Invalid("wn8v_invalid") from None
