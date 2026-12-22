"""CP225-V. Paired synthetic CP223 measurements on 22 distinct clips.

The caller authenticates the eight receipts, the full LP200 selection and
the independent CP216 CPU references. Their rows are absent here. Check the
recorded CPU contrasts for consistency, and compute new contrasts only from
present rows. No timing or agreement establishes causality or task success.
"""

from itertools import product

from experiment import Invalid, require
import feature_budget as budget
from hybrid_run import encode, sha
import journey_identity as identity
import resume_cost as cost

_ORDERS = budget.cap.ORDERS
_SINGLES = budget.cap.ARMS
_PAIRS = ("mixed", "cpu")
_READERS = {
    "base": ["base:gpu"],
    "wla2": ["wla2:gpu"],
    "cpu": ["base:cpu", "wla2:cpu"],
    "mixed": ["base:gpu", "wla2:cpu"],
}
_BRANCHES = {"primary": "base", "candidate": "wla2"}
_N = 22


def _source(info):
    # Check declarations common to the eight runs without opening a checkout.
    fixture = budget.edge.fixture
    require(
        type(info) is dict
        and info.keys()
        == {
            "runner",
            "ct2",
            "modules",
            "grid",
            "cpu_reference_runner",
            "cpu",
            "gpu",
            "protocol",
        }
        and identity.revision(info["runner"])
        and info["grid"] == budget.edge.GRID
        and info["cpu_reference_runner"] == budget.CP216
        and type(info["modules"]) is dict
        and len(info["modules"]) == 15
        and all(identity.digest(d) for d in info["modules"].values())
        and info["protocol"] == info["modules"]["FEATURE_BUDGET.md"]
        and encode(info["gpu"]) == encode(budget.ct.ENGINE)
        and encode(info["cpu"])
        == encode(
            dict(
                device="cpu",
                device_index=0,
                compute_type=budget.cap.COMPUTE,
                cpu_threads=4,
                num_workers=1,
                local_files_only=True,
            )
        ),
        "cp225_source",
    )
    ct = info["ct2"]
    require(
        type(ct) is dict
        and ct.keys() == {"suite", "baseline", "exported", "binaries", "source"}
        and ct["suite"] == "vd54"
        and ct["baseline"] == fixture.BASELINES["vd54"]
        and ct["exported"] == fixture.EXPORTED
        and type(ct["binaries"]) is dict
        and ct["binaries"].keys() == set(budget.ct.ARMS)
        and all(identity.digest(d) for d in ct["binaries"].values())
        and ct["binaries"]["base"] == budget.ct.export.STOCK["model.bin"]
        and ct["source"]["checkout"] == fixture.READER
        and ct["source"]["options"] == budget.ct.reads._WORKER
        and encode(ct["source"]["engine"]) == encode(budget.ct.ENGINE)
        and type(ct["source"]["block"]) is int
        and ct["source"]["block"] == budget.ct.BLOCK,
        "cp225_reader",
    )


def _headers(receipts):
    require(
        type(receipts) is dict
        and receipts.keys() == set(product(_READERS, _ORDERS))
        and all(type(k) is tuple and all(type(s) is str for s in k) for k in receipts),
        "cp225_grid",
    )
    first = receipts["base", "forward"]
    source, grid = first["source"], first["inventory"]
    _source(source)
    require(
        type(grid) is dict and sha(encode(grid)) == budget.edge.GRID, "cp225_inventory"
    )
    for (mode, order), doc in receipts.items():
        expected = dict(
            schema="nexa-synthetic-cp223-v1",
            **budget.FLAGS,
            source=source,
            mode=mode,
            order=order,
            inventory=grid,
            references=budget.REFERENCE[order],
            readers=_READERS[mode],
        )
        require(
            type(doc) is dict
            and type(doc["readers"]) is list
            and doc.keys() == expected.keys() | {"payload", "result"}
            and encode({k: doc[k] for k in expected}) == encode(expected),
            "cp225_header",
        )


def _prior(row):
    # CPU reference rows are checked by the launcher. Keep the public counts
    # strictly typed, with valid union and subset bounds.
    require(
        type(row) is dict
        and row.keys()
        == {
            "n",
            "text_changed",
            "words_changed",
            "scores_changed",
            "score_changes",
            "any_changed",
        }
        and type(row["score_changes"]) is dict
        and row["score_changes"].keys() == set(cost.SCORES),
        "cp225_reference",
    )
    fields = row["score_changes"].values()
    text, scores, either = (
        row["text_changed"],
        row["scores_changed"],
        row["any_changed"],
    )
    require(
        all(
            type(n) is int and 0 <= n <= _N
            for n in (row["n"], text, row["words_changed"], scores, either, *fields)
        )
        and row["n"] == _N
        and row["words_changed"] <= text
        and max(fields) <= scores <= sum(fields)
        and max(text, scores) <= either <= text + scores,
        "cp225_reference",
    )


def _validate(pcm, receipts, order):
    controls = {}
    data = {}
    for mode in (*_SINGLES, *_PAIRS):
        doc = receipts[mode, order]
        payload, result = doc["payload"], doc["result"]
        require(type(payload) is dict and type(result) is dict, "cp225_payload")
        prior = result["vs_cpu"]
        if mode in _SINGLES:
            require(payload.keys() == {"rows", "telemetry"}, "cp225_single")
            rows = payload["rows"]
            budget.ct._check(rows, payload["telemetry"], pcm, order)
            controls[mode] = rows
            expected = dict(standalone=cost._times(rows))
            _prior(prior)
        else:
            # Reuse CP223's complete timer, telemetry and paired-row checks.
            # The local controls are GPU singles, so discard the reference
            # component and compare the stored CP216 component separately.
            expected = budget._score(payload, pcm, mode, order, controls)
            del expected["vs_cpu"]
            require(
                type(prior) is dict and prior.keys() == _BRANCHES.keys(),
                "cp225_reference",
            )
            for row in prior.values():
                _prior(row)
        require(encode(result) == encode(dict(expected, vs_cpu=prior)), "cp225_result")
        data[mode] = payload
    return data


def _wall(rows):
    return {r["key"]: r["wall_ns"] for r in rows}


def _diff(left, right):
    return {k: t - right[k] for k, t in left.items()}


def _contrast(left, right):
    return dict(
        **cost._stability(left, right),
        wall_delta_ns=budget._clock(_diff(_wall(left), _wall(right)).values()),
    )


def _clocks(data):
    base, wla2 = (_wall(data[m]["rows"]) for m in _SINGLES)
    clocks = {"base": dict(single_ns=base), "wla2": dict(single_ns=wla2)}
    for mode in _PAIRS:
        p = data[mode]
        primary = _wall(p["primary"])
        timers = dict(zip(primary, p["timers"], strict=True))
        columns = {
            name: {k: t[name] for k, t in timers.items()}
            for name in ("pair_ns", "encode_ns", "transfer_ns")
        }
        pair = columns["pair_ns"]
        columns.update(
            primary_ns=primary,
            candidate_ns=_wall(p["candidate"]),
            over_primary_ns=_diff(pair, primary),
            over_base_ns=_diff(pair, base),
            over_two_gpu_ns=_diff(_diff(pair, base), wla2),
        )
        clocks[mode] = columns
    return clocks


def _comparisons(data):
    result = {
        f"{mode}_{side}_vs_{arm}": _contrast(data[mode][side], data[arm]["rows"])
        for mode in _PAIRS
        for side, arm in _BRANCHES.items()
    }
    for side in _BRANCHES:
        result[f"mixed_{side}_vs_cpu_{side}"] = _contrast(
            data["mixed"][side], data["cpu"][side]
        )
    return result


def report(pcm, receipts):
    """Wall ns, nearest rank across clips. X vs Y is X minus Y per PCM.

    Reverse minus forward uses the same key alignment. Pair over primary
    counts the extra time after subtracting its own initial call. Over base
    and over two GPU singles use independent runs as timing references.
    Encode and transfer are nested observations, never extra summands.
    """
    try:
        _headers(receipts)
        plan = budget.ct.reads._plan(pcm, "forward")
        require(
            len(plan) == _N and all(5120 <= x.size <= 64000 for _, x in plan),
            "cp225_pcm",
        )
        data = {order: _validate(pcm, receipts, order) for order in _ORDERS}
    except (KeyError, TypeError, ValueError, OverflowError, RecursionError):
        raise Invalid("cp225_input") from None
    clocks = {o: _clocks(d) for o, d in data.items()}
    runs = {
        o: {
            m: {k: budget._clock(v.values()) for k, v in series.items()}
            for m, series in modes.items()
        }
        for o, modes in clocks.items()
    }
    inversion = {}
    for mode in _READERS:
        f, r = data["forward"][mode], data["reverse"][mode]
        if mode in _SINGLES:
            inversion[mode] = dict(single=_contrast(r["rows"], f["rows"]))
        else:
            inversion[mode] = {side: _contrast(r[side], f[side]) for side in _BRANCHES}
            inversion[mode]["pair_delta_ns"] = budget._clock(
                _diff(
                    clocks["reverse"][mode]["pair_ns"],
                    clocks["forward"][mode]["pair_ns"],
                ).values()
            )
    return dict(
        **budget.FLAGS,
        distinct_pcm=len(plan),
        samples=sum(x.size for _, x in plan),
        runs=runs,
        comparisons={o: _comparisons(d) for o, d in data.items()},
        inversion=inversion,
    )
