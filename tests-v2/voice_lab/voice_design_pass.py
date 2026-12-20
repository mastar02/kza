"""VD54-I. Bind two independent decode orders to the same synthetic PCM inventory.

A digest identifies one physical PCM input, not an observation count. Each
observation belongs to exactly one canonical adapter slot and one view.
"""

from collections import Counter
import math
from pathlib import Path
import re
import resource
import sys
import time

import numpy as np

import experiment as exp
from experiment import Invalid, require
from hybrid_run import encode, sha
import profile_stage as stage
import voice_design_words as words


PLAN = "b95700a549789761feac818a5561ffa0fbf576fced01c410e05a31f7df14f3a5"
CPU = ("nano", "cohere", "moon", "rnnte", "ctces", "omni", "canary", "q17")
MODELS = (*CPU, "turbo")
CORE = ("whole", "a", "b")
EXTRA = ("pre", "pre_zero", "post", "post_zero")
PINS = re.compile("[0-9a-f]{64}")
SLOTS = 480
CAPTURE_LIMIT = 112000


def _add(pcm, view):
    data = np.ascontiguousarray(view, dtype="<f4")
    require(data.ndim == 1 and 0 < len(data) <= CAPTURE_LIMIT, "vd54i_margin")
    data.flags.writeable = False
    key = sha(data)
    prior = pcm.setdefault(key, data)
    require(data.tobytes() == prior.tobytes(), "vd54i_collision")
    return key


def _border(pcm, samples, clip, count, front):
    """A paired change in duration. Both alternatives require the full margin."""
    lo, hi = clip["start"], clip["end"]
    start = lo - count if front else lo
    end = hi if front else hi + count
    if start < 0 or end > samples.size or end - start > CAPTURE_LIMIT:
        return None, None
    true = _add(pcm, samples[start:end])
    blank = np.pad(samples[lo:hi], (count, 0) if front else (0, count))
    return true, _add(pcm, blank)


def matrix(inv, extended):
    require(
        type(extended) is bool
        and set(inv.views) == set(CORE)
        and all(len(inv.views[k]) == SLOTS for k in CORE)
        and len(inv.slots) == len(inv.arms[0]) == len(inv.arms[1]) == SLOTS,
        "vd54i_slots",
    )
    pcm = dict(inv.pcm)
    views = {k: list(inv.views[k]) for k in CORE}
    if extended:
        for k in EXTRA:
            views[k] = []
        for i, (slot, row) in enumerate(zip(inv.slots, inv.arms[0], strict=True)):
            pair = (None,) * 4
            if views["a"][i] is not None:
                samples = slot[3]
                clip = row["clips"][0]
                require(
                    sha(samples[clip["start"] : clip["end"]]) == views["a"][i],
                    "vd54i_crop",
                )
                pair = (
                    *_border(pcm, samples, clip, 2560, True),
                    *_border(pcm, samples, clip, 15360, False),
                )
            for k, v in zip(EXTRA, pair, strict=True):
                views[k].append(v)
    wanted = {key for group in views.values() for key in group if key is not None}
    require(wanted and set(pcm) == wanted, "vd54i_inventory")
    for key, samples in pcm.items():
        require(
            type(samples) is np.ndarray
            and samples.dtype == np.dtype("<f4")
            and samples.ndim == 1
            and not samples.flags.writeable
            and samples.flags.c_contiguous
            and 0 < samples.size <= 187 * 1280
            and sha(samples) == key
            and np.isfinite(samples).all()
            and abs(samples).max() <= 1,
            "vd54i_pcm",
        )
    return pcm, views


def _code():
    source = exp.source()
    files = (
        "voice_design_pass",
        "voice_design_intervals",
        "voice_design_capture",
        "voice_design_adapter",
        "voice_design_bank",
        "voice_design_mix",
        "voice_design_matrix",
        "voice_design_words",
        "voice_design_readers",
        "sherpa_models",
        "sherpa_build",
        "sherpa_diagnostics",
        "q17_cpu",
        "factor_reads",
        "solo_island",
        "hybrid_run",
        "profile_stage",
    )
    require(exp.digest(exp.LAB / "VOICE_DESIGN_READS.md") == PLAN, "vd54i_plan")
    return dict(
        git=source["git"],
        files={name: exp.digest(exp.LAB / (name + ".py")) for name in files},
        worker=exp.digest(exp.ROOT / "workers/nexa-ml/src/nexa_ml/whisper_slot.py"),
    )


def _inventory(root, pins, paths, extended):
    from voice_design_intervals import inventory

    require(
        len(pins) == 5 and all(type(s) is str and PINS.fullmatch(s) for s in pins),
        "vd54i_pins",
    )
    inv = inventory(root, *pins[:4], paths, pins[4])
    pcm, views = matrix(inv, extended)
    proof = dict(
        pins=pins,
        ledger=sha(encode(inv.proof)),
        extended=extended,
        views=sha(encode(views)),
        order=sha(encode(list(pcm))),
        count=len(pcm),
        coverage={k: sum(x is not None for x in v) for k, v in views.items()},
    )
    return inv, pcm, views, proof


def _runtime(root, name):
    require(name in MODELS, "vd54i_name")
    if name == "turbo":
        import factor_reads as fa

        fa._environment()
        fa.si.weights(root)
        return dict(
            name=name,
            language="es",
            beam=5,
            prompt=None,
            vad=False,
            hotwords=None,
            env=fa.ENV,
            packages=fa._packages(),
            weights=fa.si.TURBO,
            device="cuda:0",
            precision="float16",
        )
    import voice_design_readers as readers

    return readers.context(root, name)


def _open(root, name):
    if name != "turbo":
        import voice_design_readers as readers

        return readers.open_reader(root, name)
    import factor_reads as fa

    model, _ = fa._model(root)
    worker = fa._worker()

    def read(pcm):
        r, _ = fa._invoke(model, worker, pcm, "000")
        return dict(
            status="ok" if r["text"].strip() else "empty", tokens=None, text=r["text"]
        )

    return read


def _positive(n):
    return type(n) is int and 0 < n < 2**63


def _check(name, item):
    require(
        type(item) is dict
        and item.keys() == {"text", "status", "tokens"}
        and words._valid_text(item["text"]),
        "vd54i_read",
    )
    count = item["tokens"]
    if name == "q17":
        require(_positive(count) and count <= 64, "vd54i_tokens")
        if item["status"] == "truncated":
            require(count == 64, "vd54i_limit")
            return
    else:
        require(count is None, "vd54i_unused")
    require(
        item["status"] == ("ok" if item["text"].strip() else "empty"), "vd54i_empty"
    )


def _pass(name, reader, pcm, order):
    results = []
    for i, key in enumerate(order):
        x = pcm[key]
        require(sha(x) == key and not x.flags.writeable, "vd54i_before")
        c = time.process_time_ns()
        t = time.perf_counter_ns()
        o = reader(x)
        wall = time.perf_counter_ns() - t
        cpu = time.process_time_ns() - c
        _check(name, o)
        require(sha(x) == key and not x.flags.writeable, "vd54i_after")
        results.append(
            dict(key=key, samples=x.size, wall_ns=wall, cpu_ns=cpu, read=dict(o))
        )
        if i % 32 == 31 or i == len(pcm) - 1:
            if name == "turbo":
                import factor_reads as fa

                fa._sample()
            print("VD54-I", i + 1, len(pcm), file=sys.stderr, flush=True)
    return results


def _review(name, rows, pcm, order):
    require(type(rows) is list and len(rows) == len(pcm) > 0, "vd54i_length")
    results = {}
    for key, row in zip(order, rows, strict=True):
        require(
            type(row) is dict
            and row.keys() == {"key", "samples", "wall_ns", "cpu_ns", "read"}
            and row["key"] == key
            and _positive(row["samples"])
            and row["samples"] == pcm[key].size
            and _positive(row["wall_ns"])
            and type(row["cpu_ns"]) is int
            and 0 <= row["cpu_ns"] < 2**63,
            "vd54i_order",
        )
        _check(name, row["read"])
        results[key] = row["read"]
    require(len(results) == len(pcm), "vd54i_keys")
    lat = sorted(r["wall_ns"] for r in rows)
    return results, dict(
        states=Counter(v["status"] for v in results.values()),
        wall_ns=sum(lat),
        cpu_ns=sum(r["cpu_ns"] for r in rows),
        latency_ns={
            str(q): lat[math.ceil(len(lat) * q / 100) - 1] for q in (50, 95, 99)
        },
    )


def _acquire(root, name, pcm):
    start = time.perf_counter_ns()
    reader = _open(root, name)
    load_ns = time.perf_counter_ns() - start
    rows = [_pass(name, reader, pcm, order) for order in (pcm, reversed(pcm))]
    return dict(
        load_ns=load_ns,
        passes=rows,
        rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    )


def _infer(root, name, pcm):
    diagnostics = None
    if name in CPU and name != "q17":
        import sherpa_diagnostics

        actual, diagnostics = sherpa_diagnostics.monitored(_acquire, root, name, pcm)
    else:
        actual = _acquire(root, name, pcm)
    return dict(actual, diagnostics=diagnostics)


def _check_inference(name, run, pcm):
    require(
        type(run) is dict
        and run.keys() == {"passes", "load_ns", "rss_kib", "diagnostics"}
        and type(run["passes"]) is list
        and len(run["passes"]) == 2
        and _positive(run["load_ns"])
        and _positive(run["rss_kib"]),
        "vd54i_run",
    )
    d = run["diagnostics"]
    if name in CPU and name != "q17":
        require(
            type(d) is dict
            and d.keys() == {"errors", "non_eos_fallbacks"}
            and type(d["errors"]) is int
            and d["errors"] == 0
            and type(d["non_eos_fallbacks"]) is int
            and d["non_eos_fallbacks"] >= 0,
            "vd54i_diagnostics",
        )
    else:
        require(d is None, "vd54i_unused_diagnostics")
    a, la = _review(name, run["passes"][0], pcm, pcm)
    b, lb = _review(name, run["passes"][1], pcm, reversed(pcm))
    diff = {
        k: sum(x[k] != b[i][k] for i, x in a.items())
        for k in ("text", "tokens", "status")
    }
    return a, dict(
        divergent=sum(x != b[i] for i, x in a.items()),
        differences=diff,
        forward=la,
        reverse=lb,
        load_ns=run["load_ns"],
        rss_kib=run["rss_kib"],
        diagnostics=d,
    )


def _column(views, readings, k):
    return [None if key is None else readings[key]["text"] for key in views[k]]


def _comparisons(inv, views, readings):
    for left, right in (
        ("a", "whole"),
        ("b", "whole"),
        ("a", "b"),
        ("a", "pre"),
        ("a", "post"),
        ("pre_zero", "pre"),
        ("post_zero", "post"),
    ):
        if left not in views or right not in views:
            continue
        yield (
            left + "_" + right + ".json",
            words.report(
                inv.slots,
                _column(views, readings, left),
                _column(views, readings, right),
            ),
        )


def _index(name, source, context, proof, summary, files):
    return encode(
        dict(
            schema="nexa-vd54i-v1",
            synthetic_only=True,
            physical_actions_measured=False,
            independent_validation=False,
            production_authorized_by_report=False,
            name=name,
            plan=PLAN,
            source=source,
            context=context,
            inputs=proof,
            summary=summary,
            files={k: sha(v) for k, v in files.items()},
        )
    )


def _verify(out, pin, files):
    stage.private(out, folder=True)
    require(
        sha(files["index.json"]) == pin
        and {p.name for p in out.iterdir()} == set(files),
        "vd54i_index",
    )
    for k, v in files.items():
        require(stage.locked(out / k, sha(v)) == v, "vd54i_stored")


def run(root, pins, paths, name, extended, out, verify=None):
    require(
        name in MODELS
        and type(extended) is bool
        and out.parent == root
        and re.fullmatch(r"vd54i-[a-z0-9-]{1,42}", out.name),
        "vd54i_args",
    )
    stage.private(root, folder=True)
    if verify is None:
        require(not out.exists() and not out.is_symlink(), "vd54i_exists")
    else:
        require(type(verify) is str and PINS.fullmatch(verify), "vd54i_pin")
        stage.private(out, folder=True)
        index = stage.record(stage.locked(out / "index.json", verify), "vd54i_index")
        pin = index["files"]["passes.json"]
        require(type(pin) is str and PINS.fullmatch(pin), "vd54i_reads")
    source = _code()
    inv, pcm, views, proof = _inventory(root, pins, paths, extended)
    context = _runtime(root, name)
    if verify is None:
        measured = _infer(root, name, pcm)
    else:
        measured = stage.record(stage.locked(out / "passes.json", pin), "vd54i_passes")
    readings, summary = _check_inference(name, measured, pcm)
    files = {"passes.json": encode(measured)}
    for k, result in _comparisons(inv, views, readings):
        files[k] = encode(result)
    files["index.json"] = _index(name, source, context, proof, summary, files)
    require(all(0 < len(v) <= stage.LIMIT for v in files.values()), "vd54i_size")
    # Source and backend are bound even if their files change during inference.
    require(
        source == _code()
        and encode(context) == encode(_runtime(root, name))
        and encode(_inventory(root, pins, paths, extended)[-1]) == encode(proof),
        "vd54i_drift",
    )
    if verify is None:
        stage.store_new(root, out, files)
        verify = sha(files["index.json"])
    _verify(out, verify, files)
    return verify


def main(argv=None):
    p = exp.Parser(description=__doc__, allow_abbrev=False)
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--name", required=True, choices=MODELS)
    p.add_argument("--pins", required=True, nargs=5)
    p.add_argument("--paths", nargs=4, required=True, type=Path)
    p.add_argument("--extended", action="store_true")
    p.add_argument("--verify")
    args = p.parse_args(argv)
    try:
        pin = run(
            args.root,
            args.pins,
            args.paths,
            args.name,
            args.extended,
            args.out,
            args.verify,
        )
    except (
        Invalid,
        AttributeError,
        ValueError,
        TypeError,
        OverflowError,
        RuntimeError,
        KeyError,
        IndexError,
        OSError,
        ImportError,
    ) as error:
        # Only closed diagnostic codes. Never forward payloads or file names.
        reason = str(error) if isinstance(error, Invalid) else ""
        if not re.fullmatch("[a-z][a-z0-9_]{1,60}", reason):
            reason = "invalid"
        print("VD54-I", reason, file=sys.stderr)
        return 2
    print(pin)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
