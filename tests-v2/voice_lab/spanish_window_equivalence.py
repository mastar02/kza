"""WK232-E. Compare three Spanish encoder layers on the fixed synthetic tune prefixes.

This probes the instrumented CPU graphs, without a decoder or language claim.
Verification repeats the activations, carrying over only the sealed historical
process peak and warm run timings. No waveform or activation leaves memory.
"""

import hashlib
import os
from pathlib import Path
import re
import resource
import sys
import time

import numpy as np

import adapt_window as w
import ctc_crops
import experiment as exp
from experiment import require
import hybrid_run
from hybrid_run import encode, sha
import profile_stage as stage
import sherpa_models as models
import spanish_frontend as frontend

OUT = "wk232-equivalence"
REPORT = "summary.json"
ENGINES = ("ctces", "rnnte")
ENCODER = "encoder.int8.onnx"
OUTPUTS = ["outputs", "encoded_lengths"]
TARGETS = [f"/layers.{i}/norm_out/LayerNormalization_output_0" for i in (7, 12, 16)]
COUNT = 102
PROVIDER = "CPUExecutionProvider"
QUANTILES = (50, 95, 99)
ONNX = "1.23.2"


def _snapshot(root):
    stage.private(root, folder=True)
    require(os.environ.get("CUDA_VISIBLE_DEVICES") == "", "wk232_cpu")
    files = {}
    for module in (
        sys.modules[__name__],
        w,
        w.stream,
        w.wake,
        frontend,
        models,
        exp,
        ctc_crops,
        hybrid_run,
        stage,
    ):
        path = Path(module.__file__).resolve()
        require(path.parent == exp.LAB and path.name not in files, "wk232_module")
        files[path.name] = path
    source = dict(
        checkout=exp.source(),
        modules={k: exp.digest(p) for k, p in files.items()},
        onnx=ONNX,
    )
    bank = root / "tune"
    manifest = bank / "manifest.jsonl"
    require(
        manifest == exp.outside(manifest)
        and manifest.is_file()
        and exp.digest(manifest) == ctc_crops.BANKS["tune"],
        "wk232_bank",
    )
    cases, identity = exp.validate_bank(bank)
    require(
        identity
        == dict(split="tune", cases=348, manifest_sha256=ctc_crops.BANKS["tune"])
        and len(cases) == 348,
        "wk232_bank",
    )
    rows = [
        (bank / (k + ".wav"), cases[k])
        for k in sorted(cases)
        if cases[k]["request"] is True
    ]
    require(len(rows) == COUNT, "wk232_requests")
    vad = root / "assets/models/vad/silero_vad.onnx"
    require(
        vad == exp.outside(vad)
        and vad.is_file()
        and vad.stat().st_nlink == 1
        and exp.digest(vad) == w.VAD,
        "wk232_vad",
    )
    base = root / "assets/asr37"
    files.update(
        manifest=manifest,
        bank=bank,
        vad=vad,
        ctces=base / "ctces",
        rnnte=base / "rnnte",
    )
    files.update({k: bank / (k + ".wav") for k in cases})
    assets = {name: models.verify(base, name) for name in ENGINES}
    source.update(
        bank=identity,
        frontend=frontend.identity(),
        vad=w.VAD,
        models={name: v[0] for name, v in assets.items()},
    )
    return rows, source, (exp.stamps(files), {k: v[1] for k, v in assets.items()})


def _expose(graph, targets, onnx):
    # Keep both native outputs as a check on the last tapped layer.
    require(
        targets == TARGETS
        and [v.name for v in graph.output] == OUTPUTS
        and len(graph.input) == 2
        and {v.name for v in graph.input} == {"audio_signal", "length"},
        "wk232_outputs",
    )
    for v in (*graph.input, *graph.output):
        tensor = v.type.tensor_type
        port = (tensor.elem_type, len(tensor.shape.dim))
        expected = (
            (onnx.TensorProto.FLOAT, 3)
            if v.name in ("audio_signal", "outputs")
            else (onnx.TensorProto.INT64, 1)
        )
        require(port == expected, "wk232_port")
    for name in targets:
        ops = [n.op_type for n in graph.node for out in n.output if out == name]
        require(ops == ["LayerNormalization"], "wk232_layer")
        graph.output.append(
            onnx.helper.make_tensor_value_info(
                name, onnx.TensorProto.FLOAT, [1, 20, 512]
            )
        )


def _rnnt(path, targets):
    import onnx
    import onnxruntime as ort

    require(
        onnx.__version__ == ONNX
        and ort.__version__ == frontend.PACKAGES["onnxruntime"],
        "wk232_versions",
    )
    require(
        path == exp.outside(path) and path.is_file() and path.stat().st_nlink == 1,
        "wk232_model",
    )
    raw = path.read_bytes()
    require(sha(raw) == models.MODELS["rnnte"][2][ENCODER], "wk232_model")
    model = onnx.load_model_from_string(raw)
    _expose(model.graph, targets, onnx)
    body = model.SerializeToString(deterministic=True)
    del raw, model
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = frontend.THREADS
    opts.inter_op_num_threads = 1
    opts.enable_profiling = False
    session = ort.InferenceSession(body, opts, providers=[PROVIDER])
    require(session.get_providers() == [PROVIDER], "wk232_provider")
    return session, sha(body)


def _tensor(x, shape):
    return (
        type(x) is np.ndarray
        and x.dtype.str == "<f4"
        and x.shape == shape
        and np.isfinite(x).all()
    )


def _layers(session, fields, names, elapsed):
    if elapsed is None:
        values = session.run(names, fields)
    else:
        start = time.perf_counter_ns()
        values = session.run(names, fields)
        elapsed.append(time.perf_counter_ns() - start)
    require(
        type(values) is list
        and len(values) == len(names)
        and all(_tensor(v, (1, 20, 512)) for v in values[-3:]),
        "wk232_activations",
    )
    if len(names) == 5:
        output, length = values[:2]
        require(
            _tensor(output, (1, 512, 20))
            and type(length) is np.ndarray
            and length.dtype == np.int64
            and length.shape == (1,)
            and length[0] == 20
            and output.transpose(0, 2, 1).tobytes() == values[-1].tobytes(),
            "wk232_final",
        )
    return values[-3:]


def _cost(elapsed):
    result = {}
    # Nearest rank. Exclude the first call of each graph, not its slowest call.
    for name in ENGINES:
        warm = sorted(elapsed[name][1:])
        require(len(warm) == COUNT - 1 and warm[0] >= 0, "wk232_clock")
        result[name] = {f"p{p}_ns": warm[(p * len(warm) - 1) // 100] for p in QUANTILES}
    # This is the process high-water mark including model and graph setup.
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return dict(
        warm_runs=COUNT - 1,
        peak_rss_kib=(peak + 1023) // 1024 if sys.platform == "darwin" else peak,
        **result,
    )


def _check_cost(cost):
    require(
        type(cost) is dict
        and cost.keys() == {"warm_runs", "peak_rss_kib", *ENGINES}
        and type(cost["warm_runs"]) is int
        and cost["warm_runs"] == COUNT - 1
        and type(cost["peak_rss_kib"]) is int
        and cost["peak_rss_kib"] > 0,
        "wk232_cost",
    )
    for name in ENGINES:
        qs = cost[name]
        require(
            type(qs) is dict
            and qs.keys() == {f"p{p}_ns" for p in QUANTILES}
            and all(type(v) is int and v >= 0 for v in qs.values())
            and qs["p50_ns"] <= qs["p95_ns"] <= qs["p99_ns"],
            "wk232_cost",
        )


def _compare(root, rows, previous):
    import onnxruntime as ort

    ort.disable_telemetry_events()
    enc = w.Encoder(root)
    before = enc.verify()
    require(
        enc.targets == TARGETS
        and w.LAYERS == (7, 12, 16)
        and w.SHAPE == (3, 20, 512)
        and enc.body.get_providers() == enc.silero.get_providers() == [PROVIDER],
        "wk232_encoder",
    )
    rnnt, graph = _rnnt(root / "assets/asr37/rnnte" / ENCODER, enc.targets)
    hashes = {name: hashlib.sha256() for name in ENGINES}
    times = {name: [] if previous is None else None for name in ENGINES}
    stats = {str(i): dict(equal=0, max_abs_delta=0.0) for i in w.LAYERS}
    matched = 0
    for path, case in rows:
        pcm = hybrid_run.sample(path, case)
        t = w.first(enc.silero, pcm)
        require(t.valid, "wk232_incomplete")
        x = frontend.features(enc.knf, enc.opts, w.prefix(pcm, t))
        require(_tensor(x, (1, 80, 160)), "wk232_input")
        fields = dict(audio_signal=x, length=np.array([x.shape[-1]], dtype=np.int64))
        for value in fields.values():
            value.flags.writeable = False
        left = _layers(enc.body, fields, enc.targets, times["ctces"])
        right = _layers(rnnt, fields, OUTPUTS + enc.targets, times["rnnte"])
        same = True
        for stats_i, a, b in zip(stats.values(), left, right, strict=True):
            raw_a, raw_b = a.tobytes(), b.tobytes()
            hashes["ctces"].update(raw_a)
            hashes["rnnte"].update(raw_b)
            equal = raw_a == raw_b
            same &= equal
            stats_i["equal"] += equal
            # A sign change at zero is a byte mismatch with zero numerical delta.
            delta = float(np.max(np.abs(a.astype(np.float64) - b)))
            stats_i["max_abs_delta"] = max(stats_i["max_abs_delta"], delta)
        matched += same
    cost = _cost(times) if previous is None else previous
    _check_cost(cost)
    require(enc.verify() == before, "wk232_encoder_changed")
    return dict(
        graph_sha256=dict(ctces=enc.graph_pin, rnnte=graph),
        rule=w.RULE,
        activation_sha256={k: h.hexdigest() for k, h in hashes.items()},
        requests=len(rows),
        all_layers_equal=matched,
        layers=stats,
        cost=cost,
    )


def _stored(out, pin):
    stage.private(out, folder=True)
    require(set(out.iterdir()) == {out / REPORT}, "wk232_inventory")
    return stage.locked(out / REPORT, pin)


def run(root, pin=None):
    stage.private(root, folder=True)
    out = root / OUT
    if pin is None:
        require(not os.path.lexists(out), "wk232_exists")
        previous = None
    else:
        require(type(pin) is str and re.fullmatch("[0-9a-f]{64}", pin), "wk232_pin")
        saved = _stored(out, pin)
        previous = stage.record(saved, "wk232_report").get("cost")
        _check_cost(previous)
    snapshot = _snapshot(root)
    rows, source, _ = snapshot
    comparison = _compare(root, rows, previous)
    require(snapshot == _snapshot(root), "wk232_changed")
    raw = encode(
        dict(
            schema="nexa-synthetic-wk232-v1",
            source=source,
            synthetic_only=True,
            production_authorized_by_report=False,
            independent_validation=False,
            language_equivalence_measured=False,
            **comparison,
        )
    )
    if pin is None:
        stage.store_new(root, out, {REPORT: raw})
    else:
        require(saved == raw, "wk232_replay")
    result = sha(raw)
    require(_stored(out, result) == raw, "wk232_summary")
    return result


def main(argv=None):
    parser = exp.Parser(description=__doc__, allow_abbrev=False)
    parser.add_argument("root", type=Path)
    parser.add_argument("--verify", action="append", metavar="SHA256")
    args = parser.parse_args(argv)
    try:
        require(args.verify is None or len(args.verify) == 1, "wk232_cli")
        print(run(args.root, args.verify[0] if args.verify else None))
    except exp.Invalid as exc:
        reason = exc.args[0] if len(exc.args) == 1 else None
        print(
            reason
            if type(reason) is str and re.fullmatch(r"wk232_[a-z_]{1,24}", reason)
            else "wk232_invalid",
            file=sys.stderr,
        )
        return 2
    except Exception:
        print("wk232_invalid", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
