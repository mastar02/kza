"""FT92-W. Two blind CPU passes over the sealed FT89-R prefix matrix.

Use one Linux process per reader and suite. RSS is the process high-water
mark in KiB through decoding, including the matrix. Load and per-clip times
exclude file authentication. A failed read aborts the run, never becoming
an empty transcript. Verification rebuilds the reports without any engine.
"""

import os
from pathlib import Path
import resource
import subprocess
import sys
import time

import experiment as exp
from experiment import Invalid, require
import factor_reads as fa
from hybrid_run import encode, sha
import prefix_measure as bank
import prefix_readers as base
import profile_stage as store
import review_perf_inputs as rw
from voice_design_capture import BAD
import voice_design_pass as vd

SCHEMA = "nexa-synthetic-ft92w-v1"
NAMES = ("review-cpu", "turbo-cpu")
PACKAGES = dict(versions=fa.VERSIONS, vad_sha256=fa.VAD)
ENV = dict(
    CUDA_VISIBLE_DEVICES="",
    OMP_NUM_THREADS="4",
    OPENBLAS_NUM_THREADS="1",
    MKL_NUM_THREADS="1",
    HF_HUB_OFFLINE="1",
    TRANSFORMERS_OFFLINE="1",
    HF_HUB_DISABLE_TELEMETRY="1",
    TOKENIZERS_PARALLELISM="false",
)


def _source():
    modules = (
        "prefix_whisper",
        "review_perf_inputs",
        "large_pair_inputs",
        "nbest",
        "experiment",
    )
    worker = ("review", "offline", "whisper_slot", "slot", "observability", "audio")
    return dict(
        base._source(),
        whisper={k: exp.digest(exp.LAB / (k + ".py")) for k in modules},
        worker={k: exp.digest(rw.WORKER / "nexa_ml" / (k + ".py")) for k in worker},
    )


def _engine(name, backend):
    require(name in NAMES and backend in ("int8", "int8_float32"), "ft92w_backend")
    large = name == "review-cpu"
    return dict(
        name=name,
        recipe="REVIEW" if large else "000",
        env=ENV,
        packages=PACKAGES,
        weights=rw.LARGE if large else fa.si.TURBO,
        decoder=dict(
            model=rw.MODEL if large else fa.nbest.MODEL,
            device="cpu",
            precision="int8",
            backend=backend,
            threads=4,
            workers=1,
            language="es",
            beam=1 if large else 5,
            prompt=None,
            hotwords=None,
            vad=False,
            temperature=0.0,
            rate=16000,
            pad_samples=0,
        ),
    )


def _runtime(root, name):
    require(
        sys.platform == "linux" and all(os.environ.get(k) == v for k, v in ENV.items()),
        "ft92w_environment",
    )
    # The wheel fingerprint includes Silero, even though VAD is disabled.
    require(fa._packages() == PACKAGES, "ft92w_packages")
    if name == "turbo-cpu":
        return fa.si.weights(root)
    files = rw.model_files(root)
    stamps = exp.stamps(files)
    rw.weights(files)
    require(exp.stamps(files) == stamps, "ft92w_weights")
    return stamps


def _imports():
    from nexa_ml import offline, review, whisper_slot

    for mod in (offline, review, whisper_slot):
        require(
            Path(mod.__file__).resolve()
            == rw.WORKER / "nexa_ml" / (mod.__name__.split(".")[-1] + ".py"),
            "ft92w_worker",
        )
    offline.assert_offline_effective()
    import faster_whisper as fw

    offline.assert_offline_effective()
    require(
        exp.digest(Path(fw.__file__).parent / "assets/silero_vad_v6.onnx") == fa.VAD,
        "ft92w_package",
    )
    return offline, review, whisper_slot, fw


def _infer(root, name, pcm):
    # Neither name is the historical GPU key "turbo" sampled in vd._pass.
    require(name in NAMES and name not in vd.MODELS, "ft92w_reader")
    offline, review, slot, fw = _imports()
    large = name == "review-cpu"
    opts = (
        review.ReviewWhisper.options(
            language="es", beam_size=1, initial_prompt="", hotwords=""
        )
        if large
        else fa._options(slot, "000")
    )
    require(
        opts == slot.TranscribeOptions("es", 1 if large else 5, False, None, None)
        and review.REVIEW_MODEL_ID == "whisper-large-v3-int8-cpu",
        "ft92w_options",
    )
    model_id = review.REVIEW_MODEL_ID if large else fa.nbest.MODEL
    models = root / "assets/models"
    start = time.perf_counter_ns()
    model = (
        review.review_loader(str(models), offline=True)()
        if large
        else fw.WhisperModel(
            str(models / fa.nbest.MODEL),
            device="cpu",
            compute_type="int8",
            cpu_threads=4,
            num_workers=1,
            local_files_only=True,
        )
    )
    try:
        load_ns = time.perf_counter_ns() - start
        device = model.model
        require(device.device == "cpu" and device.is_multilingual, "ft92w_device")
        engine = _engine(name, device.compute_type)
        offline.assert_offline_effective()

        def read(x):
            result = slot.transcribe_blocking(model, x, opts, model_id)
            require(result.model_id == model_id, "ft92w_model")
            for key in fa.SCORES:
                fa._wire(getattr(result, key))
            text = result.text
            return dict(
                status="ok" if text.strip() else "empty", tokens=None, text=text
            )

        rows = [vd._pass(name, read, pcm, order) for order in (pcm, reversed(pcm))]
        offline.assert_offline_effective()
        return engine, dict(
            passes=rows,
            load_ns=load_ns,
            rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            diagnostics=None,
        )
    finally:
        model.model.unload_model()


def _run(root, suite, pin, name, verify):
    require(
        type(suite) is str
        and suite in bank.FOLDERS
        and type(name) is str
        and name in NAMES,
        "ft92w_args",
    )
    bank.adapter.bank._pin(pin)
    store.private(root, folder=True)
    out = root / ("ft92w-" + suite + "-" + name)
    source = _source()
    if verify is None:
        require(not out.exists() and not out.is_symlink(), "ft92w_exists")
    else:
        bank.adapter.bank._pin(verify)
        store.private(out, folder=True)
        idx = store.record(store.locked(out / "index.json", verify), "ft92w_index")
        require(
            idx["schema"] == SCHEMA
            and idx["bank"] == suite
            and idx["geometry"] == pin
            and idx["name"] == name
            and encode(idx["source"]) == encode(source),
            "ft92w_identity",
        )
        engine = _engine(name, idx["engine"]["decoder"]["backend"])
        require(encode(idx["engine"]) == encode(engine), "ft92w_engine")
        reads = bank.adapter.bank._pin(idx["files"]["passes.json"])
        observed = store.record(
            store.locked(out / "passes.json", reads), "ft92w_passes"
        )
    inputs = base._inventory(root, suite, pin)
    before = list(inputs[-1])
    if verify is None:
        stamps = _runtime(root, name)
        try:
            engine, observed = _infer(root, name, inputs[-1])
        except Exception:
            raise Invalid("ft92w_decode") from None
        require(_runtime(root, name) == stamps, "ft92w_drift")
    files = base._outputs(source, suite, pin, name, engine, inputs, observed)
    index = store.record(files["index.json"], "ft92w_output")
    index["schema"] = SCHEMA
    files["index.json"] = encode(index)
    del inputs
    require(
        list(base._inventory(root, suite, pin)[-1]) == before and _source() == source,
        "ft92w_drift",
    )
    if verify is None:
        store.store_new(root, out, files)
        verify = sha(files["index.json"])
    vd._verify(out, verify, files)
    return verify


def run(root: Path, suite: str, pin: str, name: str, verify=None):
    try:
        return _run(root, suite, pin, name, verify)
    except (*BAD, ImportError, RuntimeError):
        raise Invalid("ft92w_input") from None


def main(argv=None):
    p = exp.Parser(description=__doc__, allow_abbrev=False)
    p.add_argument("root", type=Path)
    p.add_argument("suite", choices=tuple(bank.FOLDERS))
    p.add_argument("--geometry", required=True)
    p.add_argument("--name", choices=NAMES, required=True)
    p.add_argument("--verify")
    a = p.parse_args(argv)
    try:
        print(run(a.root, a.suite, a.geometry, a.name, a.verify))
    except (Invalid, OSError, subprocess.SubprocessError):
        print("FT92-W invalid", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
