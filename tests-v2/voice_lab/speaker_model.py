"""KS1. Local CPU synthesis adapter for the fixed blind speaker bank."""

from __future__ import annotations

import os
import re
from importlib import metadata
from pathlib import Path

import numpy as np

import experiment as exp
from experiment import require
from fresh_bank import publish
from hybrid_run import encode, sha

MODEL = "hexgrad/Kokoro-82M"
REV = "f3ff3571791e39611d31c381e3a41a3af07b4987"
FILES = {
    "config.json": "5abb01e2403b072bf03d04fde160443e209d7a0dad49a423be15196b9b43c17f",
    "kokoro-v1_0.pth": "496dba118d1a58f5f3db2efc88dbdc216e0483fc89fe6e47ee1f2c53f18ad1e4",
    "voices/ef_dora.pt": "d9d69b0f8a2b87a345f269d89639f89dfbd1a6c9da0c498ae36dd34afcf35530",
    "voices/em_alex.pt": "5eac53f767c3f31a081918ba531969aea850bed18fe56419b804d642c6973431",
    "voices/em_santa.pt": "aa8620cb96cec705823efca0d956a63e158e09ad41aca934d354b7f0778f63cb",
}
PACKAGES = {
    "torch": "2.15.0+cpu",
    "kokoro": "0.9.4",
    "misaki": "0.9.4",
    "transformers": "5.24.1",
    "espeakng-loader": "0.2.4",
    "phonemizer-fork": "3.3.2",
    "numpy": "2.5.5",
    "scipy": "1.18.1",
}
ADAPTER = "83fd31ab50bdbc1b76bfa3bab17767240d78450c4cd5c513c8f237ff6f35f34c"


def front_end():
    # Include the packaged synthesizer, phonemizer and the native eSpeak
    # runtime and lexicons. Exclude interpreter caches and installer records.
    files = {}
    for package, root in (
        ("kokoro", "kokoro"),
        ("misaki", "misaki"),
        ("phonemizer-fork", "phonemizer"),
        ("espeakng-loader", "espeakng_loader"),
    ):
        dist = metadata.distribution(package)
        for entry in dist.files or ():
            if (
                entry.parts[0] != root
                or "__pycache__" in entry.parts
                or entry.suffix == ".pyc"
            ):
                continue
            path = Path(dist.locate_file(entry))
            if path.is_file():
                files[str(entry)] = exp.digest(path)
    return sha(encode(files))


def preflight(folder):
    require(folder == exp.outside(folder) and folder.is_dir(), "ks_model_path")
    # Check every file, including the voice packs, before calling torch.load.
    for name, pin in FILES.items():
        p = folder / name
        require(
            p.resolve() == p
            and p.is_file()
            and p.stat().st_nlink == 1
            and exp.digest(p) == pin,
            "ks_model_pin",
        )
    require(
        os.environ.get("CUDA_VISIBLE_DEVICES") == ""
        and all(
            os.environ.get(k) == "1"
            for k in (
                "HF_HUB_OFFLINE",
                "TRANSFORMERS_OFFLINE",
                "HF_HUB_DISABLE_TELEMETRY",
                "OMP_NUM_THREADS",
                "MKL_NUM_THREADS",
                "OPENBLAS_NUM_THREADS",
            )
        ),
        "ks_environment",
    )
    for package, version in PACKAGES.items():
        require(metadata.version(package) == version, "ks_packages")
    require(front_end() == ADAPTER, "ks_implementation")


def signal(result, text, vocab, resample):
    phones = result.phonemes
    require(
        result.graphemes == text
        and isinstance(phones, str)
        and 0 < len(phones) < 510
        # Kokoro's Spanish G2P preserves the opening question mark.
        # KModel omits this punctuation from input_ids. Do not rewrite
        # the source text or accept any unsupported speech symbol.
        and phones.count("¿") == text.count("¿")
        and any(p in vocab for p in phones)
        and all(p in vocab or p == "¿" for p in phones),
        "ks_phones",
    )
    raw = result.audio.numpy()
    require(
        raw.ndim == 1
        and raw.dtype == np.float32
        and 480 <= len(raw) <= 24000 * 15
        and np.isfinite(raw).all(),
        "ks_signal",
    )
    y = resample(raw, 2, 3)
    require(
        y.ndim == 1
        and y.dtype == np.float32
        and len(y) == (2 * len(raw) + 2) // 3
        and np.isfinite(y).all(),
        "ks_rate",
    )
    return y


def synthesizer(folder):
    preflight(folder)
    import torch
    from kokoro import KModel, KPipeline
    from scipy.signal import resample_poly

    require(torch.version.cuda is None, "ks_device")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    model = (
        KModel(
            repo_id=MODEL,
            config=str(folder / "config.json"),
            model=str(folder / "kokoro-v1_0.pth"),
        )
        .to("cpu")
        .eval()
    )
    pipe = KPipeline(lang_code="e", repo_id=MODEL, model=model, device="cpu")

    def render(voice, text, speed):
        key = f"voices/{voice}.pt"
        require(key in FILES and speed in (1.0, 1.10, 0.93), "ks_recipe")
        # Reset the excitation for every row, including repeated runs and
        # opposite orders. Keep spelling, pauses and the default Spanish G2P.
        with torch.inference_mode(), torch.random.fork_rng(devices=[]):
            torch.manual_seed(304)
            (result,) = pipe(
                text, voice=str(folder / key), speed=speed, split_pattern=None
            )
            return signal(result, text, model.vocab, resample_poly)

    return render


def run(root, out):
    import speaker_reserve as reserve

    require(
        out.parent == root
        and exp.outside(root) == root
        and re.fullmatch("ks1-[a-z0-9-]+", out.name)
        and not os.path.lexists(out),
        "ks_out",
    )
    folder = root / "ks1-tts"
    proof = out.with_suffix(".json")
    require(not os.path.lexists(proof), "ks_exists")
    initial = exp.source()
    pin = reserve.freeze(root, out, synthesizer(folder))
    preflight(folder)
    require(
        exp.source() == initial and exp.digest(out / "manifest.jsonl") == pin,
        "ks_changed",
    )
    data = encode(
        dict(
            schema="nexa-ks1-v1",
            synthetic_only=True,
            production_authorized_by_report=False,
            git=initial["git"],
            model=MODEL,
            revision=REV,
            artifacts=FILES,
            packages=PACKAGES,
            implementation=ADAPTER,
            seed=304,
            language="e",
            ignored_punctuation=["¿"],
            cpu_threads=1,
            resample_poly=[2, 3],
            manifest=pin,
        )
    )
    # A manifest is not a completion marker. Reopen every sealed WAV
    # after checking the renderer again, before issuing its sidecar.
    require(reserve.verify(root, out, pin) == pin, "ks_verification")
    publish(proof, data)
    require(exp.digest(proof) == sha(data), "ks_proof")
    return pin


def main(argv=None):
    p = exp.Parser(description=__doc__, allow_abbrev=False)
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args(argv)
    try:
        print(run(args.root, args.out))
    except Exception as exc:
        code = (
            exc.args[0] if isinstance(exc, exp.Invalid) and len(exc.args) == 1 else None
        )
        print(
            code
            if type(code) is str and re.fullmatch("ks[1]?_[a-z_]{1,36}", code)
            else "ks_generation_failed"
        )
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
