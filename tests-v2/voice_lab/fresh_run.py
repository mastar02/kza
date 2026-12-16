"""Run the registered HF2 comparison on identical, previously sealed waveforms."""

from __future__ import annotations

import io
import json
import sys
import wave
from pathlib import Path

import experiment as exp
import fresh_bank as bankio
import fresh_wake as fw
import hybrid_run as runner
import mel_causal as lm
import wake_contrast as ref
from corpus import digest
from experiment import Invalid, require
from hybrid_run import encode, sha

WAVES = "bd62d737ea5817bc4553fe6d667ffdc6e1dc69b836ba87d8275e662618a92a44"
PIPER = "9ed3881664fcdd678ca62cd61871a87955141beced1a86a5ef5e3efc4a3c9ea0"
FROZEN = {
    "FRESH_SCORE.md": "6d19ae6637166fd008ed455b353c9cbb99abacd49a2fdf93c6a6b4b5e749365b",
    "fresh_score.py": "da74b0564fae39bccd657fb0a24b1768f1e803bf20914291e74c0f56f66fcffd",
    "fresh_bank.py": "5f90cb59e87b4a1a724d001b1487f8b6ac57f9710fce37d762ae06ba98aa155f",
    "FRESH_WAKE.md": bankio.PROTOCOL,
    "fresh_wake.py": "e7bfdca7d54a85cd9bd2462d869b4e5d262ed30b8dc91f41505362dec9475dbb",
    "hybrid_run.py": "02feef62d991357e8c6562a884f98bf7af14f224960bbd7082e2ac992ab0a776",
    "hybrid_wake.py": "d894143670e9b97519a2363705d58da08d7d3c52742a83857b65003e5353e60a",
    "mel_causal.py": "fb7acf882dca958c76cc1d4950e74f04075172640090cc39482ba5decb91dd2d",
    "wake_contrast.py": "33f72645c597ef44605469497d01443775a36ecd51b5f8cee981acc69cc6bd56",
}


def inventory(assets, weights, bank, seal):
    require(
        all(exp.outside(p) == p and p.resolve() == p for p in (assets, weights, bank)),
        "hf2_paths",
    )
    path = bank / "manifest.json"
    require(
        not path.is_symlink() and path.is_file() and path.stat().st_size < 2**20,
        "hf2_manifest",
    )
    raw = path.read_bytes()
    require(sha(raw) == seal, "hf2_seal")
    data = json.loads(raw)
    require(
        encode(data) == raw
        and isinstance(data, dict)
        and data.get("schema") == "nexa-fresh-bank-v1"
        and data.get("synthetic_only") is True
        and data.get("production_authorized_by_report") is False
        and data.get("calls") == 880
        and data.get("recipe") == fw.recipe()
        and sha(encode(data.get("waves"))) == WAVES
        and sha(encode(data.get("models"))) == PIPER,
        "hf2_sealed_inputs",
    )
    require(weights.is_file() and digest(weights) == runner.LM1, "hf2_model")
    source = ref.source()
    require(all(digest(exp.LAB / k) == v for k, v in FROZEN.items()), "hf2_program")
    source["hf2"] = {
        **FROZEN,
        "fresh_run.py": digest(exp.LAB / "fresh_run.py"),
    }
    files = {c.key: bank / (c.key + ".wav") for c in fw.grid()}
    require(
        len(files) == 512
        and set(files) == set(data["waves"])
        and set(bank.iterdir()) == {path, *files.values()},
        "hf2_files",
    )
    marks = exp.stamps(files)
    for k, p in files.items():
        require(
            p.is_file()
            and not p.is_symlink()
            and digest(p) == data["waves"][k]["sha256"],
            "hf2_wave_changed",
        )
    return source, ref.fixed_inputs(assets, False), data["waves"], marks


def signal(path, case, entry):
    import numpy as np

    require(not path.is_symlink() and path.is_file(), "hf2_wave")
    data = path.read_bytes()
    require(sha(data) == entry["sha256"], "hf2_file_changed")
    meta = entry["metadata"]
    with wave.open(io.BytesIO(data), "rb") as fp:
        require(
            (fp.getframerate(), fp.getnchannels(), fp.getsampwidth(), fp.getnframes())
            == (fw.HZ, 1, 2, meta["samples"]),
            "hf2_format",
        )
        raw = fp.readframes(meta["samples"])
    bankio.verify_signal(case, meta, raw)
    pcm = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    pcm.flags.writeable = False
    return pcm


def run(assets, weights, bank, seal):
    import numpy as np
    import onnxruntime as ort
    import fresh_score

    ort.disable_telemetry_events()
    state = inventory(assets, weights, bank, seal)
    source, (paths, pins, _), entries, _ = state
    front = ref.Stream(paths)
    head = ref.detector(paths[ref.REFERENCE])
    model = lm.loads(weights.read_bytes(), runner.LM1)
    cases, rows, series = {}, {}, {}
    for case in fw.grid():
        key = case.key
        entry = entries[key]
        samples = signal(bank / (key + ".wav"), case, entry)
        row, individual, p12_digest = runner.pair(samples, model, front, head)
        rows[key] = row
        cases[key] = entry["metadata"]
        series[key] = [p12_digest, individual["candidate_sha256"]]
    require(state == inventory(assets, weights, bank, seal), "hf2_change")
    result = fresh_score.summarize(cases, rows)
    require(
        result["production_authorized_by_report"] is False
        and result["opens_reserve"] is False,
        "hf2_not_a_gate",
    )
    result.update(
        bank={"manifest_sha256": seal, "waves_sha256": WAVES},
        source=source,
        models={**pins, "lm1": runner.LM1},
        rows=rows,
        frames=sum(r["frames"] for r in rows.values()),
        series_sha256=sha(encode(series)),
        runtime={
            "numpy": np.__version__,
            "onnxruntime": ort.__version__,
            "threads": 1,
            "provider": "CPUExecutionProvider",
        },
    )
    return result


def main(argv=None):
    p = exp.Parser(description=__doc__)
    for name in ("assets", "weights", "bank", "output"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--seal", required=True)
    args = p.parse_args(argv)
    try:
        out = exp.outside(args.output)
        require(
            out == args.output
            and not out.exists()
            and out.parent.is_dir()
            and not out.is_relative_to(args.bank),
            "hf2_output",
        )
        data = encode(run(args.assets, args.weights, args.bank, args.seal))
        bankio.publish(out, data)
        print(sha(data))
    except (
        Invalid,
        ValueError,
        KeyError,
        TypeError,
        RuntimeError,
        OSError,
        EOFError,
        wave.Error,
    ):
        print("hf2_run_failed", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
