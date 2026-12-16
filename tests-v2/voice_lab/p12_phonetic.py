"""BA3-C. Whole synthetic WAVs only, with a frozen offline P12 and IPA contrast."""

from __future__ import annotations

import json
import os
import re
import sys
import time
import wave
from contextlib import suppress
from dataclasses import asdict
from pathlib import Path

import numpy as np

import ctc_crops as ipa
import experiment as exp
import fresh_run as hf
import fresh_score
import initial_ctc as ctc
import name_controls as names
import p12_phonetic_score as results
import wake_contrast as wake
import wake_contrast_v2 as padded
from experiment import require
from hybrid_run import encode, sha

PROTOCOL = "ac65afd5740d21db6252d8a734051c26bf32d123"
NAMES = "ctc-controls"
HF = "rc36hf2bank1/bank"
FIT = "rc24c-ipa/run.json"
EARLIER = "rc36hf2eval1/compare.json"
PINS = {
    FIT: "79da16b59a3b955c62f8e2972f5ad78a6061a6a98fa136ece19b0a2039bb7e6a",
    EARLIER: "b20e554471c186ecd73ccc5b1324313c6241b33d33731d5e3f3fa8c774de9205",
    NAMES
    + "/manifest.json": "38983081721c13b084cd6492dda8d7ff9251b50d0e3e135aae32be53bafc922c",
    NAMES
    + "/run.json": "2f14d0d8dd525aae7cdd45d8771d2eb5d004c6ebd5355f87be5d2a7b0172c456",
    HF
    + "/manifest.json": "cadc9492e9891a40a5838af03d57ea81cf983348545aa686d65f6c58232b81da",
}
SEQUENCE = "a4481b30788b8215a1689f2062e6cd64b4c9d6f38ae480563573bf9442b37cb8"


def _source():
    state = padded.source()
    require(
        all(exp.digest(exp.LAB / k) == v for k, v in hf.FROZEN.items()), "hf2_program"
    )
    state["program"] = {
        name: exp.digest(exp.LAB / name)
        for name in (
            *hf.FROZEN,
            "fresh_run.py",
            "ctc_crops.py",
            "p12_phonetic.py",
            "p12_phonetic_score.py",
            "P12_PHONETIC.md",
        )
    }
    return state


def _history(root):
    fit = json.loads(ctc.checked_bytes(root / FIT, PINS[FIT]))
    require(
        fit["schema"] == "nexa-ctc-crops-v1"
        and fit["stage"] == "done"
        and fit["status"] == "completed"
        and fit["synthetic_only"] is True
        and fit["production_authorized_by_report"] is False
        and fit["artifacts"] == ipa.PINS
        and encode(fit["fit"]["selected"]) == encode(asdict(results.RULE)),
        "frozen_ipa",
    )
    previous = fit["profiles"]["2"]["controls"]
    require(previous["pcm16_sequence_sha256"] == SEQUENCE, "pcm_order")
    baseline = json.loads(ctc.checked_bytes(root / EARLIER, PINS[EARLIER]))
    require(
        baseline["cases"] == 512
        and baseline["bank"]
        == dict(manifest_sha256=PINS[HF + "/manifest.json"], waves_sha256=hf.WAVES)
        and set(baseline["rows"]) == {c.key for c in hf.fw.grid()},
        "hf2_reference",
    )
    return previous["calibrated"], {
        k: (row["frames"], row["first"]["p12"]) for k, row in baseline["rows"].items()
    }


def _hf2(root):
    raw = ctc.checked_bytes(root / HF / "manifest.json", PINS[HF + "/manifest.json"])
    manifest = json.loads(raw)
    recipe = hf.fw.recipe()
    require(
        encode(manifest) == raw
        and manifest["schema"] == "nexa-fresh-bank-v1"
        and manifest["synthetic_only"] is True
        and manifest["production_authorized_by_report"] is False
        and manifest["recipe"] == recipe
        and manifest["calls"] == 880
        and sha(encode(manifest["waves"])) == hf.WAVES
        and sha(encode(manifest["models"])) == hf.PIPER
        and set(manifest["waves"]) == {c.key for c in hf.fw.grid()},
        "hf2_identity",
    )
    for case in hf.fw.grid():
        fresh_score._case(case, manifest["waves"][case.key]["metadata"], recipe)
    return manifest["waves"]


def _add_bank(paths, root, bank, rows):
    folder = root / bank
    metadata = {"manifest.json", "run.json"} if bank == NAMES else {"manifest.json"}
    require(
        folder.resolve() == folder
        and folder.is_dir()
        and {p.name for p in folder.iterdir()}
        == metadata | {key + ".wav" for key in rows},
        "inventory",
    )
    for name in metadata:
        path = folder / name
        require(
            path.is_file()
            and not path.is_symlink()
            and exp.digest(path) == PINS[bank + "/" + name],
            "metadata_changed",
        )
    for key, pin in rows.items():
        path = folder / (key + ".wav")
        require(key not in paths, "duplicate_inventory_key")
        require(
            path.is_file() and not path.is_symlink() and exp.digest(path) == pin,
            "wave_changed",
        )
        paths[key] = path


def _inventory(root):
    assets = root / "assets"
    front, pins, _ = wake.fixed_inputs(assets, False)
    phonetic = {name: assets / "ipa" / name for name in ipa.PINS}
    for name, path in phonetic.items():
        require(
            path == path.resolve()
            and path.is_file()
            and exp.digest(path) == ipa.PINS[name],
            "ipa_asset",
        )
    old = _history(root)
    controls = names.load_bank(root / NAMES, PINS[NAMES + "/manifest.json"])
    entries = _hf2(root)
    paths = {**front, **phonetic, **{k: root / k for k in PINS}}
    require(
        len(paths) == len(front) + len(phonetic) + len(PINS), "duplicate_inventory_key"
    )
    for bank, rows in (
        (NAMES, controls),
        (HF, {k: v["sha256"] for k, v in entries.items()}),
    ):
        _add_bank(paths, root, bank, rows)
    return (
        dict(source=_source(), p12=pins, ipa=ipa.PINS, references=PINS),
        exp.stamps(paths),
        (front, phonetic),
        (controls, entries),
        old,
    )


def _signals(root, controls, entries):
    for voice, ending, stem in names.grid():
        pack = names.read_pack(root / NAMES, controls, voice, ending, stem)
        for key, tag, view in names.layout():
            raw = pack[key]
            meta = results.named(stem + key, voice, ending, tag, view, len(raw) // 2)
            yield meta, raw
    for case in hf.fw.grid():
        entry = entries[case.key]
        raw = ctc.read_pcm(root / HF / (case.key + ".wav"), entry["sha256"])
        meta = entry["metadata"]
        hf.bankio.verify_signal(case, meta, raw)
        yield results.fresh(case, meta), raw


def _timer(fn, *args):
    cpu = time.process_time_ns()
    start = time.perf_counter_ns()
    value = fn(*args)
    return value, [time.perf_counter_ns() - start, time.process_time_ns() - cpu]


def _p12(raw, extra, stream, head):
    x = np.frombuffer(raw, dtype="<i2").astype(np.float32) / np.float32(32768)
    if extra:
        x = np.pad(
            x,
            (
                padded.LEAD * wake.FRAME,
                (-x.size) % wake.FRAME + padded.TAIL * wake.FRAME,
            ),
        )
    vectors = stream(x)
    if extra:
        vectors = vectors[padded.LEAD - wake.fit.WINDOW + 1 :]
    bits = []

    def tap(window):
        value = head(window)
        bits.append(int(np.float32(value).view(np.uint32)))
        return value

    first = wake.scan(vectors, tap)["first"]
    if first is not None and extra:
        first -= wake.fit.WINDOW - 1
    require(results.crossing(bits, len(raw) // 2, extra) == first, "scan_mismatch")
    return bits


def _engines(front, phonetic):
    import onnxruntime as ort

    ort.disable_telemetry_events()

    def load():
        return wake.Stream(front), wake.detector(front[wake.REFERENCE])

    (stream, head), p12 = _timer(load)
    details = {}
    engine, ctc_time = _timer(ipa.Engine, phonetic, 2, details)
    info = dict(runtime=details["runtime"], p12_load=p12, ipa_load=ctc_time)

    def observe(raw, extra):
        scores, wall = _timer(_p12, raw, extra, stream, head)
        evidence, cost = _timer(engine, raw)
        return dict(scores=scores, evidence=asdict(evidence), p12_ns=wall, ipa_ns=cost)

    return info, observe


def _check(root, out):
    require(
        root.is_absolute()
        and root == exp.outside(root)
        and root.is_dir()
        and out.parent == root
        and re.fullmatch("rc[0-9]+ba3c[a-z0-9-]+", out.name)
        and exp.outside(out) == out,
        "location",
    )


def _evaluate(root, state, saved=None):
    identity, _, models, banks, old = state
    if saved is None:
        info, observe = _engines(*models)
        previous = None
    else:
        info = saved["inference"]
        previous = iter(saved["rows"])
    results.check_runtime(info)
    tally = results.Summary()
    rows = []
    for meta, raw in _signals(root, *banks):
        if previous is None:
            observation = observe(raw, meta["bank"] == "names")
        else:
            stored = next(previous, None)
            require(type(stored) is dict, "missing_row")
            observation = stored["observation"]
        facts = tally.add(meta, raw, observation)
        rows.append(
            dict(
                case=meta, pcm_sha256=sha(raw), observation=observation, decision=facts
            )
        )
    require(previous is None or next(previous, None) is None, "extra_row")
    report = tally.finish(*old, SEQUENCE)
    require(state == _inventory(root), "inventory_changed")
    return dict(
        schema="nexa-p12-phonetic-v1",
        preregistration=PROTOCOL,
        **identity,
        rule=asdict(results.RULE),
        threshold_f32=wake.GATE_F32,
        lead=padded.LEAD,
        tail=padded.TAIL,
        p12_threads=1,
        inference=info,
        rows=rows,
        summary=report,
        synthetic_only=True,
        causal_confirmation=False,
        opens_reserve=False,
        production_authorized_by_report=False,
    )


def run(root: Path, out: Path):
    _check(root, out)
    require(not out.exists() and not out.is_symlink(), "new_output_required")
    data = encode(_evaluate(root, _inventory(root)))
    out.mkdir(mode=0o700)
    path = out / "report.json"
    try:
        hf.bankio.publish(path, data)
        require(exp.digest(path) == sha(data), "publication")
    except BaseException:
        # Remove only the newly-created empty directory. Never unlink
        # another writer's file or a report that needs investigation.
        with suppress(OSError):
            out.rmdir()
        raise
    return sha(data)


def load_verified(root: Path, out: Path, seal: str):
    _check(root, out)
    path = out / "report.json"
    require(
        out.is_dir()
        and out.stat().st_mode & 0o777 == 0o700
        and set(out.iterdir()) == {path}
        and path.is_file()
        and path.resolve() == path
        and path.stat().st_nlink == 1
        and path.stat().st_mode & 0o777 == 0o600
        and 0 < path.stat().st_size < 16 * 2**20
        and re.fullmatch("[0-9a-f]{64}", seal),
        "invalid_report",
    )
    raw = ctc.checked_bytes(path, seal)
    saved = json.loads(raw)
    require(
        type(saved) is dict
        and type(saved.get("rows")) is list
        and len(saved["rows"]) == 1040,
        "invalid_rows",
    )
    report = _evaluate(root, _inventory(root), saved)
    require(encode(report) == raw and exp.digest(path) == seal, "changed_report")
    return report


def main(argv=None):
    parser = exp.Parser(description=__doc__, allow_abbrev=False)
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--verify", metavar="SHA256")
    args = parser.parse_args(argv)
    try:
        if args.verify is None:
            print(run(args.root, args.out))
        else:
            load_verified(args.root, args.out, args.verify)
    except (
        exp.Invalid,
        OSError,
        ValueError,
        TypeError,
        RuntimeError,
        KeyError,
        IndexError,
        OverflowError,
        ImportError,
        EOFError,
        wave.Error,
    ):
        print("BA3-C: invalid input or incomplete experiment", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    raise SystemExit(main())
