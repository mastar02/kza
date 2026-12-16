"""QD6. Continuous warm histories, fixed tone transitions and matched controls."""

from __future__ import annotations

import json
import os
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import NamedTuple

import numpy as np

import experiment as exp
import quiet_tones as t
from corpus import FRAME
from experiment import require
from quiet_replay import sealed

PROTOCOL = "56b98e8af81f921fe45618438b9cccba7aa6832e"
QD5 = "674717ecf7ff4678811a6d40f96467c3603af36a7df882f4350f7dd1f351b01e"
HISTORY, AFTER, FADE = 64, 72, 8
N = HISTORY + AFTER
START = HISTORY * FRAME
FLOORS = {"zero": 0, "white": 12, "mains": 12}
BELOW = {1000: 733, 3000: 2700, 7050: 6000}
KINDS = ("seen", "neighbor", "shift")
EDGES = ("step", "fade")
PENDING = {"vad": 0, **{k: w - 1 for k, w in t.q.WINDOWS.items()}}


def source():
    src = t.source()
    for key in (
        "tests-v2/voice_lab/quiet_onsets.py",
        "tests-v2/voice_lab/QUIET_ONSETS.md",
        "crates/nexa-audiod/src/signal_watchdog.rs",
    ):
        src["runners"][key] = exp.digest(exp.ROOT / key)
    return src


def baseline(path, src):
    """Use only the sealed experiment, including its A highs and all negatives."""
    old = sealed.parse(sealed.pinned(path, QD5))
    require(
        old["schema"] == "nexa-quiet-tones-v1"
        and old["state"] == "complete"
        and old["preregistration"] == t.PROTOCOL
        and old["gates"] == t.GATES
        and old["runtime"]["onnxruntime"] == t.ORT
        and old["runtime"]["numpy"] == np.__version__,
        "qd6_reference",
    )
    for name in (
        "quiet_tones.py",
        "QUIET_TONES.md",
        "quiet_memory.py",
        "quiet_floor.py",
        "wake_signal.py",
        "wake_contrast.py",
        "mic_masks_signal.py",
    ):
        key = "tests-v2/voice_lab/" + name
        require(old["source"]["runners"][key] == src["runners"][key], "qd6_runner")
    restored = t.measure(saved=old["rows"])
    require(
        t.q.digest(restored) == old["measurements_sha256"]
        and all(sealed.encode(old[k]) == sealed.encode(v) for k, v in restored.items()),
        "qd6_reference_scores",
    )
    cold = {t.Scene(**r["scene"]): r for r in restored["rows"]}
    return cold, old["runtime"]


def initial(row, head):
    return row["events"][head]["arms"]["A"]["bands"]["all"]["first"]


def positives(cold):
    tones = [s for s, r in cold.items() if initial(r, "primary") is not None]
    require(
        len(tones) == 22
        and {s.hz for s in tones} == set(BELOW)
        and all(
            16 <= initial(cold[s], "primary") <= 18
            and initial(cold[s], "probe") is None
            and initial(cold[s._replace(hz=BELOW[s.hz])], "primary") is None
            for s in tones
        ),
        "qd6_selection",
    )
    return tones


class Case(NamedTuple):
    kind: str
    background: str
    edge: str
    original: t.Scene | None

    @property
    def tone(self):
        if self.kind == "background":
            return t.Scene(0, FLOORS[self.background], self.background, 0)
        s = self.original
        if self.kind == "shift":
            return s._replace(hz=s.hz + 37)
        if self.kind == "neighbor":
            return s._replace(hz=BELOW[s.hz])
        return s

    @property
    def ramp(self):
        return FADE if self.edge == "fade" else 0


def grid(tones):
    cases = [Case("background", k, "none", None) for k in FLOORS]
    cases.extend(Case("long", "tone", "none", s) for s in tones)
    cases.extend(
        Case(k, b, e, s) for s in tones for k in KINDS for b in FLOORS for e in EDGES
    )
    require(len(cases) == len(set(cases)) == 421, "qd6_grid")
    return cases


def backgrounds():
    return {k: t.q.qf.waveform(k, level)[: N * FRAME] for k, level in FLOORS.items()}


def mixture(case, floors):
    if case.kind == "background":
        return floors[case.background]
    tone = t.waveform(case.tone)
    if case.kind == "long":
        return np.resize(tone, N * FRAME)
    base = floors[case.background]
    wave = base.copy()
    wave[START:] = tone[: AFTER * FRAME]
    count = case.ramp * FRAME
    if count:
        w = np.sin(np.pi * np.arange(count, dtype=np.float64) / (2 * (count - 1))) ** 2
        section = slice(START, START + count)
        blend = np.rint(base[section] * (1 - w) + tone[:count] * w)
        require(np.all(np.abs(blend) < 32768), "qd6_clip")
        wave[section] = blend.astype("<i2")
    return wave


def infer_one(pcm, model):
    # No splice, reset or artificial lead between background and tone.
    vad, stream, heads = model
    pin = t.q.qf._sha(pcm)
    bits = t.vad.silero(vad, pcm)
    run = t.q.scan(pcm, stream, heads)
    require(run.frames == N and run.pcm_sha256 == pin, "qd6_consumption")
    trace = {"vad": np.asarray(bits, dtype="<u4").tobytes().hex()}
    for head, values in run.scores.items():
        cut = PENDING[head]
        require(values[:cut] == [None] * cut, "qd6_pending")
        trace[head] = np.asarray(values[cut:], dtype="<f4").tobytes().hex()
    return trace


def decode(trace, n=N):
    require(type(trace) is dict and trace.keys() == PENDING.keys(), "qd6_trace_keys")
    result = {}
    for key, start in PENDING.items():
        raw = trace[key]
        require(
            type(raw) is str
            and len(raw) == (n - start) * 8
            and re.fullmatch("[0-9a-f]+", raw),
            "qd6_trace_format",
        )
        scores = np.frombuffer(bytes.fromhex(raw), dtype="<f4")
        require(np.all((0 <= scores) & (scores <= 1)), "qd6_range")
        result[key] = np.pad(scores, (start, 0))
    return result


def check_cold(row, signal, scores):
    trace = row["trace"]
    cold = decode({"vad": trace["vad"], **trace["A"]}, t.FRAMES)
    require(
        t.q.qf._sha(signal[: t.SAMPLES]) == row["s16"]
        and all(scores[k][: t.FRAMES].tobytes() == cold[k].tobytes() for k in PENDING),
        "qd6_cold_control",
    )


def check_transition(case, signal, scores, floor, control, references):
    require(
        signal[:START].tobytes() == floor[:START].tobytes()
        and all(
            scores[k][:HISTORY].tobytes() == control[k][:HISTORY].tobytes()
            for k in PENDING
        ),
        "qd6_history",
    )
    if case.tone not in references:
        require(
            case.kind == "shift" and case.background == "zero" and case.edge == "step",
            "qd6_reference_order",
        )
        references[case.tone] = {k: scores[k][HISTORY:] for k in t.GATES}
    pure = case.ramp * FRAME
    tone = t.waveform(case.tone)
    require(
        signal[START + pure :].tobytes() == tone[pure : AFTER * FRAME].tobytes(),
        "qd6_tone",
    )
    for key in t.GATES:
        first = case.ramp + t.q.BOUND[key] - 1
        require(
            scores[key][HISTORY + first :].tobytes()
            == references[case.tone][key][first:AFTER].tobytes(),
            "qd6_convergence",
        )


def positions(mask):
    return (np.flatnonzero(mask[HISTORY:]) + 1).tolist()


def frozen_at(signal):
    blocks = signal.reshape(N, FRAME)
    same = np.all(blocks[:-1] == blocks[1:], axis=1)
    clock = np.arange(N)
    lengths = clock + 1 - np.maximum.accumulate(np.where(np.r_[True, ~same], clock, 0))
    return t.first(lengths >= 75)


def signal_levels(pcm, activity):
    rms = np.sqrt(t.energy(pcm) / FRAME).astype("<f4")
    valid = (rms <= np.float32(0.004)) & (activity < np.float32(0.20))
    clock = np.arange(1, N + 1)
    run = clock - np.maximum.accumulate(np.where(valid, 0, clock))
    return rms, run


def profile(scores, threshold, memory, quiet):
    high = scores >= np.float32(threshold)
    previous = np.r_[False, high[:-1]]
    rising = high & ~previous
    clock = np.arange(1, N + 1)
    under = clock - np.maximum.accumulate(np.where(high, clock, 0))
    stable = clock >= HISTORY + memory
    return dict(
        first=t.first(high),
        before=int(high[:HISTORY].sum()),
        carried=bool(high[HISTORY] and previous[HISTORY]),
        highs=positions(high),
        rises=positions(rising),
        rises_after32=positions(rising & (np.r_[0, under[:-1]] >= 32)),
        high_low15=positions(high & (quiet >= 15)),
        rise_low15=positions(rising & (quiet >= 15)),
        high_low26=positions(high & (quiet >= 26)),
        after_memory=positions(high & stable),
        rises_after_memory=positions(rising & stable),
        peak_after=float(scores[HISTORY:].max()),
    )


def events(case, signal, pcm, scores, control):
    rms, quiet = signal_levels(pcm, scores["vad"])
    freeze = frozen_at(signal)
    info = {
        head: profile(scores[head], gate, t.q.BOUND[head] + case.ramp, quiet)
        for head, gate in t.GATES.items()
    }
    first = info["primary"]["first"]
    is_treatment = case.kind in KINDS
    control_high = is_treatment and bool(
        (control["primary"] >= np.float32(t.GATES["primary"])).any()
    )
    new = bool(is_treatment and first and first > HISTORY and not control_high)
    witness = bool(
        new
        and quiet[first - 1] >= 15
        and info["probe"]["first"] is None
        and (freeze is None or freeze > first)
    )
    level = (
        None
        if first is None
        else dict(
            rms=float(rms[first - 1]),
            vad=float(scores["vad"][first - 1]),
            run=int(quiet[first - 1]),
        )
    )
    return dict(
        **info,
        first_level=level,
        freeze_at=freeze,
        control_high=control_high,
        new=new,
        new_low15=bool(new and quiet[first - 1] >= 15),
        new_low26=bool(new and quiet[first - 1] >= 26),
        witness=witness,
        settled=bool(witness and first - HISTORY >= t.q.BOUND["primary"] + case.ramp),
        rms_f32le=rms.tobytes().hex(),
    )


def summarize(rows):
    counts = defaultdict(Counter)
    witnesses = defaultdict(list)
    for row in rows:
        e = row["events"]
        case = row["case"]
        kind = case["kind"]
        if e["witness"]:
            witnesses[kind].append(case)
        out = dict(waves=1, freeze=int(e["freeze_at"] is not None))
        for metric in (
            "new",
            "control_high",
            "new_low15",
            "new_low26",
            "witness",
            "settled",
        ):
            out[metric] = int(e[metric])
        for head in t.GATES:
            p = e[head]
            out[head + "_early"] = int(p["before"] > 0)
            out[head + "_carried"] = int(p["carried"])
            for key in (
                "highs",
                "rises",
                "rises_after32",
                "high_low15",
                "rise_low15",
                "high_low26",
                "after_memory",
                "rises_after_memory",
            ):
                out[head + "_" + key] = len(p[key])
                out[head + "_" + key + "_waves"] = int(bool(p[key]))
        labels = ["all", kind]
        if kind in KINDS:
            labels.extend(
                [
                    "transitions",
                    kind + "/" + case["edge"],
                    kind + "/" + case["background"],
                    kind + "/hz/" + str(case["tone"]["hz"]),
                    kind + "/level/" + str(case["tone"]["level"]),
                    kind + "/" + case["tone"]["profile"],
                ]
            )
        for label in labels:
            counts[label].update(out)
    criteria = {}
    for kind in KINDS:
        selected = [w for w in witnesses[kind] if w["background"] != "zero"]
        frequencies = sorted({w["origin_hz"] for w in selected})
        backgrounds = sorted({w["background"] for w in selected})
        criteria[kind] = dict(
            origins=frequencies,
            backgrounds=backgrounds,
            warm_pattern=len(frequencies) >= 2
            and set(backgrounds) == {"white", "mains"},
            witnesses=witnesses[kind],
        )
    return dict(
        groups={name: dict(summary) for name, summary in counts.items()},
        criteria=criteria,
        native_start_measured=False,
        independent_repeat_required=True,
    )


def campaign(cold, *, model=None, saved=None):
    cases = grid(positives(cold))
    require(
        (model is not None and saved is None)
        or (model is None and type(saved) is list and len(saved) == len(cases)),
        "qd6_mode",
    )
    floors = backgrounds()
    controls = {}
    references = {}
    rows = []
    for i, case in enumerate(cases):
        signal = mixture(case, floors)
        require(
            signal.dtype == np.dtype("<i2") and signal.shape == (N * FRAME,),
            "qd6_samples",
        )
        pcm = signal.astype("<f4") / np.float32(32768)
        pcm.setflags(write=False)
        trace = infer_one(pcm, model) if saved is None else saved[i]["trace"]
        scores = decode(trace)
        if case.kind in KINDS:
            if case.kind != "shift" and case.tone not in references:
                archived = cold[case.tone]["trace"]
                references[case.tone] = decode(
                    {"vad": archived["vad"], **archived["A"]}, t.FRAMES
                )
            check_transition(
                case,
                signal,
                scores,
                floors[case.background],
                controls[case.background],
                references,
            )
        else:
            check_cold(cold[case.tone], signal, scores)
            if case.kind == "background":
                controls[case.background] = scores
        event = events(case, signal, pcm, scores, controls.get(case.background))
        row = dict(
            case=dict(
                kind=case.kind,
                background=case.background,
                edge=case.edge,
                tone=case.tone._asdict(),
                origin_hz=case.original.hz if case.original else None,
            ),
            s16=t.q.qf._sha(signal),
            pcm=t.q.qf._sha(pcm),
            events=event,
            trace=trace,
        )
        if saved is not None:
            require(sealed.encode(row) == sealed.encode(saved[i]), "qd6_saved_row")
        rows.append(row)
    return dict(
        rows=rows,
        unique_s16=len({r["s16"] for r in rows}),
        frames=N * len(rows),
        calls_onnx=(
            N * 2 + sum(N - PENDING[k] for k in t.GATES) + N * FRAME // t.vad.CHUNK
        )
        * len(rows),
        **summarize(rows),
    )


def infer(assets, silero, cold, runtime):
    import onnxruntime as ort
    from onnxruntime.capi import onnxruntime_pybind11_state

    binding = Path(onnxruntime_pybind11_state.__file__).resolve(strict=True)
    require(
        ort.__version__ == t.ORT and exp.digest(binding) == runtime["binding_sha256"],
        "qd6_ort",
    )
    ort.disable_telemetry_events()
    _, stream, heads, _, _, _ = t.q.qf.load_models(assets)
    model = t.q.qf.contrast.session(silero), stream, heads
    result = campaign(cold, model=model)
    require(exp.digest(binding) == runtime["binding_sha256"], "qd6_binding")
    return result


def execute(args):
    assets, reference, target = map(
        sealed.external, (args.assets, args.qd5, args.report)
    )
    require(
        assets.is_dir()
        and reference.is_file()
        and target.parent.is_dir()
        and not target.is_relative_to(assets)
        and target != reference
        and (args.verify is not None or not target.exists()),
        "qd6_paths",
    )
    src = source()
    cold, runtime = baseline(reference, src)
    pins, silero = t.models(assets)
    files = {p.name: p for p in pins}
    stamps = exp.stamps(files)
    require(runtime["models"] == {p.name: s for p, s in pins.items()}, "qd6_models")
    if args.verify is None:
        result = infer(assets, silero, cold, runtime)
    else:
        old = sealed.pinned(target, args.verify)
        result = campaign(cold, saved=sealed.parse(old)["rows"])
    report = dict(
        schema="nexa-quiet-onsets-v1",
        state="complete",
        preregistration=PROTOCOL,
        qd5_sha256=QD5,
        source=src,
        qd5_runtime=runtime,
        synthetic_only=True,
        actions_measured=False,
        production_authorized_by_report=False,
        history=HISTORY,
        after=AFTER,
        gates=t.GATES,
        measurements_sha256=t.q.digest(result),
        **result,
    )
    require(
        src == source()
        and t.models(assets)[0] == pins
        and exp.stamps(files) == stamps
        and exp.digest(reference) == QD5,
        "qd6_changed",
    )
    if args.verify is None:
        digest = sealed.save(target, report)
    else:
        digest = args.verify
        require(
            sealed.pinned(target, digest) == old == sealed.encode(report),
            "qd6_saved_report",
        )
    return dict(
        sha256=digest,
        measurements_sha256=report["measurements_sha256"],
        calls_onnx=report["calls_onnx"],
        new={k: report["groups"][k]["new"] for k in KINDS},
        witnesses={k: report["groups"][k]["witness"] for k in KINDS},
        warm_pattern={k: report["criteria"][k]["warm_pattern"] for k in KINDS},
    )


def main(argv=None):
    parser = exp.Parser(description=__doc__, allow_abbrev=False)
    for name in ("assets", "qd5", "report"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--verify", metavar="REPORT_SHA256")
    args = parser.parse_args(argv)
    old = os.umask(0o077)
    try:
        print(json.dumps(execute(args), sort_keys=True, allow_nan=False))
        return 0
    except exp.Invalid as error:
        print(str(error), file=sys.stderr)
    except Exception:
        print("qd6_invalid_input", file=sys.stderr)
    finally:
        os.umask(old)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
