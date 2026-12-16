"""AC4-S. Compare the worker's CPU activity summary with native synthetic QD7."""

from __future__ import annotations

import re
import stat
import sys
from pathlib import Path

import numpy as np

import experiment as exp
import trial_voice_parity_inputs as inputs
import trial_voice_parity_score as score
from corpus import FRAME, HZ
from experiment import Invalid, require
from fresh_bank import publish
from hybrid_run import encode, sha
from phase_repeat_inputs import parse


def running():
    return False


def evaluate(engine, pcm):
    # Expose this cut only. Keep all preparation and checks outside the clock.
    clip = pcm.copy()
    result, timing = score.timed(lambda: engine.evaluate(clip, stop=running))
    require(
        clip.shape == pcm.shape
        and clip.dtype == np.float32
        and clip.tobytes() == pcm.tobytes(),
        "ac4_changed_pcm",
    )
    return score.counts(result), timing


def measure(bank, factory, ort):
    memory = dict(before=score.memory())
    engine, setup = score.timed(lambda: factory(bank.models))
    session = (
        inputs.session(engine, ort)
        if getattr(engine, "_session", None) is not None
        else None
    )
    native = {}
    passes = [{}, {}]
    latencies = {key: [] for key in score.WINDOWS}
    grid = tuple(score.WINDOWS.items())
    cases = tuple(enumerate(bank.entries))
    for reverse, table in enumerate(passes):
        for i, entry in cases[::-1] if reverse else cases:
            pcm, activity = inputs.signal(bank, entry)
            for key, frames in grid[::-1] if reverse else grid:
                count = frames * FRAME
                if key == "tail_87":
                    segment = pcm[-count:]
                else:
                    segment = pcm[:count]
                    if not reverse:
                        native[i, key] = inputs.references(activity, frames)
                require(segment.size == count, "ac4_short")
                result, usage = evaluate(engine, segment)
                if "after_first" not in memory:
                    memory["after_first"] = score.memory()
                    opened = inputs.session(engine, ort)
                    require(session is None or opened is session, "ac4_reloaded")
                    session = opened
                require(engine._session is session, "ac4_reloaded")
                table[i, key] = result
                latencies[key].append(usage)
    memory["end"] = score.memory()
    require(inputs.session(engine, ort) is session, "ac4_backend")
    return score.parity(len(cases), native, passes), score.cost(
        setup, memory, latencies
    )


def report(source, bank, parity, costs):
    return dict(
        schema="nexa-synthetic-trial-voice-v1",
        synthetic_only=True,
        production_authorized=False,
        source=source,
        bank=bank.meta,
        settings=dict(
            provider="CPUExecutionProvider",
            intra=1,
            inter=1,
            frame_samples=FRAME,
            sample_rate=HZ,
            vad_min_f32=inputs.q3.F32(0.50),
            rms_min_f32=inputs.q3.F32(0.006),
            schedule=list(score.WINDOWS),
            frames=score.WINDOWS,
            hot_p99_limit_ns=score.LIMIT_NS,
        ),
        parity=parity,
        cost=costs,
        decision=score.decision(parity, costs, len(bank.entries)),
    )


def receipt(output, pin):
    require(
        re.fullmatch("[0-9a-f]{64}", pin)
        and stat.S_IMODE(output.lstat().st_mode) == 0o600,
        "ac4_receipt",
    )
    return inputs.checked(output, pin, 2**20)


def run(root, output, verify=None):
    require(
        root == exp.outside(root)
        and output.parent == root
        and output == exp.outside(output)
        and not output.is_symlink()
        and re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]{0,95}\.json", output.name)
        and (verify is not None or not output.exists()),
        "ac4_output",
    )
    saved = receipt(output, verify) if verify is not None else None
    bank = inputs.load(root)
    factory, ort = inputs.runtime()
    source = inputs.provenance(ort)
    if saved is not None:
        previous = parse(saved)
        require(
            encode(previous) == saved
            and previous["source"] == source
            and previous["bank"] == bank.meta,
            "ac4_origin",
        )
        score.validate(previous["cost"], len(bank.entries))
    parity, measured = measure(bank, factory, ort)
    # The sealed receipt authenticates timing. Recompute every decision using
    # its cost profile and freshly measured semantic parity, never a new p99.
    costs = previous["cost"] if saved is not None else measured
    raw = encode(report(source, bank, parity, costs))
    after = inputs.load(root)
    require(
        inputs.provenance(ort) == source
        and after.meta == bank.meta
        and after.stamps == bank.stamps,
        "ac4_changed",
    )
    if saved is not None:
        require(raw == saved, "ac4_mismatch")
    else:
        publish(output, raw)
    digest = sha(raw)
    require(receipt(output, digest) == raw, "ac4_publish")
    return digest


def main(argv=None):
    parser = exp.Parser(description=__doc__, allow_abbrev=False)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--verify")
    try:
        print(run(**vars(parser.parse_args(argv))))
        return 0
    except Invalid as exc:
        # The model and parser never need to print a waveform or a path.
        code = str(exc)
        print(
            code if re.fullmatch(r"[a-z0-9_]{1,64}", code) else "ac4_invalid",
            file=sys.stderr,
        )
    except Exception:
        print("ac4_incomplete", file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main())
