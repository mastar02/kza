"""WN5-X2. Make two private synthetic training replicas, or authenticate the pair."""

from __future__ import annotations

from contextlib import redirect_stdout
from itertools import groupby
from pathlib import Path
import re
import signal
import sys

import experiment as exp
from experiment import Invalid, require
from hybrid_run import encode, sha
import profile_stage as stage
import wake_complete_bank_text as text
import wake_sequence_pairs as wn2

base = wn2.base
vp = base.vp
Example = text.Example
OUTPUTS = ("wn5-pcm1", "wn5-pcm2")
SCIPY = "1.18.1"


def _source():
    names = (
        "wake_complete_bank",
        "wake_complete_bank_text",
        "wake_address_bank_signal",
        "fresh_wake",
        "addressed_bank",
        "wake_sequence_pairs",
    )
    return dict(
        plan_sha256=text.PLAN,
        wla2=base._source(),
        wn4_plan=text.held.PLAN,
        ba15_plan=text.held.ba15.PROTOCOL,
        runners={n + ".py": exp.digest(exp.LAB / (n + ".py")) for n in names},
    )


def _producer(meta):
    vp.check_producer(meta)
    require(meta["versions"]["scipy"] == SCIPY, "wn5_scipy")


def _report(meta, source, checks, rows):
    return encode(
        dict(
            schema="nexa-wn5-complete-training-v2",
            synthetic_only=True,
            independent_validation=False,
            production_authorized=False,
            producer=meta,
            source=source,
            inventory=checks,
            voices=vp.name_controls.voice_hashes(),
            speakers=[spec[:2] for spec in text.wla.VOICES],
            signal=dict(
                hz=vp.HZ,
                channels=1,
                encoding="S16LE",
                margin_samples=vp.MARGIN,
                min_samples=vp.LOW,
                max_samples=vp.HIGH,
                provider="CPUExecutionProvider",
                intra_threads=1,
                inter_threads=1,
                noise_scale=0,
                noise_w_scale=0,
                length_scales=text.SCALES,
            ),
            rows=rows,
        )
    )


def _read(folders, pin, producer):
    source = _source()
    examples, checks = text.grid()
    names = {e.key + ".s16le" for e in examples} | {base.REPORT}
    before = wn2._stamps(folders, names)
    raw = stage.locked(folders[0] / base.REPORT, pin)
    require(
        all(stage.locked(f / base.REPORT, pin) == raw for f in folders[1:]),
        "wn5_replica",
    )
    meta = stage.record(raw, "wn5_report")["producer"]
    _producer(meta)
    require(meta["git"] == producer, "wn5_producer")
    clips, rows, lengths, seen = [], [], {}, set()
    for e in examples:
        name = e.key + ".s16le"
        pcm = stage.read(folders[0] / name, 2 * vp.HIGH)
        require(
            all(stage.read(f / name, 2 * vp.HIGH) == pcm for f in folders[1:]),
            "wn5_replica",
        )
        rows.append(vp.record(e, pcm))
        pair = (e.voice, e.group, e.role)
        require(lengths.setdefault(pair, len(pcm)) == len(pcm), "wn5_duration")
        hashes = wn2._hashes(pcm)
        require(seen.isdisjoint(hashes), "wn5_duplicate")
        seen.update(hashes)
        clips.append((e, pcm))
    require(
        raw == _report(meta, source, checks, rows)
        and before == wn2._stamps(folders, names)
        and source == _source(),
        "wn5_changed",
    )
    return tuple(clips)


def verified(root: Path, pin: str, producer: str) -> tuple[tuple[Example, bytes], ...]:
    """Require both sealed replicas. No Piper, assets or original WN2 bank needed."""
    require(
        type(pin) is str
        and re.fullmatch("[a-f0-9]{64}", pin)
        and type(producer) is str
        and re.fullmatch("[a-f0-9]{40}", producer),
        "wn5_pins",
    )
    try:
        stage.private(root, folder=True)
        return _read(tuple(root / name for name in OUTPUTS), pin, producer)
    except (OSError, ValueError, TypeError, KeyError, AttributeError, OverflowError):
        raise Invalid("wn5_invalid") from None


def _synthesize(work, paths, examples):
    import onnxruntime as ort

    ort.disable_telemetry_events()
    rows = []
    # The Piper callable fixes length_scale on construction. Keep just one
    # live engine for each contiguous block and never reorder a contrast.
    for (v, speed), batch in groupby(examples, key=lambda e: (e.voice, e.length_scale)):
        name, speaker, _ = text.wla.VOICES[v]
        synth = vp.contrast.voice(paths, (name, speaker, speed))
        for line, pair in groupby(batch, key=lambda e: e.line):
            near, far = pair
            require(
                (near.profile, far.profile) == text.vp.PROFILES
                and near.pause_ms == far.pause_ms,
                "wn5_pair",
            )
            spoken = vp.speech(line, near.pause_ms, synth)
            for e in (near, far):
                pcm = vp.mix(e, spoken)
                rows.append(vp.record(e, pcm))
                with (work / (e.key + ".s16le")).open("xb") as stream:
                    stream.write(pcm)
        del synth
    return rows


def run(root: Path, replica: int) -> str:
    require(type(replica) is int and replica in (1, 2), "wn5_replica")
    voices = root / "assets" / "voices"
    with stage.pending(root, root / OUTPUTS[replica - 1]) as work, base._offline():
        source, meta = _source(), vp.producer()
        _producer(meta)
        examples, checks = text.grid()
        paths, stamps = base._assets(voices)
        with redirect_stdout(None):
            rows = _synthesize(work, paths, examples)
        raw = _report(meta, source, checks, rows)
        pin = sha(raw)
        stage.publish(work / base.REPORT, raw)
        _read((work,), pin, meta["git"])
        require(
            meta == vp.producer()
            and (paths, stamps) == base._assets(voices)
            and source == _source(),
            "wn5_drift",
        )
    return pin


def main(argv=None):
    parser = exp.Parser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--producer")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--replica", type=int, choices=(1, 2))
    mode.add_argument("--verify")
    args = parser.parse_args(argv)
    try:
        if args.verify is not None:
            verified(args.root, args.verify, args.producer)
            print(args.verify)
        else:
            require(args.producer is None, "wn5_producer")
            print(run(args.root, args.replica))
    except (Exception, KeyboardInterrupt):
        print("wn5_invalid", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, exp.terminate)
    sys.exit(main())
