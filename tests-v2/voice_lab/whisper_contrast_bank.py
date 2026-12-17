"""WLA2. Freeze synthetic contrasts twice, one private replica per invocation."""

from __future__ import annotations

from contextlib import contextmanager, redirect_stdout
import os
from pathlib import Path
import re
import signal
import sys

import experiment as exp
from experiment import Invalid, require
from hybrid_run import encode, sha
import polarity_corpus as vp
import profile_stage as stage
import whisper_contrast_text as text


PLAN = "fdcc336d842e4c012b2d9092e03614f642256ad1de6d5b8c464f382c8a9e9390"
GRID = "15057bd7f16183d2fccf15d4fd79607886ed77843f49178d1479815737393cd1"
CHECKS = "567ef199ab911fba55a3e2fa69479970c4d8d949722436bca573487efc602ba3"
OUTPUTS = ("wla2-pcm1", "wla2-pcm2")
REPORT = "run.json"


def _destination(root, out):
    require(out.parent == root and out.name in OUTPUTS, "wla2_destination")
    stage.private(root, folder=True)


def _source():
    require(exp.digest(exp.LAB / "WHISPER_CONTRAST.md") == PLAN, "wla2_protocol")
    files = (
        "whisper_contrast_text.py",
        "whisper_contrast_bank.py",
        "profile_stage.py",
        "boundary_audit.py",
        "fresh_bank.py",
        "hybrid_run.py",
        "speaker_reads.py",
    )
    return dict(
        plan_sha256=PLAN,
        vp1=vp.source(),
        runners={name: exp.digest(exp.LAB / name) for name in files},
    )


def _grid():
    examples, checks = text.grid()
    require(
        text.VOICES == vp.text.VOICES
        and text.PROFILES == vp.text.PROFILES
        and len(examples) == text.ROWS == len({e.key for e in examples})
        and sha(encode([e.identity() for e in examples])) == GRID
        and sha(encode(checks)) == CHECKS,
        "wla2_grid",
    )
    return examples, checks


def _report(meta, source, checks, rows):
    # Four distinct phrases share the reject label in each group. Only the two
    # mixes of the SAME utterance share one dry rendering and its exact length.
    lengths = {}
    for row in rows:
        pair = row["voice"], row["phrase"], row["role"]
        require(lengths.setdefault(pair, row["samples"]) == row["samples"], "wla2_pair")
    require(
        len({r["pcm_s16le_sha256"] for r in rows}) == text.ROWS == len(rows),
        "wla2_unique",
    )
    return encode(
        dict(
            schema="nexa-wla2-synthetic-training-v1",
            production_authorized=False,
            producer=meta,
            source=source,
            grid_sha256=GRID,
            inventory=checks,
            voices=vp.name_controls.voice_hashes(),
            speakers=text.VOICES,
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
            ),
            rows=sorted(rows, key=lambda r: r["id"]),
        )
    )


def _read(bank, pin, producer, *, collect):
    require(
        type(pin) is str
        and type(producer) is str
        and re.fullmatch("[0-9a-f]{64}", pin)
        and re.fullmatch("[0-9a-f]{40}", producer),
        "wla2_pins",
    )
    node = stage.private(bank, folder=True)
    raw = stage.locked(bank / REPORT, pin)
    try:
        meta = stage.record(raw, "wla2_report")["producer"]
        vp.check_producer(meta)
    except (KeyError, TypeError, AttributeError):
        raise Invalid("wla2_report") from None
    require(meta["git"] == producer, "wla2_producer")
    source = _source()
    examples, checks = _grid()
    files = {e.key + ".s16le": bank / (e.key + ".s16le") for e in examples}
    files[REPORT] = bank / REPORT
    vp.check_tree(bank, set(files))
    before = exp.stamps(files)
    records, clips = [], []
    for e in sorted(examples, key=lambda e: e.key):
        path = files[e.key + ".s16le"]
        stage.private(path)
        pcm = stage.read(path, 2 * vp.HIGH)
        records.append(vp.record(e, pcm))
        if collect:
            clips.append((e, pcm))
    vp.check_tree(bank, set(files))
    require(
        raw == _report(meta, source, checks, records)
        and stage.locked(bank / REPORT, pin) == raw
        and before == exp.stamps(files)
        and os.path.samestat(node, stage.private(bank, folder=True))
        and source == _source(),
        "wla2_changed",
    )
    return tuple(clips)


def verified(root: Path, out: Path, pin: str, producer: str) -> tuple:
    """Authenticate all rows before returning (Example, S16LE) in key order.

    A downstream commit may add a consumer. Check the original producer SHA
    and the local recipe and implementation, without opening voices or ORT.
    """
    try:
        _destination(root, out)
        return _read(out, pin, producer, collect=True)
    except (OSError, ValueError, TypeError, KeyError, AttributeError, OverflowError):
        raise Invalid("wla2_invalid") from None


def _assets(voices):
    stage.private(voices, folder=True)
    for name in vp.name_controls.voice_hashes():
        stage.private(voices / name)
    return vp.voice_assets(voices)


@contextmanager
def _offline():
    # As in VP1-D this is a dedicated, single-producer process.
    previous, safe = os.environ.copy(), exp.environment()
    mask = os.umask(0o077)
    try:
        os.environ.clear()
        os.environ.update(safe)
        yield
    finally:
        os.umask(mask)
        os.environ.clear()
        os.environ.update(previous)


def run(root: Path, voices: Path, out: Path, verify: str | None = None) -> str:
    _destination(root, out)
    require(voices == root / "assets" / "voices", "wla2_voice_location")
    if verify is not None:
        _read(out, verify, exp.source()["git"], collect=False)
        return verify
    with stage.pending(root, out) as work, _offline():
        source, meta = _source(), vp.producer()
        vp.check_producer(meta)
        examples, checks = _grid()
        paths, stamps = _assets(voices)
        # Keep VP1-D's progress lines out of the single-pin CLI response.
        with redirect_stdout(None):
            rows = vp.synthesize(work, paths, examples, {})
        raw = _report(meta, source, checks, rows)
        pin = sha(raw)
        stage.publish(work / REPORT, raw)
        _read(work, pin, meta["git"], collect=False)
        require(
            (paths, stamps) == _assets(voices)
            and meta == vp.producer()
            and source == _source(),
            "wla2_drift",
        )
    return pin


def main(argv=None):
    parser = exp.Parser(description=__doc__, allow_abbrev=False)
    for name in ("root", "voices", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--verify")
    args = parser.parse_args(argv)
    try:
        print(run(args.root, args.voices, args.out, args.verify))
    except (Exception, KeyboardInterrupt):
        print("wla2_invalid", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, exp.terminate)
    sys.exit(main())
