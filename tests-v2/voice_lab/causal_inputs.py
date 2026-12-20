"""FT56-V. Reproducible synthetic speech cuts, independent of command labels.

The same PCM is served in every engine. The ASR input for suffix _160
adds two silent frames at the left. Onset/end and coverage always refer
to the real interval before padding. Late fragments are never discarded.
"""

from pathlib import Path
import sys

import numpy as np
import causal_voice as voice
import causal_sweep as sweep
import experiment as exp
from experiment import Invalid, require
from hybrid_run import encode, sha
import initial_pair as originals
import profile_stage as stage
import voice_design_capture as capture
import voice_design_intervals as intervals
import voice_design_pass as vd

FOLDER = "ft56-intervals"
INDEX = "index.json"
PRESETS = {"short": (3, 6, 2), "pause": (6, 14, 4)}
VIEWS = ("native", "short", "pause")


def _load(root):
    files = [root / "rc54vd54c1" / (k + ".jsonl") for k in originals.VD]
    return intervals.inventory(root, *originals.PINS, files, originals.ORIGINAL)


def _measure(root, slots):
    # New recurrence for each input. The second synthesis is in the same
    # slot order as the first, so explicitly reverse the traversal as well.
    reader = voice.Reader(root / "assets" / "models")

    def read(slot):
        audio = slot[3]
        if audio is None:
            return None
        before = sha(audio)
        values = reader.peaks(audio)
        require(sha(audio) == before, "ft56v_mutation")
        return list(values)

    scores = [read(slot) for slot in slots]
    for slot, prior in zip(reversed(slots), reversed(scores), strict=True):
        require(encode(read(slot)) == encode(prior), "ft56v_nondeterministic")
    return scores


def _input(pcm, wave, span, pad):
    lo, hi, closed = span
    require(
        type(lo) is type(hi) is int
        and 0 <= lo < hi <= wave.size
        and type(closed) is bool,
        "ft56v_span",
    )
    samples = wave[lo:hi]
    if pad:
        samples = np.pad(samples, (2 * voice.FRAME, 0))
    return dict(start=lo, end=hi, closed=closed, key=vd._add(pcm, samples))


def views(inv, scores):
    """Bind slots to every crop. No control, partial or uncertain interval is skipped."""
    pcm = {}
    columns = {name + s: [] for name in VIEWS for s in ("", "_160")}
    require(
        len(inv.slots) == vd.SLOTS and type(scores) is list and len(scores) == vd.SLOTS,
        "ft56v_schedule",
    )
    for slot, values, event in zip(inv.slots, scores, inv.arms[0], strict=True):
        wave = slot[3]
        if wave is None:
            require(values is None and event is None, "ft56v_missing")
            for column in columns.values():
                column.append(None)
            continue
        require(
            type(values) is list
            and len(values) * voice.FRAME == wave.size
            and all(type(x) is float and 0 <= x <= 1 for x in values),
            "ft56v_values",
        )
        native = [
            (c["start"], c["end"], c["command_tail"] == "quiet") for c in event["clips"]
        ]
        spans = dict(native=native)
        for key, (lead, quiet, keep) in PRESETS.items():
            spans[key] = voice.intervals(
                values, lead=lead, quiet_frames=quiet, keep=keep
            )
        for name, parts in spans.items():
            for suffix in ("", "_160"):
                column = columns[name + suffix]
                column.append([_input(pcm, wave, p, bool(suffix)) for p in parts])
    half = vd.SLOTS // 2
    for column in [scores, *columns.values()]:
        require(encode(column[:half]) == encode(column[half:]), "ft56v_mirror")
    require(bool(pcm), "ft56v_empty")
    return pcm, columns


def _source():
    local = ("causal_voice", "causal_sweep", "causal_inputs", "initial_pair")
    return dict(
        files={name: exp.digest(exp.LAB / (name + ".py")) for name in local},
        worker=exp.digest(exp.ROOT / "workers/nexa-ml/src/nexa_ml/trial_voice.py"),
        # trial_voice._verified accepts only this exact export.
        vad=voice._worker()._MODEL_SHA,
        base=vd._code(),
    )


def _files(inv, scores, columns, pcm, source):
    report = sweep.report(inv, scores)
    files = {
        "scores.json": encode(dict(scores=scores)),
        "columns.json": encode(columns),
        "geometry.json": encode(report),
    }
    files[INDEX] = encode(
        dict(
            schema="nexa-synthetic-ft56v-v1",
            synthetic_only=True,
            production_authorized_by_report=False,
            physical_actions_measured=False,
            independent_validation=False,
            source=source,
            reference=originals.ORIGINAL,
            ledger=sha(encode(inv.proof)),
            presets=PRESETS,
            pad_samples=2 * voice.FRAME,
            frame=voice.FRAME,
            native_closed="command_tail_quiet",
            vad_closed="quiet_frames",
            unique=len(pcm),
            pcm_order=sha(encode(list(pcm))),
            files={n: sha(b) for n, b in files.items()},
        )
    )
    require(all(0 < len(b) <= stage.LIMIT for b in files.values()), "ft56v_size")
    return files


def load(root, verify):
    """Issue a new receipt, or reconstruct all crops using pinned VAD values."""
    stage.private(root, folder=True)
    folder = root / FOLDER
    if verify is None:
        require(not folder.exists() and not folder.is_symlink(), "ft56v_exists")
    else:
        stage.private(folder, folder=True)
        require(type(verify) is str and vd.PINS.fullmatch(verify), "ft56v_pin")
        doc = stage.record(stage.locked(folder / INDEX, verify), "ft56v_index")
        score_pin = doc["files"]["scores.json"]
        require(
            type(score_pin) is str and vd.PINS.fullmatch(score_pin), "ft56v_score_pin"
        )
    source = _source()
    inv = _load(root)
    if verify is None:
        scores = _measure(root, inv.slots)
    else:
        scores = stage.record(
            stage.locked(folder / "scores.json", score_pin), "ft56v_scores"
        )["scores"]
    pcm, columns = views(inv, scores)
    files = _files(inv, scores, columns, pcm, source)
    require(_source() == source, "ft56v_source")
    if verify is None:
        require(encode(inv.proof) == encode(_load(root).proof), "ft56v_drift")
        stage.store_new(root, folder, files)
        verify = sha(files[INDEX])
    vd._verify(folder, verify, files)
    return verify, inv, pcm, columns


def main(argv=None):
    p = exp.Parser(description=__doc__, allow_abbrev=False)
    p.add_argument("root", type=Path)
    p.add_argument("--verify")
    a = p.parse_args(argv)
    try:
        print(load(a.root, a.verify)[0])
    except (Invalid, OSError, *capture.BAD):
        print('{"error":"ft56v_invalid"}', file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
