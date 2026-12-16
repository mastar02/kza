"""SM1: read one sealed synthetic group, without running a decoder or scoring."""

from __future__ import annotations

import hashlib
import io
import math
import os
import re
import stat
import wave
from pathlib import Path

import numpy as np

import experiment as exp
import light_losses_inputs as history
import measure
import phase_repeat_inputs as strict
import rebind_reads as binder
import recognize
from corpus import FRAME, HZ
from experiment import Invalid, require
from verifier_io import BANKS, INPUTS

GROUPS = ("bounds", "tune", "guard", "holdout")
BOUNDS_READS = "5ad815b842b4769d8cb5b4d40a3ae9714e3b7b1c8a068d42dddbf819b6541848"
BOUNDS_META = "392f9457acb95a46c269d501cd8c22c7262fd2076251dca61c81dfb87dceb4ae"
BOUND_OPTIONS = dict(
    engine="turbo",
    beam=5,
    chunk=160,
    device="cuda",
    precision="float16",
    hints=False,
    pad=0,
    vad=False,
)
CASE = set(
    "schema id split text expected request action named room voice voice_sha256 "
    "length_scale speaker profile seed sha256 onset end pause_ms samples clipped".split()
)
EVENT = set(
    "id sha256 clips frames trace threshold detected dropped guard incomplete "
    "max_wake_ms no_speech peak secondary selected".split()
)
CLIP = set(
    "command_tail end kind leading_speech_cut rms score shadow shadow_ms solo start".split()
)
META = set(
    "capture device git gpu_sample_max_mib load_ms manifest mode options packages "
    "rows rss_sample_max_mib runner".split()
)


def _stamp(s):
    return s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns


class _Files:
    """Bind the exact opened inode, contents and final directory entry."""

    def __init__(self):
        self.seals = {}

    def bind(self, path, pin):
        require(path.is_absolute() and exp.outside(path) == path, "sm1_location")
        s = path.lstat()
        require(
            stat.S_ISREG(s.st_mode) and s.st_nlink == 1 and 0 < s.st_size <= 32 * 2**20,
            "sm1_file",
        )
        stamp = _stamp(s)
        require(
            self.seals.setdefault(path, (pin, stamp)) == (pin, stamp), "sm1_replaced"
        )
        return s

    def read(self, path, pin):
        s = self.bind(path, pin)
        stamp = _stamp(s)
        with os.fdopen(
            os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK), "rb"
        ) as f:
            require(_stamp(os.fstat(f.fileno())) == stamp, "sm1_open")
            data = f.read(s.st_size + 1)
            require(_stamp(os.fstat(f.fileno())) == stamp, "sm1_during_read")
        require(
            _stamp(path.lstat()) == stamp
            and len(data) == s.st_size
            and hashlib.sha256(data).hexdigest() == pin,
            "sm1_changed",
        )
        return data

    def verify(self):
        for path, (pin, _) in self.seals.items():
            self.read(path, pin)
        # The first descriptors must still be the same after hashing the
        # last WAV. Reading never changes the stamps we compare.
        for path, (pin, _) in self.seals.items():
            self.bind(path, pin)


class _Snapshot(io.BytesIO):
    """recognize.indexed and corpus.digest each open an independent cursor.

    soundfile receives the original in-memory stream, never a reopened path.
    """

    def open(self, mode="r", *, encoding=None):
        if mode == "rb":
            return io.BytesIO(self.getvalue())
        return io.StringIO(self.getvalue().decode(encoding or "utf8"))


class _Bank:
    """Expose only the pinned manifest and one validated WAV at a time."""

    def __init__(self, directory, files, manifest, cases, views):
        self.directory, self.files, self.manifest = directory, files, manifest
        self.waves = {key + ".wav": row for key, row in cases.items()}
        self.unseen = set(self.waves)
        self.views, self.crops = views, {}
        self.check_names()
        for name, row in self.waves.items():
            files.bind(directory / name, row["sha256"])

    def check_names(self):
        require(
            exp.outside(self.directory) == self.directory
            and {p.name for p in self.directory.iterdir()}
            == self.waves.keys() | {"manifest.jsonl"},
            "sm1_inventory",
        )

    def __truediv__(self, name):
        if name == "manifest.jsonl":
            return _Snapshot(self.manifest)
        require(name in self.unseen, "sm1_wave_order")
        self.unseen.remove(name)
        row = self.waves[name]
        raw = self.files.read(self.directory / name, row["sha256"])
        with wave.open(io.BytesIO(raw), "rb") as wav:
            require(
                wav.getframerate() == HZ
                and wav.getsampwidth() == 2
                and wav.getnchannels() == 1
                and wav.getnframes() == row["samples"],
                "sm1_wave",
            )
            pcm = wav.readframes(row["samples"])
            require(len(pcm) == row["samples"] * 2, "sm1_truncated")
        # Reconstruct the exact historical interval independently of the
        # soundfile decoder, so a same-length shift cannot pass unnoticed.
        key = row["id"]
        if key in self.views:
            view = self.views[key]
            part = np.frombuffer(pcm, dtype="<i2")[view["start"] : view["end"]]
            expected = part.astype("<f4")
            expected /= 32768
            self.crops[key] = hashlib.sha256(expected).hexdigest()
        return _Snapshot(raw)


def _rows(raw):
    require(raw.endswith(b"\n"), "sm1_jsonl")
    return [strict.parse(line.decode("utf8")) for line in raw.splitlines()]


def _cases(manifest, split, count):
    cases = {}
    for row in _rows(manifest):
        key = row["id"]
        require(
            row.keys() == CASE
            and row["split"] == split
            and recognize.ID.fullmatch(key)
            and key.startswith(split + "-")
            and key not in cases
            and all(
                re.fullmatch("[a-f0-9]{64}", row[k]) for k in ("sha256", "voice_sha256")
            )
            and all(
                type(row[k]) is int and row[k] >= 0
                for k in ("samples", "onset", "end", "clipped", "pause_ms", "seed")
            )
            and row["clipped"] <= row["samples"]
            and type(row["expected"]) is str
            and type(row["voice"]) is str
            and row["profile"] in ("near", "far", "pause", "overlap")
            and row["samples"] % FRAME == 0
            and 4 * FRAME <= row["onset"] < row["end"] <= row["samples"] - 4 * FRAME,
            "sm1_manifest",
        )
        measure.check_case(key, row)
        cases[key] = row
    require(len(cases) == count, "sm1_manifest_count")
    return cases


def _native(cases, raw, paired):
    events = {}
    views = {}
    for (key, row), event in zip(cases.items(), _rows(raw), strict=True):
        require(
            event.keys() == EVENT
            and event["id"] == key
            and event["sha256"] == row["sha256"]
            and type(event["clips"]) is list
            and len(event["clips"]) <= 1
            and type(event["trace"]) is list
            and all(
                type(event[k]) is int and event[k] >= 0
                for k in (
                    "frames",
                    "selected",
                    "detected",
                    "dropped",
                    "guard",
                    "incomplete",
                    "no_speech",
                )
            )
            and event["frames"] == len(event["trace"]) == row["samples"] // FRAME
            and all(
                type(t) is list and len(t) == 3 and t[0] <= 1 and t[1] <= 1
                for t in event["trace"]
            )
            and len(event["clips"]) <= event["selected"] <= event["detected"],
            "sm1_capture",
        )
        events[key] = event
        for clip in event["clips"]:
            require(
                clip.keys() == CLIP
                and clip["command_tail"] in measure.TAIL_STATES
                and type(clip["start"]) is type(clip["end"]) is int
                and 0 <= clip["start"] < clip["end"] <= row["samples"]
                and clip["start"] % FRAME == clip["end"] % FRAME == 0
                and (clip["kind"] != 5 or clip["shadow"].strip()),
                "sm1_clip",
            )
            views[key] = clip
    binder.stable_capture(events)
    require(sum(v["kind"] == 5 for v in views.values()) == paired, "sm1_paired")
    return views


def _bounds(cases, meta):
    require(
        meta.keys() == META
        and meta["mode"] == "known_boundaries"
        and meta["capture"] is None
        and meta["manifest"] == BANKS["tune"]
        and meta["device"] == "cuda"
        and type(meta["packages"]) is dict
        and all(type(v) is str for v in meta["packages"].values())
        and binder.timing(meta["load_ms"])
        and binder.timing(meta["rss_sample_max_mib"])
        and (
            meta["gpu_sample_max_mib"] is None
            or binder.timing(meta["gpu_sample_max_mib"])
        )
        and binder.same(meta["options"], BOUND_OPTIONS)
        and type(meta["rows"]) is int
        and meta["rows"] == len(cases),
        "sm1_bounds",
    )
    return {
        key: dict(start=row["onset"] - 4 * FRAME, end=row["end"] + 4 * FRAME)
        for key, row in cases.items()
    }


def _single_read(row):
    require(
        row.keys() == binder.ROW_KEYS - {"reread_ms", "reread_padding_ms"}
        and binder.timing(row["latency_ms"])
        and binder.timing(row["cpu_ms"])
        and type(row["reads"]) is list
        and len(row["reads"]) == 1,
        "sm1_single",
    )
    obs = row["reads"][0]
    require(
        obs.keys() == binder.READ_KEYS
        and obs["model_id"] == binder.MODEL
        and type(obs["text"]) is str
        and binder.timing(obs["latency_ms"])
        and all(
            type(obs[k]) in (int, float) and math.isfinite(obs[k])
            for k in ("compression_ratio", "avg_logprob", "no_speech_prob")
        )
        and 0 <= obs["no_speech_prob"] <= 1,
        "sm1_read",
    )


def _load(root, group):
    require(type(group) is str and group in GROUPS, "sm1_group")
    require(
        isinstance(root, Path) and root.is_absolute() and exp.outside(root) == root,
        "sm1_root",
    )
    files = _Files()
    split = "tune" if group == "bounds" else group
    cap_pin, reads_pin, count, delivered, paired = INPUTS[split]
    directory = root / split
    manifest = files.read(directory / "manifest.jsonl", BANKS[split])
    cases = _cases(manifest, split, count)
    if group == "bounds":
        capture = None
        meta = strict.parse(files.read(root / "turbo-bounds.meta.json", BOUNDS_META))
        views = _bounds(cases, meta)
        reads = files.read(root / "turbo-bounds.jsonl", BOUNDS_READS)
        delivered = count
    else:
        raw = files.read(root / f"rc25pre2-h90-{split}" / "capture.jsonl", cap_pin)
        views = _native(cases, raw, paired)
        capture = _Snapshot(raw)
        reads = files.read(root / "rc26rb1" / f"h90-{split}" / "reads.jsonl", reads_pin)
    require(len(views) == delivered, "sm1_delivered")
    baseline = {}
    for (key, clip), row in zip(views.items(), _rows(reads), strict=True):
        require(
            row["id"] == key
            and type(row["clip"]) is int
            and row["clip"] == 0
            and row["sha256"] == cases[key]["sha256"]
            and row["schema"] == cases[key]["schema"]
            and type(row["samples"]) is int
            and row["samples"] == clip["end"] - clip["start"],
            "sm1_baseline",
        )
        if capture is None:
            _single_read(row)
        else:
            history.check_read(cases[key], clip, row)
        baseline[key, 0] = row

    bank = _Bank(directory, files, manifest, cases, views)
    records = []
    for key, (case, i, clip, pcm) in zip(
        views, recognize.bank(bank, capture), strict=True
    ):
        require(
            binder.same(case, cases[key])
            and binder.same(clip, views[key])
            and type(i) is int
            and i == 0
            and isinstance(pcm, np.ndarray)
            and pcm.dtype == np.float32
            and pcm.shape == (baseline[key, 0]["samples"],)
            and np.isfinite(pcm).all(),
            "sm1_pcm",
        )
        # A bytes owner prevents both setflags(write=True) and retaining a
        # mutable base array with samples outside the delivered interval.
        signal = np.frombuffer(pcm.tobytes(), dtype=np.float32)
        digest = recognize.pcm_digest(signal)
        require(digest == bank.crops.pop(key, None), "sm1_shifted")
        records.append((key, signal, digest))
    require(not bank.unseen, "sm1_skipped_wave")
    files.verify()
    bank.check_names()
    return cases, baseline, records


def load(
    root: Path, group: str
) -> tuple[dict, dict, list[tuple[str, np.ndarray, str]]]:
    """Return the full manifest, historical reads and immutable delivered crops."""
    try:
        return _load(root, group)
    except Invalid:
        raise
    except Exception:
        # Do not expose paths or free text in JSON, media or filesystem errors.
        raise Invalid("sm1_input") from None
