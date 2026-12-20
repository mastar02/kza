"""VD86-W. Stream the four fixed synthetic playbacks of each paired native."""

import struct
from typing import NamedTuple

import numpy as np

from experiment import require
from fresh_bank import to_wave
import fresh_matrix as matrix
import fresh_mix as mixer
import fresh_synthesis as synthesis
from hybrid_run import encode, sha
import voice_design_mix as vd54


def _layout(raw):
    return raw.dtype, raw.shape, raw.strides


def _digest(raw):
    # Hash the native buffer directly for the contiguous arrays from paired().
    return sha(raw if raw.flags.c_contiguous else raw.tobytes())


class _Source(NamedTuple):
    case: dict
    expected: dict
    raw: np.ndarray | None
    layout: tuple | None
    digest: str | None

    def check_case(self):
        case, ref = self.case, self.expected
        require(
            type(case) is dict
            and case.keys() == ref.keys()
            and all(type(k) is str and type(v) is type(ref[k]) for k, v in case.items())
            and case == ref,
            "vd86w_case",
        )

    def check(self):
        # A caller may hold a previous yield while advancing the iterator.
        self.check_case()
        # Immutable storage does not freeze the array's interpretation.
        if self.raw is not None:
            require(
                _layout(self.raw) == self.layout and _digest(self.raw) == self.digest,
                "vd86w_changed",
            )


def _sources(rows):
    # Check the last position before emitting the first. Retain native references
    # and their identities only, including holes in the paired synthesis.
    expected = matrix.cases()
    require(
        type(rows) is list
        and len(rows) == len(expected) == synthesis.ROWS == 384
        and mixer.PROFILES == ("near", "far", "overlap", "music")
        and matrix.MATRIX_SHA256 == synthesis.MATRIX,
        "vd86w_grid",
    )
    sources = []
    for row, ref in zip(rows, expected, strict=True):
        require(type(row) is tuple and len(row) == 2, "vd86w_row")
        case, raw = row
        layout = digest = None
        if raw is not None:
            require(
                type(raw) is np.ndarray
                and raw.dtype == np.dtype("<f4")
                and raw.ndim == 1
                and 0 < raw.size <= vd54.MAX_FRAMES * vd54.NATIVE_FRAME
                and raw.size % vd54.NATIVE_FRAME == 0
                and np.isfinite(raw).all(),
                "vd86w_native",
            )
            layout, digest = _layout(raw), _digest(raw)
        source = _Source(case, ref, raw, layout, digest)
        source.check_case()
        sources.append(source)
    require(sha(encode([s.case for s in sources])) == synthesis.MATRIX, "vd86w_matrix")
    return sources


def _wav(samples, info):
    # Preserve VD54's exact round trip. No second quantization or clipping.
    require(
        type(samples) is np.ndarray
        and samples.dtype == np.dtype("<f4")
        and samples.shape == (info["samples"],)
        and np.isfinite(samples).all()
        and np.max(np.abs(samples)) < 1,
        "vd86w_signal",
    )
    pcm = (samples * 32768).astype("<i2").tobytes()
    decoded = np.frombuffer(pcm, dtype="<i2").astype(np.float32) * np.float32(1 / 32768)
    require(
        sha(pcm) == info.get("pcm_sha256")
        and np.array_equal(samples.view("<u4"), decoded.view("<u4")),
        "vd86w_pcm",
    )
    data = to_wave(pcm)
    # WAV readers can ignore a corrupt byte rate or RIFF size. Bind all 44 bytes.
    header = (
        struct.pack("<4sI4s", b"RIFF", 36 + len(pcm), b"WAVE")
        + struct.pack("<4sIHHIIHH", b"fmt ", 16, 1, 1, 16_000, 32_000, 2, 16)
        + struct.pack("<4sI", b"data", len(pcm))
    )
    require(
        type(data) is bytes and data[:44] == header and data[44:] == pcm, "vd86w_wav"
    )
    return data


def _position(slot, source, profile, other):
    source.check()
    if other is not None:
        other.check()
    case, raw, digest = source.case, source.raw, source.digest
    background = other.raw if other else None
    identity = dict(
        slot=slot,
        profile=profile,
        raw_samples=None if raw is None else raw.size,
        raw_sha256=digest,
        background_id=other.case["id"] if other else None,
        background_sha256=other.digest if other else None,
    )

    def missing(reason):
        return dict(
            **identity,
            status=reason,
            samples=None,
            onset=None,
            end=None,
            active_onset=None,
            active_end=None,
            sha256=None,
            pcm_sha256=None,
        ), None

    if raw is None:
        return missing("native_unavailable")
    if other and background is None:
        return missing("background_unavailable")
    try:
        samples, info = mixer.mix(case["seed"], raw, profile, background)
    except ValueError as exc:
        require(
            len(exc.args) == 1
            and type(exc.args[0]) is str
            and exc.args[0] in mixer.MIX_FAILURES,
            "vd86w_unexpected_mix",
        )
        return missing(exc.args[0])

    onset = vd54.LEAD * vd54.FRAME + (case["seed"] % 4) * vd54.BLOCK
    end = onset + raw.size // vd54.NATIVE_FRAME * vd54.FRAME
    frames = (end + vd54.FRAME - 1) // vd54.FRAME
    count = min(vd54.LIMIT, frames + vd54.TAIL) * vd54.FRAME
    require(
        type(info) is dict
        and info.get("profile") == profile
        and info.get("raw_sha256") == digest
        and all(
            type(info.get(k)) is int
            for k in (
                "raw_samples",
                "samples",
                "onset",
                "end",
                "active_onset",
                "active_end",
            )
        )
        and info["raw_samples"] == raw.size
        and info["samples"] == count
        and info["onset"] == onset
        and info["end"] == end
        and onset <= info["active_onset"] < info["active_end"] <= end
        and type(info.get("tail_shortened")) is bool,
        "vd86w_mix",
    )
    if other:
        layer = info.get("interference")
        require(
            type(layer) is dict
            and layer.get("raw_sha256") == other.digest
            and layer.get("raw_samples") == background.size,
            "vd86w_background",
        )
    data = _wav(samples, info)
    return dict(info, **identity, status="ok", sha256=sha(data)), data


def waves(rows):
    """Yield (original case, marks, WAV or None), with zero-based matrix-major slots."""
    sources = _sources(rows)
    for i, source in enumerate(sources):
        # Toggle the voice within each pair. Even row 63 takes the other voice.
        partner = sources[((i // 64) ^ 1) * 64 + 63]
        require(
            source.expected["split"] == partner.expected["split"]
            and source.expected["voice"] != partner.expected["voice"],
            "vd86w_pair",
        )
        for j, profile in enumerate(mixer.PROFILES):
            other = partner if profile == "overlap" else None
            yield source.case, *_position(4 * i + j, source, profile, other)
