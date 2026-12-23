"""AC992. Count native Silero votes on one synthetic GP789 publication."""

from bridge_proof_inputs import CLIP, FRAME
from experiment import require
from measure import TAIL_STATES
from name_cover import native_score
from transfer_acoustics import Frame

# nexa-audiod/src/channel_comparison.rs:132-142 (Frame::classify, f32).
_BACKGROUND = native_score(0.20)
_VOICE = native_score(0.50)


def _interval(clip, samples):
    require(
        type(clip) is dict
        and clip.keys() == CLIP
        and all(type(clip[k]) is int for k in ("start", "end", "kind", "shadow_ms"))
        and clip["kind"] in (1, 5)
        and 0 <= clip["shadow_ms"] < 2**32
        and type(clip["shadow"]) is str
        and type(clip["command_tail"]) is str
        and clip["command_tail"] in TAIL_STATES
        and all(type(clip[k]) is bool for k in ("solo", "leading_speech_cut"))
        and all(
            type(clip[k]) in (int, float) and 0 <= clip[k] <= 1
            for k in ("score", "rms")
        ),
        "ac992_clip",
    )
    # runtime.rs:98-115, endpoint.rs:8: up to 25 initial frames plus 5 s.
    # guard_pressure.py:129-136 allows the last half-frame (640 samples).
    start, end = clip["start"], clip["end"]
    require(
        0 <= start < end <= samples
        and end - start <= 112_000
        and start % FRAME == 0
        and end % (FRAME // 2) == 0,
        "ac992_interval",
    )
    return start, end


def measure(raw: bytes, frames: tuple[Frame, ...], clip: dict) -> dict:
    """Count [start, end), including the prefix. The caller authenticates
    the 16 kHz mono S16LE source and binds all FT58 scores to GP789.
    Only VAD determines these counts. Clip metadata provides neither
    independent PCM nor an unambiguous wake position.

    nexa-audiod/tests/voice_lab.rs:526-531,622-636 takes the first match
    on the 1,280-sample grid. Dividing S16 by 32768 is injective in f32,
    so byte equality suffices. The 400,000 sample cap (journey_crops.py:32) admits
    at most 312 complete input frames, even for a partial publication.
    """
    require(
        type(raw) is bytes
        and 0 < len(raw) <= 2 * 400_000
        and type(frames) is tuple
        and len(raw) == 2 * FRAME * len(frames),
        "ac992_wave",
    )
    start, end = _interval(clip, len(raw) // 2)
    require(
        all(
            type(f) is Frame
            and type(f.vad) is float
            and 0 <= f.vad <= 1
            and native_score(f.vad) == f.vad
            for f in frames
        ),
        "ac992_vad",
    )

    block = raw[2 * start : 2 * end]
    positions = (
        pos
        for pos in range(0, len(raw) - len(block) + 1, 2 * FRAME)
        if raw.startswith(block, pos)
    )
    require(next(positions, None) == 2 * start, "ac992_first")
    ambiguous = next(positions, None) is not None
    partial = end % FRAME != 0
    voice = middle = background = None
    if not partial and not ambiguous:
        votes = frames[start // FRAME : end // FRAME]
        voice = sum(f.vad >= _VOICE for f in votes)
        background = sum(f.vad < _BACKGROUND for f in votes)
        middle = len(votes) - voice - background
    return dict(
        partial=partial,
        ambiguous=ambiguous,
        silent=not any(block),
        voice=voice,
        middle=middle,
        background=background,
    )
