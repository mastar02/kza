"""FT58-W. Read sealed native 80 ms acoustic observations for synthetic BA1.

The old and refreshed Rust producers have different adapters and clocks.
Their four probability channels must agree bit for bit before use. No model,
recognizer, command policy or device is invoked.
"""

from pathlib import Path
from typing import NamedTuple

from causal_cover_cache import probability
import causal_transfer as transfer
from endpoint_reads import ORT, VAD
from experiment import Invalid, require
import function_journey as fj
from hybrid_run import encode, sha
import journey_inputs as journey
import live_cache as cache
import live_inputs as live
from name_cover import BANK_MIN, FRAME
import rebind_reads as binder

__all__ = ("Frame", "PRIMARY_MIN", "BANK_MIN", "load")

PRIMARY_MIN = binder.THRESHOLD
# BA14 SCREEN_CACHES in nexa-audiod/tests/voice_lab/inference_cache.rs.
_FRAMES = 156_963


class Frame(NamedTuple):
    """Raw f32 scores. Bank is the maximum over both tempo views, separate from P12."""

    vad: float
    primary: float
    bank: float
    probe: float


def _decode(tick):
    require(
        type(tick) is dict and tick.keys() == {*Frame._fields, "native_wake_ms"},
        "ft58w_channels",
    )
    cache.format_v1._ms(tick["native_wake_ms"])
    return Frame(*(probability(tick[k]) for k in Frame._fields))


def _frames(root, case, record):
    wave = transfer._wave(root, case)
    signal = dict(
        id=case["id"],
        wav=case["sha256"],
        pcm=sha(wave),
        frames=[sha(block) for block in wave.reshape(-1, FRAME)],
    )
    require(
        record.keys() == {"signal", "scores"}
        and record["signal"] == signal
        and type(record["scores"]) is list
        and len(record["scores"]) == len(signal["frames"]) > 0,
        "ft58w_alignment",
    )
    return tuple(map(_decode, record["scores"]))


def _split(root, split, cases, pins, parity):
    name = split + ".json"
    require(
        parity["scores_identical"] is True
        and parity["previous"] == cache.original.CACHES[split]
        and parity["current"] == pins[name],
        "ft58w_parity",
    )
    archive = cache._archive(root / cache.NATIVE, name, pins[name])
    expected = dict(
        format=binder.CACHE,
        manifest=binder.BANKS[split],
        adapter=cache.format_v1.NEW_ADAPTERS,
        ort=ORT,
        arch="x86_64",
        rate=16000,
        frame=FRAME,
        vad=VAD,
        primary=binder.PRIMARY,
        bank=True,
        probe=binder.PROBE,
    )
    require(
        binder.same(archive["key"], expected)
        and type(archive["waves"]) is list
        and len(archive["waves"]) == cache.BANKS[split],
        "ft58w_archive",
    )
    rows = (c for c in cases.values() if c["split"] == split)
    return {
        case["id"]: _frames(root, case, record)
        for case, record in zip(rows, archive["waves"], strict=True)
    }


def _basis(root):
    # Verifies CHECKSUMS and the parity receipt, including both authenticated
    # archives and the original u32 fields. Timings may differ across runs.
    pins, parity = live.basis(root)
    live.check_assets(root, root / cache.NATIVE)
    return pins, parity


def load(root: Path) -> dict[str, tuple[Frame, ...]]:
    """Return all FJ1 waves in canonical order, including those with no interval."""
    try:
        require(isinstance(root, Path) and root.is_absolute(), "ft58w_root")
        cases = journey.bank(root)
        ledger = sha(encode(list(cases.items())))
        pins, parity = _basis(root)
        result = {}
        # FJ1 orders holdout before guard. BA14's inventory orders them oppositely.
        for split in fj.SPLITS:
            result.update(_split(root, split, cases, pins, parity[split]))
        require(
            list(result) == list(cases) and sum(map(len, result.values())) == _FRAMES,
            "ft58w_grid",
        )
        require(
            ledger == sha(encode(list(journey.bank(root).items())))
            and binder.same((pins, parity), _basis(root)),
            "ft58w_drift",
        )
        return result
    except (
        OSError,
        ValueError,
        LookupError,
        TypeError,
        AttributeError,
        ArithmeticError,
        RuntimeError,
    ):
        raise Invalid("ft58w_invalid") from None
