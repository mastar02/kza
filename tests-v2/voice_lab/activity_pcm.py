"""AC5. Authenticate synthetic publications and render isolated PCM16 views."""

import numpy as np

import q17_inputs as q
import signal_views as signal
import spanish_adapter_inputs as sc
from experiment import Invalid, require
from hybrid_run import encode, sha

META = "26844022db221b6117a5e90b1dbc753da833e05d145ea57bedceee799d05628f"
INDICES = "84a1ec74fbd54dc16b3c84d1e64dbc38daf4e122ea17c5a55fa6afebff519ccd"
SIZES = {"ks2": (79, 141, 164), "lq1": (113, 186, 213), "ma1": (337, 510, 598)}
LEVELS = ("native", "quiet")
PROFILES = ("neutral", "peak", "hp100")
ROW_FIELDS = frozenset(("suite", "whole", *q.FIELDS, *q.ARMS))
CLIP_FIELDS = frozenset(("index", "kind", "complete", "turbo", "shadow"))


def _units(pcm, *, publication):
    require(
        type(pcm) is np.ndarray
        and pcm.dtype == np.dtype("<f4")
        and pcm.dtype.metadata is None
        and pcm.ndim == 1
        and pcm.size > 0
        and pcm.size % sc.FRAME == 0
        and (not publication or 29 * sc.FRAME <= pcm.size <= 74 * sc.FRAME)
        and pcm.flags.c_contiguous
        and not pcm.flags.writeable
        and type(pcm.base) is bytes
        and len(pcm.base) == pcm.nbytes
        and not np.any(pcm.view("<u4") == 0x80000000),  # no PCM16 maps to -0.0
        "ac5_pcm",
    )
    return signal.pcm_units(pcm)


def checked_clips(row, arm):
    """After SC2 checks ordinals, require one occurrence per interval and arm.

    A second cut on one waveform is valid. A second copy of the same cut in
    that arm could mask an omitted shared cut without changing either total.
    Kind and shadow are local to each arm, not part of interval identity.
    """
    require(type(row) is dict and row.keys() == ROW_FIELDS, "ac5_row")
    require(type(row[arm]) is list, "ac5_slots")
    seen = set()
    for clip in row[arm]:
        require(
            type(clip) is dict
            and clip.keys() == CLIP_FIELDS
            and type(clip["kind"]) is int
            and clip["kind"] in (1, 5)
            and type(clip["complete"]) is bool
            and type(clip["turbo"]) is type(clip["shadow"]) is str
            and type(clip["index"]) is int,
            "ac5_clip",
        )
        i = clip["index"]
        require(row["whole"] < i, "ac5_interval")
        require(i not in seen, "ac5_duplicate")
        seen.add(i)
    return row[arm]


def _publications(data):
    selected = {}
    pos = 0
    for suite, (cur, h90, unique) in SIZES.items():
        end = pos + sc.SIZES[suite]
        rows = data.rows[pos:end]
        pos = end
        require(all(type(r) is dict and r["suite"] == suite for r in rows), "ac5_order")
        seen = set()
        for arm, expected in (("cur", cur), ("h90", h90)):
            n = 0
            for row in rows:
                for clip in checked_clips(row, arm):
                    i = clip["index"]
                    require(
                        i < len(data.pcm)
                        and data.pcm[i].size < data.pcm[row["whole"]].size,
                        "ac5_interval",
                    )
                    require(
                        selected.setdefault(i, clip["turbo"]) == clip["turbo"],
                        "ac5_reuse",
                    )
                    n += 1
                    seen.add(i)
            require(n == expected, "ac5_publications")
        require(len(seen) == unique, "ac5_distinct")
    require(
        pos == len(data.rows)
        and len(selected) == 975
        and sha(encode(sorted(selected))) == INDICES,
        "ac5_indices",
    )
    return dict(sorted(selected.items()))


def inventory(data: q.Inputs) -> dict[int, str]:
    """Return one historical first Turbo text per distinct delivery interval."""
    try:
        require(
            type(data) is q.Inputs
            and type(data.meta) is dict
            and type(data.rows) is type(data.pcm) is type(data.keys) is tuple
            and len(data.rows) == 1144
            and len(data.pcm) == len(data.keys) == 2119
            and all(type(pin) is str for pin in data.keys)
            and sha(encode(data.meta)) == META
            and data.meta["protocol_sha256"] == sc.PROTOCOL
            and data.meta["contract_sha256"] == sc.CONTRACT
            and data.meta["grid_sha256"] == sc.GRID
            and data.meta["q17_contract_sha256"] == q.PIN
            and data.meta["rows_sha256"] == sha(encode(data.rows))
            and data.meta["pcm_sha256"] == sha(encode(data.keys)),
            "ac5_inventory",
        )
        # Bind the label grid, wave boundaries and first-appearance order,
        # including equality of complete and turbo on shared indices.
        sc._check_rows(data.rows, len(data.pcm))
        selected = _publications(data)
        require(data.keys == sc._keys(data.pcm), "ac5_keys")
        for i, pcm in enumerate(data.pcm):
            _units(pcm, publication=i in selected)
        return selected
    except sc.ERRORS + (RecursionError,):
        raise Invalid("ac5_inventory") from None


def variant(pcm: np.ndarray, level: str, profile: str) -> np.ndarray:
    """Attenuate in signed integer units before the fixed signal profile."""
    require(
        type(level) is type(profile) is str and level in LEVELS and profile in PROFILES,
        "ac5_variant",
    )
    units = _units(pcm, publication=True)
    signal_in = pcm
    if level == "quiet":
        # Division by 16 is exact. The i16 round trip also eliminates -0.0.
        rounded = np.rint(units / 16).astype("<i2")
        signal_in = rounded.astype("<f4") / np.float32(32768)
    if profile != "neutral":
        signal_in, _ = signal.transform(signal_in, profile)
    require(
        type(signal_in) is np.ndarray
        and signal_in.dtype == np.dtype("<f4")
        and signal_in.shape == pcm.shape
        and signal_in.flags.c_contiguous,
        "ac5_output",
    )
    # Even native.neutral gets a new, byte-backed immutable allocation.
    result = np.frombuffer(signal_in.tobytes(), dtype="<f4")
    if profile != "neutral":
        _units(result, publication=True)
    return result
