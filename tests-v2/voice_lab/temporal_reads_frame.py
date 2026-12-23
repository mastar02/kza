"""HX919. Two conditional FT63 scripts for a single synthetic HX869 occurrence.

The caller authenticates the BA1 inventory, interval, PCM digest, reading
orders and occurrence identities. FT63 keys omit the start, ordinal, engine
and clocks of the readers. Keep those bindings outside the scripts, even
when identical inputs give identical keys. No inference about the source of
a publication, measured delivery time, authorization or physical effect.
"""

from types import SimpleNamespace

from bridge_proof_inputs import CLIP, FRAME
import ct2_reads
import delivery_echo as delivery
from delivery_echo_receipts import _text
from experiment import Invalid, require
import function_journey as fj
import measure
import secondary_wire as wk
from voice_design_capture import BAD
from voice_design_pass import PINS
from voice_design_words import _valid_text


def _case(case):
    require(
        type(case) is dict
        and type(case["id"]) is str
        and all(type(case[k]) is int for k in ("onset", "end", "samples"))
        and case["samples"] % FRAME == 0,
        "hx919_case",
    )
    measure.check_case(case["id"], case)
    labels = fj._annotation(case)
    if case.keys() == fj.Case.__required_keys__ - labels.keys():
        return case | labels
    require(
        case.keys() == fj.Case.__required_keys__
        and all(case[k] == v for k, v in labels.items()),
        "hx919_case",
    )
    return case


def _clip(case, c):
    require(
        type(c) is dict
        and c.keys() == CLIP
        and all(type(c[k]) is int for k in ("start", "end", "kind", "shadow_ms"))
        and c["kind"] in (1, 5)
        and 0 <= c["start"] < c["end"] <= case["samples"]
        and c["start"] % FRAME == c["end"] % (FRAME // 2) == 0
        and c["end"] - c["start"] <= 112000
        and 0 <= c["shadow_ms"] < 2**32
        and _text(c["shadow"], 8192)
        and (c["shadow"] == "" if c["kind"] == 1 else bool(c["shadow"].strip()))
        and type(c["solo"]) is type(c["leading_speech_cut"]) is bool
        and type(c["command_tail"]) is str
        and c["command_tail"] in measure.TAIL_STATES
        and all(
            type(c[k]) in (float, int) and 0 <= c[k] <= 1 for k in ("score", "rms")
        ),
        "hx919_clip",
    )
    return c["end"] - c["start"]


def frame(case, clip, wla, nano):
    """Model WK366's trigger at 2 s and delivery 240 ms past the exact end.

    A short interval supports neither script. Only type 5 consumes a witness.
    For that lane a partial last frame excludes Nano alone. Empty strings
    remain observations, even when unusable for an actual decision.
    """
    try:
        case = _case(case)
        samples = _clip(case, clip)
        require(
            type(wla) is dict
            and type(wla["key"]) is str
            and PINS.fullmatch(wla["key"]),
            "hx919_wla",
        )
        # WT102's row check uses only size. The driver binds the actual PCM.
        ct2_reads._check(wla, wla["key"], SimpleNamespace(size=samples))
        reading = delivery._read(wla)
        require(nano is None if samples % FRAME else _valid_text(nano), "hx919_nano")
    except BAD:
        raise Invalid("hx919_inputs") from None

    if samples < wk._TRIGGER_MS * 16:
        return dict(parakeet=None, nano=None, reason="short_clock")

    def script(name, shadow):
        item = dict(clip=clip, witnesses={name: dict(text=shadow)})
        return wk._payload(case, item, reading.copy(), name)

    original = script("parakeet", clip["shadow"])
    if clip["kind"] == 1:
        nano = ""
    if nano is None:
        return dict(parakeet=original, nano=None, reason="nano_length")
    return dict(parakeet=original, nano=script("nano", nano), reason=None)
