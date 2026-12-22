"""WA592. Compare pre-emphasis on the unchanged 80 ms BA1 clock.

Only the sealed synthetic bank is in scope. A new crossing is an opportunity
to test the complete capture path, never a measured delivery. The contract
is additive. Native crossings remain available on the unchanged first arm.
WK554 supplies an independent clock only at 0.40. At 0.55, both arms
come from the two externally sealed WA587 traversals. An identical
score trace digest checks repeatability, not model correctness.
"""

from collections import Counter
from hashlib import sha256
import struct

from experiment import require
from profile_stage import record
from sherpa_inputs import _Files
import wake_half_frame as study

_FIELDS = (
    "id sha256 samples silent bypass primary40 primary55 emphasized40 "
    "emphasized55 pcm_sha256 trace_sha256"
).split()
_GAPS = {
    "reference": (36, 36),
    "variant": (54, 48),
    "reference_f02": (2, 2),
    "variant_f02": (8, 6),
}


def _payload(raw, samples):
    require(
        type(samples) is int and 1280 <= samples <= 400_000 and samples % 1280 == 0,
        "wa592_length",
    )
    size = 2 * samples
    expected = struct.pack(
        "<4sI8sIHHIIHH4sI",
        b"RIFF",
        36 + size,
        b"WAVEfmt ",
        16,
        1,
        1,
        16000,
        32000,
        2,
        16,
        b"data",
        size,
    )
    require(
        type(raw) is bytes and len(raw) == size + 44 and raw[:44] == expected,
        "wa592_riff",
    )
    return raw[44:]


def witnesses(root, cases, reference):
    """Independent PCM receipts from the WA591 oracle, one WAV at a time."""
    study._bank(cases)
    files = _Files()
    receipts = {}
    for name, case in cases.items():
        raw = files.read(root / case["split"] / (name + ".wav"), case["sha256"])
        receipts[name] = reference(_payload(raw, case["samples"]))
    files.verify()
    return receipts


def _orders(forward, reverse, pins, n):
    require(type(pins) is tuple and len(pins) == 2, "wa592_pins")
    for raw, pin in zip((forward, reverse), pins, strict=True):
        require(
            type(raw) is bytes
            and len(raw) <= 10 << 20
            and raw.endswith(b"\n")
            and raw.count(b"\n") == n
            and b"\r" not in raw,
            "wa592_series",
        )
        require(type(pin) is str and sha256(raw).hexdigest() == pin, "wa592_seal")
    lines = forward[:-1].split(b"\n")
    require(lines == reverse[:-1].split(b"\n")[::-1], "wa592_repeat")
    return lines


def _read(line, case, primary, witness):
    require(type(line) is bytes and 0 < len(line) <= 8192, "wa592_line")
    row = record(line, "wa592_line")
    require(type(row) is dict and list(row) == _FIELDS, "wa592_schema")
    require(
        all(type(row[k]) is type(case[k]) and row[k] == case[k] for k in _FIELDS[:3])
        and type(row["samples"]) is int
        and 1280 <= row["samples"] <= 400_000
        and row["samples"] % 1280 == 0
        and all(
            type(row[k]) is str and study._PIN.fullmatch(row[k])
            for k in ("sha256", "pcm_sha256", "trace_sha256")
        ),
        "wa592_identity",
    )
    n = row["samples"] // 1280
    for key in _FIELDS[3:9]:
        study._clock(row[key], n)
    require(not set(row["silent"]).intersection(row["bypass"]), "wa592_mode")
    for arm in ("primary", "emphasized"):
        require(set(row[arm + "55"]).issubset(row[arm + "40"]), "wa592_nested")
    # The WK554 primary is validated by study.report before the join. A
    # matching count alone cannot detect a frame shifted on both traversals.
    require(
        row["primary40"] == record(primary, "wa592_primary")["primary40"],
        "wa592_primary",
    )
    require(
        type(witness) is tuple and len(witness) == 3 and type(witness[2]) is str,
        "wa592_oracle",
    )
    for positions in witness[:2]:
        study._clock(positions, n)
    require((row["silent"], row["bypass"], row["pcm_sha256"]) == witness, "wa592_pcm")
    return row


def _count(c, row, meters):
    c["waves"] += 1
    c["frames"] += row["samples"] // 1280
    for k in ("silent", "bypass"):
        c[k] += len(row[k])
    for floor in ("40", "55"):
        p, e = bool(row["primary" + floor]), bool(row["emphasized" + floor])
        c["primary" + floor] += p
        c["emphasized" + floor] += e
        c["gain" + floor] += e and not p
        c["loss" + floor] += p and not e
    if meters is None:
        return
    absent = not meters["published"]
    unseen = not (meters["primary_high"] or meters["extra_high"])
    require(not unseen or absent, "wa592_publication")
    c["observed"] += 1
    c["absent"] += absent
    c["unseen"] += unseen
    for floor in ("40", "55"):
        hit = bool(row["emphasized" + floor])
        c["absent" + floor] += absent and hit
        c["new" + floor] += unseen and hit


def _screen(groups):
    for cohort, (absent, unseen) in _GAPS.items():
        require(
            (groups[cohort]["absent"], groups[cohort]["unseen"]) == (absent, unseen),
            "wa592_baseline",
        )
    controls = groups["control"]
    # Keep both preregistered denominators visible. The two literal
    # references are a subset of the 36, so one literal gain satisfies
    # both checks. No separate nonliteral gain was specified.
    checks = {
        "reference": groups["reference"]["new55"] > 0,
        "variant": groups["variant"]["new55"] > 0,
        "literal": groups["reference_f02"]["new55"] > 0,
        "complete_controls": controls.get("observed") == study._SIZES["control"],
        "no_new_control": controls.get("new55") == 0,
    }
    return dict(checks=checks, eligible_for_simulation=all(checks.values()))


def report(
    cases,
    primary,
    primary_reverse,
    forward,
    reverse,
    requests,
    controls=None,
    *,
    pins,
    receipts,
):
    """Requires externally authenticated WA587 order pins and WA591 receipts."""
    baseline = study.report(cases, primary, primary_reverse, requests, controls)
    require(
        study._mapping(receipts) and tuple(receipts) == tuple(cases), "wa592_receipts"
    )
    lines = _orders(forward, reverse, pins, len(cases))
    groups = {k: Counter() for k in baseline}
    for (name, case), native, line in zip(
        cases.items(), primary[:-1].split(b"\n"), lines, strict=True
    ):
        row = _read(line, case, native, receipts[name])
        cohort = case["cohort"]
        table = controls if cohort == "control" else requests
        meters = None
        if table is not None:
            desk = table["rows"][name]["sessions"]["base-forward"]["desk"]
            meters = dict(zip(study._METERS, desk, strict=True))
        _count(groups[cohort], row, meters)
        if cohort != "control" and case["goal"] == "f02":
            _count(groups[cohort + "_f02"], row, meters)
    for key, c in groups.items():
        base = baseline[key]
        require(
            c["waves"] == base["waves"]
            and c["primary40"] == base["primary"]
            and c["frames"] >= c["silent"] + c["bypass"]
            and c.get("observed") == base.get("observed")
            and c.get("absent") == base.get("absent")
            and c.get("unseen") == base.get("without_crossing"),
            "wa592_count",
        )
    return dict(groups={k: dict(c) for k, c in groups.items()}, **_screen(groups))
