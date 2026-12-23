"""HC1067. Necessary acoustic conditions, not triggers or decisions.

One observation per sealed BA1 waveform. Neither the position of a peak
nor a capture counter identifies the frame that opened a real endpoint.
"""

from collections import Counter
from pathlib import Path

import numpy as np

import background_inputs as inputs
import background_panel as panel
import background_run as reference
from bridge_proof_inputs import FRAME
from experiment import require
from hybrid_run import encode, sha
from name_cover import native_score
from transfer_acoustics import PRIMARY_MIN, BANK_MIN

BANK = "d35d5cb6a74db129e6ed7aa3792d28dc5d41dd35d99e12e34694a19055b6abb9"
SPLITS = ("tune", "guard", "holdout")
ARMS = ("neither", "primary", "bank", "both")
CONDITIONS = ("pair", "low_first", "quiet_run", "onset", "weak_onset")


def _pairs(scores, primary, raw):
    # A superset. No de-bouncing, history resets, cooldown or claim checks.
    marks = {
        first
        for first in primary
        if any(first + gap in primary for gap in range(31, 49))
    }
    found = dict.fromkeys(CONDITIONS, False)
    if not marks:
        return found
    found["pair"] = True
    # Integer RMS comparison for this diagnostic only. The actual pipeline
    # uses f32, has a noise floor and may rescue the early claim.
    pcm = np.frombuffer(raw, "<i2").astype(np.int64).reshape(-1, FRAME)
    energy = (pcm * pcm).sum(axis=1)
    unit = 32768**2 * FRAME
    vad = tuple(t.vad for t in scores)

    def quiet(i):
        return vad[i] < native_score(0.20) and 0 < int(energy[i]) * 250**2 <= unit

    def active(i, threshold):
        return vad[i] >= threshold and int(energy[i]) * 500**2 >= 9 * unit

    for j in marks:
        if j < 15 or not quiet(j):
            continue
        found["low_first"] = True
        if not all(quiet(j + i) for i in range(1, 31)):
            continue
        found["quiet_run"] = True
        if j + 35 >= len(scores) or not all(active(j + i, 0.5) for i in range(33, 36)):
            continue
        start = 32 if quiet(j + 31) else 31
        onset = range(j + start, j + 33)
        if all(active(i, native_score(0.20)) for i in onset):
            found["onset"] = True
            found["weak_onset"] |= any(vad[i] < 0.5 for i in onset)
    return found


def _measure(ticks, raw, event):
    require(
        type(ticks) is tuple
        and ticks
        and type(raw) is bytes
        and len(ticks) == event["frames"]
        and len(raw) == len(ticks) * 2 * FRAME,
        "hc1067_frames",
    )
    primary = {i for i, t in enumerate(ticks) if t.primary >= PRIMARY_MIN}
    bank = any(t.bank >= BANK_MIN for t in ticks)
    arm = ARMS[int(bool(primary)) + 2 * int(bank)]
    sent = bool(event["clips"])
    flags = _pairs(ticks, primary, raw)
    return dict(
        waves=1,
        frames=len(ticks),
        published=int(sent),
        any_no_speech=int(bool(event["no_speech"])),
        pair_and_no_speech=int(bool(event["no_speech"]) and flags["pair"]),
        **{k: int(arm == k) for k in ARMS},
        **{"absent_" + k: int(not sent and arm == k) for k in ARMS},
        **{"published_" + k: int(sent and arm == k) for k in ARMS},
        **{k: int(v) for k, v in flags.items()},
    )


def _pass(root, reverse):
    data = inputs.prepare(root)
    require(data.binding() == BANK, "hc1067_source")
    table = {
        part: {k: Counter() for k in reference._CENSUS} for part in ("total", *SPLITS)
    }
    audit = {}
    for key in reference._order(data.cases, reverse):
        case = data.cases[key]
        require(case["split"] in SPLITS, "hc1067_split")
        groups = panel._groups(key, case)
        counts = _measure(data.frames[key], data.waves[key], data.events["normal"][key])
        audit[key] = [case["split"], *groups, counts]
        for part in ("total", case["split"]):
            for label in groups:
                table[part][label].update(counts)
    total = table["total"]
    require(
        data.binding() == BANK
        and all(total[k]["waves"] == n for k, n in reference._CENSUS.items())
        and total["all"]["frames"] == 156963
        and (total["requests"]["published"], total["controls"]["published"])
        == (132, 180),
        "hc1067_census",
    )
    for part, groups in table.items():
        for label, c in groups.items():
            require(
                c["waves"] == sum(c[k] for k in ARMS)
                and c["published"] == sum(c["published_" + k] for k in ARMS)
                and all(c["published_" + k] + c["absent_" + k] == c[k] for k in ARMS)
                and all(c[a] >= c[b] for a, b in zip(CONDITIONS, CONDITIONS[1:]))
                and (
                    part != "total"
                    or c == sum((table[s][label] for s in SPLITS), Counter())
                ),
                "hc1067_counts",
            )
        require(
            groups["all"] == groups["requests"] + groups["controls"], "hc1067_partition"
        )
    return sha(encode(sorted(audit.items()))), table


def evaluate(root: Path):
    first = _pass(root, False)
    require(encode(first) == encode(_pass(root, True)), "hc1067_order")
    return dict(
        schema="hc1067-v1",
        synthetic_only=True,
        independent_validation=False,
        production_authorized_by_report=False,
        physical_actions_measured=False,
        reverse_equal=True,
        bank_sha256=BANK,
        observations_sha256=first[0],
        groups=first[1],
    )
