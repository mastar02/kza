"""WK219-A. Pair VD86 far with the same synthesis plus speech or music.

The added layer precedes the final S16 rounding. Every pair uses the same
far geometry, gain, noise and phase. Forward/reverse are replication checks.
A gain means the flag is present only with the layer, including for vetoes.
Only complete pairs enter transitions. The saturation counters count rejected
mixes, not clipping in a microphone. FT97 onset reasons can overlap and apply
only to its eligible secondary-only misses, once per wave per reason.
"""

from collections import defaultdict
import os
from pathlib import Path
import sys

import numpy as np

import experiment as exp
from experiment import Invalid, require
import fresh_detection as detection
import fresh_prefix
from hybrid_run import encode, sha
import onset_evidence as onset
import profile_stage as store
import voice_design_bank as bank

VD86 = "8b334090ebe3013c21c1159dfb98b653c3f842610af4d6c8bc372d6100e0a6b1"
FT97 = "68d6b8a8a48585de048e2fe28f491358ec4cf994e8b95b9847aaa50bcb3aa253"
ACTIVITY = (
    "e2f210160381338b8dbd087ea1e44cc795eb5513b67f21b3b0a87b4e362e8b13",
    "acebff3a0a3841148419e3d025e9b78336d6a4e79e1b9d618270cb60fc9c6607",
)
OUT = "wk219-vd86"
_NATIVE = (
    "primary_crossing",
    "secondary_crossing",
    "crossing",
    "detected",
    "selected",
    "published",
    "multiple",
    "guard",
    "dropped",
    "incomplete",
    "no_speech",
    "first_full",
    "first_active",
    "first_cut",
    "first_late",
    "first_early",
    "first_full_quiet_uncut",
)
_OUTCOMES = (
    "no_prior_vad",
    "unfinished",
    "short_history",
    "short_lead",
    "loud_head",
    "no_recent_vad",
    "sparse_vad",
    "no_strong_pair",
    "acoustic_pass",
)
_MISS = ("no_crossing", "crossing_no_detection", "detected_no_publication")
_FLAGS = (
    *_NATIVE,
    *_MISS,
    "secondary_only",
    "first_full_uncut",
    "first_primary",
    "first_secondary",
    "first_continued",
    "first_unknown",
    "ft97_eligible",
    "ft97_opportunity",
    *(f"ft97_{k}" for k in _OUTCOMES),
)


def _observe(slot, event, activity):
    _, pcm, marks = slot
    if pcm is not None:
        require(
            not pcm.flags.writeable
            and type(activity) is dict
            and activity.keys() == {"id", "sha256", "activity"},
            "wk219_activity",
        )
        for clip in event["clips"]:
            detection.capture._clip_pcm(pcm, clip)
    crossing, state, _, candidates = onset._inspect(slot, event, activity)
    if pcm is None:
        return None
    values = detection._metrics(marks, event)
    values["guard"] = bool(event["guard"])
    require(
        bool(values["primary_crossing"]) == (crossing in ("primary_only", "both"))
        and bool(values["secondary_crossing"])
        == (crossing in ("secondary_only", "both")),
        "wk219_crossing",
    )
    flags = {k for k in _NATIVE if values[k]}
    if crossing == "secondary_only":
        flags.add("secondary_only")
    if event["clips"]:
        first = event["clips"][0]
        flags.add("first_primary" if first["kind"] == 1 else "first_secondary")
        if values["first_full"] and not values["first_cut"]:
            flags.add("first_full_uncut")
        if first["command_tail"] != "quiet":
            flags.add("first_" + first["command_tail"])
    elif event["detected"]:
        flags.add("detected_no_publication")
    elif crossing != "neither":
        flags.add("crossing_no_detection")
    else:
        flags.add("no_crossing")
    if state == "eligible":
        flags.add("ft97_eligible")
    for _, outcome, opportunity in candidates:
        flags.update("ft97_" + reason for reason in outcome.split("+"))
        if opportunity:
            flags.add("ft97_opportunity")
    require(flags.issubset(_FLAGS), "wk219_status")
    return flags


def _cell(slots, rows, ids, step):
    indices = [(i, i + step) for i in ids]
    pairs = [
        (rows[i], rows[j])
        for i, j in indices
        if rows[i] is not None and rows[j] is not None
    ]
    counts = {}
    for flag in _FLAGS:
        far = sum(flag in a for a, _ in pairs)
        other = sum(flag in b for _, b in pairs)
        both = sum(flag in a and flag in b for a, b in pairs)
        counts[flag] = dict(
            far=far,
            other=other,
            both=both,
            lost=far - both,
            gained=other - both,
            neither=len(pairs) - far - other + both,
        )

    # Break down each change on the side missing the respective event.
    # A bank crossing anywhere in a wave cannot identify a speaker.
    def publication_misses(side):
        return {
            k: sum("published" in p[1 - side] and k in p[side] for p in pairs)
            for k in _MISS
        }

    def detection_misses(side):
        keys = ("neither", "secondary_only", "primary_only", "both")
        result = dict.fromkeys(keys, 0)
        for pair in pairs:
            miss = pair[side]
            if "detected" in pair[1 - side] and "detected" not in miss:
                index = 2 * ("primary_crossing" in miss) + (
                    "secondary_crossing" in miss
                )
                result[keys[index]] += 1
        return result

    return dict(
        scheduled=len(indices),
        paired=len(pairs),
        far_only=sum(rows[i] is not None and rows[j] is None for i, j in indices),
        other_only=sum(rows[i] is None and rows[j] is not None for i, j in indices),
        both_missing=sum(rows[i] is rows[j] is None for i, j in indices),
        far_saturation_rejected=sum(
            slots[i][2]["status"] == "vd54_saturation" for i, _ in indices
        ),
        other_saturation_rejected=sum(
            slots[j][2]["status"] == "vd54_saturation" for _, j in indices
        ),
        counts=counts,
        detection_lost=detection_misses(1),
        detection_gained=detection_misses(0),
        publication_lost=publication_misses(1),
        publication_gained=publication_misses(0),
    )


def report(slots, events, activities):
    """Score the first three aligned values of onset_evidence.verified for VD86."""
    try:
        require(
            type(slots) is type(events) is type(activities) is list
            and len(slots) == len(events) == len(activities) == detection.SLOTS,
            "wk219_grid",
        )
        grid = [(case, marks, x) for case, x, marks in slots]
        indices = detection._grid(grid)
        fresh_prefix._anchor(grid, indices, events)
        rows = [
            _observe(*triple) for triple in zip(slots, events, activities, strict=True)
        ]
        buckets = defaultdict(list)
        for i in range(1, len(slots), 4):
            for key in onset._groups("vd86", i, slots[i]):
                if not key.startswith("profile/"):
                    buckets[key].append(i)
        require(
            [
                len(buckets[k])
                for k in ("all", "request", "control", "f02", "off_literal")
            ]
            == [384, 192, 192, 30, 6],
            "wk219_population",
        )
        return {
            name: {k: _cell(slots, rows, ids, offset) for k, ids in buckets.items()}
            for offset, name in enumerate(("overlap", "music"), 1)
        }
    except detection.capture.BAD:
        raise Invalid("wk219_input") from None


def _source():
    # The two historical receipts bind the acquisition and FT97 dependencies.
    require(Path(__file__).resolve() == exp.LAB / "overlap_pairs.py", "wk219_source")
    return dict(
        files={
            k: exp.digest(exp.LAB / (k + ".py"))
            for k in (
                "overlap_pairs",
                "fresh_detection",
                "fresh_prefix",
                "fresh_mix",
                "fresh_waves",
                "onset_evidence",
                "wake_onset_gate",
                "profile_stage",
                "voice_design_bank",
                "hybrid_run",
                "experiment",
            )
        },
        python=list(sys.version_info[:3]),
        numpy=np.__version__,
    )


def evaluate(root: Path, vd86, ft97, activity, verify=None):
    """Authenticate both schedules, then publish once or verify without writes."""
    require(
        isinstance(root, Path)
        and type(activity) in (tuple, list)
        and len(activity) == 2
        and tuple(map(bank._pin, (vd86, ft97, *activity))) == (VD86, FT97, *ACTIVITY),
        "wk219_pins",
    )
    require(
        onset.gate.THRESHOLD == onset.gate.f32(0.40)
        and onset.gate.BANK_MIN == onset.gate.f32(0.55)
        and onset.fresh.ORDERS == ("forward", "reverse")
        and onset.SUITES["vd86"][1] == ("vd86-adapter-forward", "vd86-adapter-reverse"),
        "wk219_recipe",
    )
    state = store.private(root, folder=True)
    out = root / OUT
    if verify is not None:
        prior = onset._sealed(out, bank._pin(verify))
    else:
        require(not os.path.lexists(out), "wk219_exists")
    folder, stamp, raw, pins = onset._input(root, "vd86", vd86)
    original = onset._sealed(root / "ft97-vd86", ft97)

    def snapshot():
        return onset._snapshot(root, "vd86", state, pins), _source()

    before = snapshot()

    def unchanged():
        require(
            before == snapshot()
            and original == onset._sealed(root / "ft97-vd86", ft97)
            and (stamp, raw) == onset._sealed(folder, vd86),
            "wk219_changed",
        )

    slots, events, activities, proof = onset.verified(
        root, "vd86", vd86, activity, verify=ft97
    )
    native = store.record(raw, "wk219_native")
    require(
        encode(proof) == original[1] and native["result"]["repeats_match"] is True,
        "wk219_replica",
    )
    body = encode(
        dict(
            schema="nexa-synthetic-wk219-v1",
            suite="vd86",
            synthetic_only=True,
            production_authorized_by_report=False,
            functional_success_measured=False,
            physical_actions_measured=False,
            independent_validation=False,
            binary_identity_verified=False,
            vd86=vd86,
            ft97=ft97,
            activity=dict(zip(onset.fresh.ORDERS, activity, strict=True)),
            source=before[1],
            captures=native["inputs"]["captures"],
            matrix_sha256=detection.matrix.MATRIX_SHA256,
            slots=len(slots),
            readable=sum(x is not None for _, x, _ in slots),
            ignored_for_content=list(detection.capture.TIMER_FIELDS),
            executables_declared_by_launcher=dict(
                vd86=native["executable_declared_by_launcher"],
                ft97=proof["executable_declared_by_launcher"],
            ),
            repeats_match=True,
            primary_threshold=onset.gate.THRESHOLD,
            secondary_threshold=onset.gate.BANK_MIN,
            result=report(slots, events, activities),
        )
    )
    require(len(body) < store.LIMIT, "wk219_size")
    unchanged()
    if verify is None:
        store.store_new(root, out, {onset.SUMMARY: body})
        verify = sha(body)
        prior = onset._sealed(out, verify)
    require(prior[1] == body and prior == onset._sealed(out, verify), "wk219_report")
    unchanged()
    require(bank._snapshot(out) == prior[0], "wk219_changed")
    return verify


def main(argv=None):
    args = sys.argv[1:] if argv is None else argv
    try:
        require(
            type(args) in (tuple, list)
            and len(args) in (6, 8)
            and all(type(a) is str and a for a in args)
            and args[3] == "--activity"
            and (len(args) == 6 or args[6] == "--verify"),
            "wk219_args",
        )
        print(
            evaluate(
                Path(args[0]),
                args[1],
                args[2],
                args[4:6],
                args[7] if len(args) == 8 else None,
            )
        )
    except (Invalid, *detection.capture.BAD, OSError, RuntimeError):
        print("WK219-A invalid", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
