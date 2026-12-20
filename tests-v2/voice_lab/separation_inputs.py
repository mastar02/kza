"""SS120. Rebuild the four first-publication cohorts from the BA1 experiments.

No channel or filter is selected from the words spoken. Never reassign the
baseline control drops to the filters. Each position is scheduled once per
arm with a delivery and zero times otherwise, even when it had two clips.
"""

from pathlib import Path

import numpy as np

import experiment as exp
from experiment import Invalid, require
from hybrid_run import encode, sha
import journey_inputs as inputs
import separation_repeat as repeat

s = repeat.base
ARMS = ("native", "noisy", "clean", "enhance")
SIZES = (312, 398, 361, 335)
PLAN = "b9d084e7e69b4ed3ff5cf8b21a0eda049b60f0e39629ff2da722835f797c757d"
BASE = "9b34829479ed2dd578fb62b6e62a306b828ba837607fbce38ea1141997e32365"
ANCHORS = (
    "fcce930d60f6d4771062ba125a789282f76bffe64f185a62ebe8053ea86ed56d",
    "aa29c9f775d27e95c469ba4ad0bddc69a8580a64802550b97bfa3bdb789fc7f9",
    "89333c4bd6a4cb50da5c9886bf3faca84e0829d159dd53676d3bbb1a1b2d2223",
)
OUT = "ss120-asr"


def _paths(root, arm):
    source = s.adapter._out(root, "ba1", arm, BASE)
    return source, root / (source.name + "-capture"), root / ("ss114-ba1-" + arm)


def _stamps(root):
    require(exp.digest(exp.LAB / "SEPARATION_REPLAY.md") == PLAN, "ss120_plan")
    return tuple(
        (repeat._snapshot(root, BASE, source, folder), s.bank._snapshot(proof))
        for arm in ARMS[1:]
        for source, folder, proof in [_paths(root, arm)]
    )


def _arm(root, arm, anchor):
    source, folder, proof = _paths(root, arm)
    prior, raw = s.onset._sealed(proof, anchor)
    data = s.store.record(raw, "ss120_reference")
    require(
        data["arm"] == arm
        and data["suite"] == "ba1"
        and data["inputs"]["baseline"] == BASE
        and data["synthetic_only"] is True
        and data["diagnostic_only"] is True
        and data["initial_trial_eligible"] is False
        and data["production_authorized_by_report"] is False,
        "ss120_reference",
    )
    meta = data["inputs"]
    pins = meta["streams"]
    stream = [pins["candidate"][name] for name in repeat.ORDERS]
    for tag in repeat.CONTROLS:
        stream.extend(pins[tag][name] for name in repeat.SPLITS)
    repeat.verified(root, arm, BASE, meta["filtered"], stream, verify=anchor)
    # Reconstruct the exact samples separately; the SS114 verifier
    # intentionally returns only an aggregate with the sealed position sets.
    slots, events, views, index = s.adapter.verified(
        root, "ba1", arm, BASE, meta["filtered"]
    )
    rows, report = s.cross.validated(
        "ba1",
        slots,
        events,
        views,
        *(s._stream(folder, name, pins["candidate"][name]) for name in repeat.ORDERS),
    )
    require(
        encode(report) == encode(data["result"])
        and prior == s.bank._snapshot(proof)
        and encode(index["counts"]) == encode(data["decisions"])
        and type(data["identical_wave_positions"]) is int
        and data["identical_wave_positions"] == s._identity(events, rows),
        "ss120_rebuilt",
    )
    return slots, events, views, rows


def _select(cases, slots, views, events, name):
    require(
        len(slots) == len(cases) == len(events) == len(views) == 1204, "ss120_slots"
    )
    clips = {}
    waves = {}
    multiple = []
    filtered = name != "native"
    for i, (key, t, samples, event) in enumerate(
        zip(cases, slots, views, events, strict=True)
    ):
        case = cases[key]
        require(
            encode(t[0]) == encode(case)
            and key == case["id"]
            and event["id"] == (s.cross.label(i) if filtered else key)
            and type(samples) is np.ndarray
            and samples.dtype == np.dtype("<f4")
            and samples.ndim == 1
            and samples.size == case["samples"]
            and event["sha256"] == s.cross._wav(samples, case["samples"])
            and (not filtered or not samples.flags.writeable)
            and (filtered or event["sha256"] == case["sha256"]),
            "ss120_position",
        )
        arrivals = event.get("clips")
        require(type(arrivals) is list and len(arrivals) <= 2, "ss120_arrivals")
        # Keep the first even if a second is longer or clearer. Both must
        # match the waveform. The 14-frame minimum comes from boundary_trace.
        for clip in arrivals:
            require(
                type(clip) is dict and {"start", "end", "rms"} <= clip.keys(),
                "ss120_clip",
            )
            first, last = clip["start"], clip["end"]
            require(
                type(first) is type(last) is int
                and 0 <= first < last <= samples.size
                and 14 * 1280 <= last - first <= 112000
                and first % 1280 == last % 1280 == 0,
                "ss120_interval",
            )
            s.cross.capture._clip_pcm(samples, clip)
        if not arrivals:
            continue
        if len(arrivals) == 2:
            multiple.append(key)
        clip = arrivals[0]
        clips[key] = clip.copy()
        waves[key] = np.frombuffer(
            samples[clip["start"] : clip["end"]].tobytes(), dtype="<f4"
        )
    return clips, waves, multiple


def _groups(root, cases):
    clips, waves, extra = {}, {}, {}
    reference = None
    for arm, pin in zip(ARMS[1:], ANCHORS, strict=True):
        slots, events, views, rows = _arm(root, arm, pin)
        if reference is None:
            native = [x for _, x, _ in slots]
            clips["native"], waves["native"], extra["native"] = _select(
                cases, slots, native, events, "native"
            )
            del native
            reference = s.cross._keys(events)
        else:
            # capture_keys compares by ID and excludes timing. Bind order too.
            require(
                [row["id"] for row in events] == list(cases)
                and s.cross._keys(events) == reference,
                "ss120_original",
            )
        clips[arm], waves[arm], extra[arm] = _select(cases, slots, views, rows, arm)
        del slots, events, views, rows
    require(
        tuple(map(len, clips.values())) == SIZES
        and tuple(map(len, extra.values())) == (0, 1, 0, 0),
        "ss120_population",
    )
    return clips, waves, extra


def _inventory(cases, clips, extra, jobs):
    return dict(
        schema="nexa-ss120-inputs-v1",
        synthetic_only=True,
        all_positions=len(cases),
        plan=PLAN,
        baseline=BASE,
        anchors=list(ANCHORS),
        arm_order=list(ARMS),
        deliveries={k: len(clips[k]) for k in ARMS},
        multiple={k: len(extra[k]) for k in ARMS},
        matrix=inputs.MATRIX,
        cases_sha256=sha(encode(list(cases.items()))),
        first_clips_sha256=sha(
            encode([(n, list(clips[n].items()), extra[n]) for n in ARMS])
        ),
        schedule_sha256=sha(encode([(k, a, sha(x), x.size) for k, a, x in jobs])),
    )


def load(root: Path):
    try:
        before = _stamps(root)
        cases = inputs.bank(root)
        clips, waves, extra = _groups(root, cases)
        # Interleave methods on a common case. The reverse run reverses
        # the entire schedule, including the ordering of arms within cases.
        jobs = [(k, a, waves[a][k]) for k in cases for a in ARMS if k in clips[a]]
        require(len(jobs) == sum(SIZES) and before == _stamps(root), "ss120_change")
        return before, cases, clips, extra, jobs, _inventory(cases, clips, extra, jobs)
    except (
        KeyError,
        TypeError,
        IndexError,
        ValueError,
        OSError,
        AttributeError,
        ArithmeticError,
    ):
        raise Invalid("ss120_inputs") from None
