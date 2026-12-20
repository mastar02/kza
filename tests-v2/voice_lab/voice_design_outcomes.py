"""VD54-L. Apply the FJ1 rubric to verified VD54-E slots and VD54-K batches.

The active 20 ms blocks mark a geometric target, not intelligibility or an
authorization. The caller authenticates the native ledgers, activity marks,
receipt order and ASR acquisition. Returned items include the synthetic case
for local grouping and are not a report to publish.
"""

from types import MappingProxyType

import numpy as np

from experiment import Invalid, require
from fresh_bank import to_wave
import function_journey as fj
from hybrid_run import encode, sha
import journey_clock
import journey_crops
import journey_effects
import journey_identity
import journey_inputs
import journey_join
import journey_score
import journey_signal
import measure
import profile_stage as storage
from sherpa_inputs import _Files
import voice_design_adapter as adapter
import voice_design_house as house
import voice_design_matrix as matrix
import voice_design_mix as mix

_MANIFEST = "e831c0995645c62eae0c33f21e86e3d3061a96c3a97abaeeafd873fa906be5cb"
_BAD = (
    KeyError,
    TypeError,
    IndexError,
    AttributeError,
    ValueError,
    OverflowError,
    RecursionError,
)
_VARIABLE = ("onset", "end", "samples", "sha256", "pcm_sha256")


def _policy_catalog():
    """Reuse FJ1's registered house rules without adding aliases to its bank.

    WN7/8 authenticate function_journey by file content. Only the reference
    policy travels here. The PCM, household observations and requested case
    remain VD54's and are checked by this module.
    """
    from sherpa_score import _grid as registered

    policies = {}
    for split in fj.SPLITS:
        for key, (_, text, label, _) in registered(split):
            spec = dict(
                id=key, split=split, expected=label, named=text.startswith("Nexa, ")
            )
            registered_case = spec | fj._annotation(spec)
            if registered_case["cohort"] == "variant":
                continue
            goal = registered_case["goal"]
            previous = policies.setdefault(goal, registered_case)
            require(
                previous["expected"] == label
                and previous["initial"] == registered_case["initial"],
                "vd54l_policy",
            )
    require(
        set(policies) == {None, *(f"f{i:02d}" for i in range(1, 13))}, "vd54l_policy"
    )
    return MappingProxyType({g: MappingProxyType(c) for g, c in policies.items()})


_POLICIES = _policy_catalog()


def _policy(source):
    registered = _POLICIES[source["goal"]]
    require(registered["expected"] == source["expected"], "vd54l_policy")
    return registered


def _grid():
    templates = matrix.cases()
    for i in range(adapter.SLOTS):
        source = templates[i % 240 // 2]
        yield i, source, adapter.ORDERS[i // 240], mix.PROFILES[i % 2]


def _labels(i, source, order, profile):
    label = source["expected"]
    return dict(
        schema="nexa-synthetic-v1",
        slot=i,
        id=adapter.label(i),
        source_id=source["id"],
        native_order=order,
        profile=profile,
        **{
            k: source[k]
            for k in (
                "split",
                "voice",
                "family",
                "expected",
                "text",
                "request",
                "cohort",
                "goal",
                "seed",
            )
        },
        control=None if source["request"] else source["family"],
        initial=_policy(source)["initial"],
        action=bool(measure.expected_posts(label)),
        named=measure.words(source["text"])[:1] == ["nexa"],
        room="escritorio",
    )


def _inventory(cases):
    """Rebind all labels and the entire forward manifest before each batch."""
    require(type(cases) is dict and cases.keys() == house._IDS, "vd54l_inventory")
    lines = []
    for i, source, order, profile in _grid():
        key = adapter.label(i)
        if key not in house._IDS:
            continue
        c = cases[key]
        fixed = _labels(i, source, order, profile)
        require(
            type(c) is dict
            and c.keys() == fixed.keys() | set(_VARIABLE)
            and encode({k: c[k] for k in fixed}) == encode(fixed),
            "vd54l_labels",
        )
        require(
            all(
                type(c[k]) is int and c[k] % mix.BLOCK == 0
                for k in ("onset", "end", "samples")
            )
            and mix.LEAD * mix.FRAME
            <= c["onset"]
            < c["end"]
            <= c["samples"]
            <= mix.LIMIT * mix.FRAME
            and c["samples"] % mix.FRAME == 0
            and all(journey_identity.digest(c[k]) for k in ("sha256", "pcm_sha256")),
            "vd54l_geometry",
        )
        if i % 2:
            near = cases[adapter.label(i - 1)]
            require(
                all(c[k] == near[k] for k in ("samples", "onset", "end")), "vd54l_pair"
            )
        lines.append(
            encode(
                dict(
                    schema=c["schema"],
                    split="blind",
                    id=key,
                    samples=c["samples"],
                    sha256=c["sha256"],
                )
            )
        )
    require(sha(b"".join(lines)) == _MANIFEST, "vd54l_manifest")


def _evidence(source, order, profile, samples, marks):
    n = marks["samples"]
    start = mix.LEAD * mix.FRAME + (source["seed"] % 4) * mix.BLOCK
    require(
        marks["status"] == marks["native_status"] == "ok"
        and marks["wav"] == f"{order}-{source['id']}-{profile}.wav"
        and type(n) is int
        and 0 < n <= mix.LIMIT * mix.FRAME
        and type(samples) is np.ndarray
        and samples.dtype == np.dtype("<f4")
        and samples.shape == (n,)
        and np.isfinite(samples).all()
        and np.max(np.abs(samples)) < 1
        and all(
            type(marks[k]) is int
            for k in (
                "raw_samples",
                "onset",
                "end",
                "active_onset",
                "active_end",
                "clipped",
            )
        )
        and marks["clipped"] == 0
        and 0 < marks["raw_samples"] <= mix.MAX_FRAMES * mix.NATIVE_FRAME
        and marks["raw_samples"] % mix.NATIVE_FRAME == 0
        and marks["onset"] == start
        and start <= marks["active_onset"] < marks["active_end"] <= marks["end"]
        and marks["end"]
        == start + marks["raw_samples"] // mix.NATIVE_FRAME * mix.FRAME,
        "vd54l_marks",
    )
    pcm = (samples * 32768).astype("<i2").tobytes()
    require(
        sha(pcm) == marks["pcm_sha256"]
        and sha(to_wave(pcm)) == marks["sha256"]
        and np.array_equal(adapter.bank._decode(pcm), samples),
        "vd54l_pcm",
    )
    return dict(
        onset=marks["active_onset"],
        end=marks["active_end"],
        samples=n,
        sha256=marks["sha256"],
        pcm_sha256=marks["pcm_sha256"],
    )


def cases(slots):
    """Bind all 480 canonical slots, omitting exactly the eight absent WAVs."""
    require(type(slots) is list and len(slots) == adapter.SLOTS, "vd54l_slots")
    result = {}
    try:
        for i, source, order, profile in _grid():
            slot = slots[i]
            require(type(slot) is tuple and len(slot) == 5, "vd54l_slot")
            original, replica, view, samples, marks = slot
            require(
                type(original) is dict
                and encode(original) == encode(source)
                and replica == order
                and view == profile
                and type(marks) is dict
                and marks["profile"] == profile,
                "vd54l_assignment",
            )
            key = adapter.label(i)
            if key not in house._IDS:
                status = marks["status"]
                require(
                    samples is None
                    and (
                        status == marks["native_status"]
                        and status in ("silent", "truncated")
                        or marks["native_status"] == "ok"
                        and status in adapter.bank.MIX_FAILURES
                    )
                    and all(
                        marks[k] is None
                        for k in ("samples", "sha256", "pcm_sha256", "wav")
                    ),
                    "vd54l_missing",
                )
                continue
            result[key] = _labels(i, source, order, profile) | _evidence(
                source, order, profile, samples, marks
            )
        _inventory(result)
    except _BAD:
        raise Invalid("vd54l_slots") from None
    return result


def _oracle(case, initial):
    return fj.oracle(_policy(case), initial)


def _score(folder, case, row, joins, *, oracle=_oracle):
    # The adapter's wire split is blind. Preserve design/evaluation separately
    # in the scoring item, never presenting either as a BA1 split.
    wire = dict(case, split="blind")
    w = journey_effects._check(wire, row, oracle)
    t = journey_clock._check(wire, row, oracle)
    path = folder / (case["id"] + ".wav")
    storage.private(path)
    raw = _Files().read(path, case["sha256"])
    require(sha(raw[44:]) == case["pcm_sha256"], "vd54l_wave")
    tracks = journey_crops._decode(raw, case["samples"], row["case"]["scene"])
    a = journey_signal._check(
        case,
        row,
        joins,
        lambda: journey_crops._intervals(case, row, tracks),
        lambda: tracks,
    )
    kind = oracle(case, row["case"]["initial"])["kind"]
    return journey_score._item(case, row, a, w, t, kind)


def analyze(root, cases, rows, asr, *, oracle=_oracle):
    """Check one authenticated VD54-K batch, in receipt order, without regrouping."""
    try:
        require(type(rows) is list and 1 <= len(rows) <= 80, "vd54l_batch")
        order = house.schedule(
            [row["case"]["id"] for row in rows],
            {k: rows[0]["case"][k] for k in house._OPTIONS},
        )
        require(
            all(
                type(r) is dict and house._receipt(r, c)
                for r, c in zip(rows, order, strict=True)
            ),
            "vd54l_receipts",
        )
        _inventory(cases)
        folder = root / adapter.FOLDER / "forward"
        for directory in (root, folder.parent, folder):
            storage.private(directory, folder=True)
        storage.locked(folder / adapter.MANIFEST, _MANIFEST)
        # Only the already checked in-memory wire view is adapted for FJ1's RPC
        # reconciliation. The aliases, options and recorded evidence stay intact.
        adapted = [dict(r, schema=journey_inputs.SCHEMA) for r in rows]
        joined = journey_join.join(adapted, asr)
        return [
            _score(folder, cases[r["case"]["id"]], r, js, oracle=oracle)
            for r, js in zip(adapted, joined, strict=True)
        ]
    except (*_BAD, OSError, RuntimeError):
        raise Invalid("vd54l_evidence") from None
