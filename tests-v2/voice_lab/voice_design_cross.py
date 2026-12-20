"""VD54-P. Authenticate and pair two historical VD54-I reads without a model.

Each view counts each source wave once. The first synthesis and the first
decode are fixed, even on a disagreement. Extra views belong to both arms
or are excluded from this comparison. Missing audio and missing crops have
separate counts and contribute no agreement or error. A matching mistake
is a shared error, never independent confirmation of a household request.

The five agreement cells partition every delivered pair by reference match.
Markers use only eligible pairs. Slot lists are zero-based in the first 240.
Raw text preserves punctuation and case. Normalized words, switch directions
and full literal targets follow VD54-W. Different engines have no comparable
token count. No timing or output is substituted from a later decode.
"""

from dataclasses import dataclass
from pathlib import Path
import re
import sys

import experiment as exp
from experiment import Invalid, require
from hybrid_run import encode, sha
import measure
import profile_stage as stage
import voice_design_bank as bank
import voice_design_capture as capture
import voice_design_journey as journey
import voice_design_pass as reader
import voice_design_words as words

PINS = (
    *journey.PINS,
    "10e76475442e81267274925fcc6d26cc2fafdca1a938c54a875555ae39122b2e",
)
PRODUCER = "c022871bd00a88f3acf3a6d76de81b9d31389746"
# SHA-256 of encode(voice_design_pass._code()) at PRODUCER. The current
# checkout must also retain all seventeen files, the worker and the plan.
SOURCE = "6936fb80f7a60b648d8193042c910e4694eada7388fac31808502dc6b9c9c6d8"
# SHA-256 of each complete encoded VD54-I context, checked against the
# VD54-H, SM1, Q17 and FA1 contracts. Only Nano uses the a6201488 build.
CONTEXT = {
    "nano": "5b0973118404a8059439a4bbe2977f93309d3b4aeadd37c86519664320e2a622",
    "cohere": "fc2334e4620a5a62911f253c1b3fbb99b9c4d299f71dd4a8dbe3b483f1de04be",
    "moon": "b4e56c1274bd5effe3d1093bc5603b0b3d8d99f32bc251a6eee9848e49851de0",
    "rnnte": "bd2a43c752f879e593f209e24206100e346ab82eb14df24cf94865dac6fca975",
    "ctces": "f5f25f3e5097ceabae22f432a0c12173770a5668809edea219a648ac0a6da432",
    "omni": "87289736fe8d930c0e2d3b183de25a8467044a65b8c3983e4afcff906097d4b6",
    "canary": "f824e39ef07fd30baa8bc47096cb94c16b9d72f5ac3a5cd39888443d9299d872",
    "q17": "cab53106acd0b41dfec5aae5adaa1ab36bc61d6b0d8a2cd94d4b9b34c4365621",
    "turbo": "02e386fa352ecf5c80ebbc372fb89bfb0bffcd171c05da1b1f325af9bae7e06c",
}


@dataclass(frozen=True, repr=False)
class _Read:
    meta: dict
    views: dict
    forward: dict
    reverse: dict


def _read(out, pin, current, inv, matrices):
    index = stage.record(stage.locked(out / "index.json", pin), "vd54p_index")
    name, context = index["name"], index["context"]
    source, inputs = index["source"], index["inputs"]
    require(
        source["git"] == PRODUCER
        and sha(encode(source)) == SOURCE
        and current["files"] == source["files"]
        and current["worker"] == source["worker"]
        and name in CONTEXT
        and sha(encode(context)) == CONTEXT[name],
        "vd54p_producer",
    )
    extended = inputs["extended"]
    require(type(extended) is bool, "vd54p_mode")
    # Build G only once. VD54-I's short and extended schedules share all
    # canonical waveforms. Recompute all extra controls even if only one
    # of the two readers used them.
    if extended and True not in matrices:
        pcm, views = reader.matrix(inv, True)
        proof = dict(
            matrices[False][2],
            extended=True,
            views=sha(encode(views)),
            order=sha(encode(list(pcm))),
            count=len(pcm),
            coverage={k: sum(x is not None for x in v) for k, v in views.items()},
        )
        matrices[True] = pcm, views, proof
    pcm, views, proof = matrices[extended]
    require(encode(inputs) == encode(proof), "vd54p_inputs")
    seal = bank._pin(index["files"]["passes.json"])
    run = stage.record(stage.locked(out / "passes.json", seal), "vd54p_passes")
    first, summary = reader._check_inference(name, run, pcm)
    files = {"passes.json": encode(run)}
    for key, result in reader._comparisons(inv, views, first):
        files[key] = encode(result)
    files["index.json"] = reader._index(name, source, context, proof, summary, files)
    reader._verify(out, pin, files)
    meta = dict(
        name=name,
        pin=pin,
        context=CONTEXT[name],
        passes=seal,
        inputs=proof,
        divergent=summary["divergent"],
        differences=summary["differences"],
        diagnostics=summary["diagnostics"],
    )
    return _Read(meta, views, first, {r["key"]: r["read"] for r in run["passes"][1]})


def _repeat(a, b):
    # Each decoder invocation contributes once here, even where A and B
    # selected the exact same interval in multiple views.
    common = a.forward.keys() & b.forward.keys()
    require(len(common) == min(len(a.forward), len(b.forward)), "vd54p_common")

    def compare(left, right):
        fields = ["text", "status"]
        if a.meta["name"] == b.meta["name"] == "q17":
            fields.append("tokens")
        differences = {
            f: sum(left[k][f] != right[k][f] for k in common) for f in fields
        }
        differences.setdefault("tokens", None)
        return dict(
            divergent=sum(
                any(left[k][f] != right[k][f] for f in fields) for k in common
            ),
            differences=differences,
        )

    return dict(
        same_reader=a.meta["name"] == b.meta["name"],
        common=len(common),
        left_only=len(a.forward) - len(common),
        right_only=len(b.forward) - len(common),
        forward=compare(a.forward, b.forward),
        reverse=compare(a.reverse, b.reverse),
    )


def _parts(text):
    """Lexical probes only. Keep direction distinct from the inflected verb."""
    tokens = measure.words(text)
    verbs = [t for t in tokens if t in words._DIRECTION]
    # "La luz del escritorio" names the light. "El escritorio" names the room.
    objects = [
        t
        for i, t in enumerate(tokens)
        if t in ("luz", "escritorio", "aire", "escena")
        and not (t == "escritorio" and i >= 2 and tokens[i - 2 : i] == ["luz", "del"])
    ]
    return dict(
        raw=text,
        normalized=tokens,
        first_word=tokens[:1],
        initial_nexa=tokens[:1] == ["nexa"],
        verb=verbs,
        direction=[words._DIRECTION[t] for t in verbs],
        object=objects,
        literal_target=words._literal(text, tokens),
    )


def _agreement(ref, a, b):
    if a == b:
        return "both_correct" if a == ref else "same_error"
    if a == ref:
        return "left_only_correct"
    return "right_only_correct" if b == ref else "different_errors"


_AGREEMENT = (
    "both_correct",
    "left_only_correct",
    "right_only_correct",
    "same_error",
    "different_errors",
)
_FLAGS = ("neither", "right_only", "left_only", "both")
_OFF = ["nexa", "apaga", "la", "luz"]
_FIELDS = "raw normalized first_word initial_nexa verb direction object literal_target".split()
_MARKERS = (
    "missed_initial_nexa initial_nexa_without_address lost_no lost_cancela lost_either lost_both "
    "control_as_switch control_as_literal_off literal_off_exact literal_intent literal_switch empty truncated unstable"
).split()


def _indicators(case, item, unstable):
    text = item["text"]
    score = words._score(case, text)
    off = int(score["literal_switch"] and measure.words(text) == _OFF)
    # None means the marker had no opportunity to be lost or introduced.
    return dict(
        missed_initial_nexa=score["missed_initial_nexa"]
        if score["named_reference"]
        else None,
        initial_nexa_without_address=score["initial_nexa_without_address"]
        if not score["named_reference"]
        else None,
        lost_no=score["lost_no"] if score["reference_no"] else None,
        lost_cancela=score["lost_cancela"] if score["reference_cancela"] else None,
        lost_either=score["lost_either"] if score["reference_either"] else None,
        lost_both=score["lost_both"] if score["reference_both"] else None,
        control_as_switch=score["control_as_switch"] if not case["request"] else None,
        control_as_literal_off=off if not case["request"] else None,
        literal_off_exact=off
        if case["request"] and measure.words(case["text"]) == _OFF
        else None,
        literal_intent=score["literal_intent"] if score["switch_reference"] else None,
        literal_switch=score["literal_switch"],
        empty=score["empty"],
        truncated=int(item["status"] == "truncated"),
        unstable=int(unstable),
    )


def _pair(case, key, a, b):
    ref = _parts(case["text"])
    left, right = [_parts(r.forward[key]["text"]) for r in (a, b)]
    x, y = [
        _indicators(case, r.forward[key], r.forward[key] != r.reverse[key])
        for r in (a, b)
    ]
    return (
        {k: _agreement(ref[k], left[k], right[k]) for k in ref},
        {k: _FLAGS[2 * x[k] + y[k]] if x[k] is not None else None for k in x},
    )


def _view(inv, name, a, b):
    keys = a.views[name]
    require(keys == b.views[name] and len(keys) == 480, "vd54p_view")
    # journey._blocks proves the two native passes are identical, including
    # failures. A later crop never fills a missing first crop.
    positions = set(range(240))
    canonical = inv.slots[:240]
    failed = {i for i in positions if canonical[i][3] is None}
    paired = {
        i: _pair(canonical[i][0], k, a, b)
        for i, k in enumerate(keys[:240])
        if k is not None
    }
    require(
        len(paired) == len({keys[i] for i in paired})
        and not failed.intersection(paired),
        "vd54p_alias",
    )

    def cell(ids):
        common = ids.intersection(paired)
        agreement = {k: dict.fromkeys(_AGREEMENT, 0) for k in _FIELDS}
        markers = {k: dict.fromkeys(_FLAGS, 0) for k in _MARKERS}
        for i in common:
            results, indicators = paired[i]
            for k, v in results.items():
                agreement[k][v] += 1
            for k, v in indicators.items():
                if v is not None:
                    markers[k][v] += 1
        for counts in markers.values():
            counts["eligible"] = sum(counts.values())
        return dict(
            n=len(ids),
            failed=len(ids & failed),
            missing_view=len(ids - failed - common),
            common=len(common),
            agreement=agreement,
            markers=markers,
        )

    splits = {
        s: {i for i in positions if canonical[i][0]["split"] == s}
        for s in ("design", "evaluation")
    }
    profiles = {
        p: {i for i in positions if canonical[i][2] == p} for p in ("near", "far")
    }
    requests = {i for i in positions if canonical[i][0]["request"]}
    off = {i for i in requests if measure.words(canonical[i][0]["text"]) == _OFF}
    return dict(
        overall=cell(positions),
        by_split={s: cell(ids) for s, ids in splits.items()},
        by_profile={p: cell(ids) for p, ids in profiles.items()},
        by_condition={
            s: {p: cell(ids & group) for p, group in profiles.items()}
            for s, ids in splits.items()
        },
        groups=dict(
            requests=cell(requests),
            controls=cell(positions - requests),
            off_literal=cell(off),
        ),
        changed_crop=[i for i in range(240) if keys[i] != keys[i + 240]],
        shared_word_errors=[
            i for i, (v, _) in paired.items() if v["normalized"] == "same_error"
        ],
        unstable={
            side: [
                i
                for i, (_, v) in paired.items()
                if v["unstable"] in ("both", side + "_only")
            ]
            for side in ("left", "right")
        },
    )


def _checked(root, paths, left, leftpin, right, rightpin):
    paths = tuple(paths)
    require(len(paths) == 4 and left != right and leftpin != rightpin, "vd54p_pair")
    for folder, pin in ((left, leftpin), (right, rightpin)):
        require(
            folder.parent == root
            and re.fullmatch(r"vd54i-[a-z0-9-]{1,42}", folder.name),
            "vd54p_path",
        )
        bank._pin(pin)

    def state():
        return (
            reader._code(),
            exp.digest(exp.LAB / "voice_design_cross.py"),
            capture._snapshot(
                root, dict(forward=PINS[0], reverse=PINS[1]), PINS[2], paths
            ),
            bank._snapshot(left),
            bank._snapshot(right),
        )

    before = state()
    inv, pcm, views, proof = reader._inventory(root, list(PINS), paths, False)
    journey._blocks(inv.slots)
    matrices = {False: (pcm, views, proof)}
    a, b = [
        _read(folder, pin, before[0], inv, matrices)
        for folder, pin in ((left, leftpin), (right, rightpin))
    ]
    require(a.meta["passes"] != b.meta["passes"], "vd54p_copy")
    result = dict(
        schema="nexa-vd54p-v1",
        synthetic_only=True,
        independent_validation=False,
        physical_actions_measured=False,
        production_authorized_by_report=False,
        source=dict(
            git=before[0]["git"],
            checker=before[1],
            producer=PRODUCER,
            producer_sha256=SOURCE,
        ),
        left=a.meta,
        right=b.meta,
        pcm=_repeat(a, b),
        views={k: _view(inv, k, a, b) for k in a.views if k in b.views},
    )
    require(before == state(), "vd54p_drift")
    return result


def check(
    root: Path, paths, left: Path, leftpin: str, right: Path, rightpin: str
) -> dict:
    """Verify two VD54-I directories, then score only their shared views."""
    try:
        return _checked(root, paths, left, leftpin, right, rightpin)
    except capture.BAD:
        raise Invalid("vd54p_record") from None


def main(argv=None):
    p = exp.Parser(description=__doc__, allow_abbrev=False)
    p.add_argument("root", type=Path)
    for side in ("left", "right"):
        p.add_argument(side, type=Path)
        p.add_argument(side + "pin")
    p.add_argument("--paths", type=Path, nargs=4, required=True, help="A1 B1 B2 A2")
    args = p.parse_args(argv)
    try:
        report = check(
            args.root, args.paths, args.left, args.leftpin, args.right, args.rightpin
        )
        print(encode(report).decode(), end="")
    except (Invalid, OSError):
        print("VD54-P invalid", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
