"""BA5-P. Compare two precommitted literal screens on the same synthetic turns."""

import json
import re
from pathlib import Path

import bridge_admission as ba
import bridge_front as front
import bridge_preflight as prior
import bridge_preflight_score as score
import bridge_proof as proof
import experiment as exp
import p12_increment_inputs as src
from experiment import require
from hybrid_run import encode, sha

FROZEN = {
    "BRIDGE_FORMULAS.md": "54f0087d57d842c96df26f7121d52937f1b7eef2c121f6476510b96994c444bc",
    "BRIDGE_PREFLIGHT.md": "066a50cc37d6a86d88fac21d8f024ca4690a5af3249abbb1f2cbdfe46ca5013f",
    "bridge_preflight.py": "8abf9dd9d6ee1f19e345ac1a3a31508ceedd7e051aff31b7361a43d6b19326bc",
    "bridge_preflight_score.py": "166a9194e3806c1f9b48ee6ef3970bcd339bee2e8b39eb55a66d3157527fd38b",
    "test_bridge_preflight.py": "4328242e9e150fc7f7434bac06fd96a67fcc9f1b365a9a0bd91d5d1fbd153f96",
}
GROUP = r" (?:el (?:escritorio|living|hall)|la cocina)"
ADDITIONS = {
    **{
        "room_" + label: pattern.removesuffix(prior.LIGHT) + GROUP
        for label, pattern in prior.SWITCH.items()
    },
    "yellow": r"pon[eé] la luz (?:en )?amarilla",
    "forty": r"pon[eé] la luz al (?:(?:40|cuarenta) por ciento|40 %)",
}


def literal(shadow):
    """Keep BA4-P intact. Only direct imperatives can add a category."""
    original = prior.literal(shadow)
    if original is not None:
        return original
    if type(shadow) is not str or not re.fullmatch(
        r"[a-zA-ZáéíóúÁÉÍÓÚ40%, ¡!.]+", shadow
    ):
        return None
    text = re.sub(" +", " ", shadow.strip(" ").lower())
    name, _, body = text.partition(" ")
    if name not in ("nexa", "nexa,"):
        return None
    if body.startswith("¡"):
        if not body.endswith("!"):
            return None
        body = body[1:-1]
    elif body.endswith((".", "!")):
        body = body[:-1]
    for label, pattern in ADDITIONS.items():
        if re.fullmatch(pattern, body):
            return label
    return None


def screen(root):
    # BA4-P owns the occupancy test. Read its selected clips again with
    # the same pins, without touching reference labels or simulator results.
    original = prior.screen(root)
    pins = json.loads(
        src.read(root, "rc34ba1/summary.json", front.SUMMARY),
        object_pairs_hook=src.unique,
    )["inputs"]
    candidate = {}
    for split, (count, ordinary, *extra_counts) in ba.GRID.items():
        name = f"rc26br2-{split}/capture.jsonl"
        events = src.mapping(src.read(root, name, pins[name]))
        require(len(events) == count, "capture_count")
        require(
            sum(bool(e["clips"]) for e in events.values())
            == ordinary + sum(extra_counts),
            "occupancy",
        )
        start = len(candidate)
        for key, event in events.items():
            if key not in original:
                continue
            clips = event["clips"]
            require(len(clips) == 1 and key not in candidate, "extra_slot")
            clip = clips[0]
            digest = proof.signature(clip)
            require(digest == original[key]["clip_sha256"], "extra_identity")
            candidate[key] = dict(literal=literal(clip["shadow"]), clip_sha256=digest)
        require(len(candidate) - start == sum(extra_counts), "extra_count")
    require(list(original) == list(candidate), "selection")
    return original, candidate


def _delta(before, after):
    require(
        before["internal_verifications"] == after["internal_verifications"],
        "different_population",
    )
    added = {
        key: count - before["projected_extra_publications"][key]
        for key, count in after["projected_extra_publications"].items()
    }
    profiles = {}
    for profile in ba.PROFILES:
        old = before["profiles"][profile]["accuracy"]["requests"]
        new = after["profiles"][profile]["accuracy"]["requests"]
        gains = set(old["gained_vs_ordinary"])
        recovered = [k for k in new["gained_vs_ordinary"] if k not in gains]
        require(
            gains.issubset(new["gained_vs_ordinary"])
            and new["projected"] == old["projected"] + len(recovered)
            and set(old["lost_vs_observed"])
            == set(new["lost_vs_observed"]) | set(recovered),
            "different_outcomes",
        )
        profiles[profile] = dict(
            n=new["n"],
            ordinary=new["ordinary"],
            p12=new["observed"],
            ba4=old["projected"],
            ba5=new["projected"],
            recovered_vs_ba4=recovered,
            lost_vs_p12=new["lost_vs_observed"],
        )
    return dict(added_publications=added, requests=profiles)


def compare(rows, evidence, samples, original, candidate):
    require(
        list(original) == list(candidate)
        and all(
            current == candidate[key]
            if current["literal"] is not None
            else candidate[key]["literal"] in (None, *ADDITIONS)
            for key, current in original.items()
        ),
        "changed_category",
    )
    # The same scorer checks both inventories, all clip identities and all
    # profiles. Preserve every blocker, even if the projection recovers hits.
    ba4 = score.report(rows, evidence, samples, original)
    ba5 = score.report(rows, evidence, samples, candidate)
    ba5["rule"] = "literal_v2"
    return dict(
        schema="nexa-synthetic-bridge-formulas-v1",
        synthetic_only=True,
        production_authorized_by_report=False,
        ba4=ba4,
        ba5=ba5,
        delta=dict(
            by_bank={s: _delta(ba4["by_bank"][s], ba5["by_bank"][s]) for s in ba.GRID},
            pooled=_delta(ba4["pooled"], ba5["pooled"]),
        ),
    )


def provenance():
    frozen = {name: exp.digest(exp.LAB / name) for name in FROZEN}
    require(frozen == FROZEN, "frozen_protocol")
    return dict(frozen=frozen, preflight=prior.provenance())


def run(root, label, verify=None):
    require(
        root == exp.outside(root)
        and root.is_dir()
        and re.fullmatch("ba5p-[a-z0-9]{1,16}", label),
        "destination",
    )
    path = root / (label + ".json")
    if verify is None:
        require(not path.exists() and not path.is_symlink(), "file")
    else:
        require(re.fullmatch("[0-9a-f]{64}", verify), "pin")
        src.read(root, path.name, verify)
    pins = provenance()
    selections = screen(root)
    data = src.load(root)
    _, rows, evidence, samples = data
    result = compare(rows, evidence, [s.key for s in samples], *selections)
    raw = encode(dict(source=pins, **result))
    require(
        all(
            list(frozen.items()) == list(now.items())
            for frozen, now in zip(selections, screen(root), strict=True)
        )
        and src.load(root) == data
        and provenance() == pins,
        "changed",
    )
    digest = sha(raw)
    if verify is None:
        front._publish(path, raw)
    require(
        src.read(root, path.name, digest) == raw
        and (verify is None or verify == digest),
        "mismatch",
    )
    return digest


def main(argv=None):
    parser = exp.Parser(description=__doc__, allow_abbrev=False)
    parser.add_argument("root", type=Path)
    parser.add_argument("label")
    parser.add_argument("--verify")
    try:
        args = parser.parse_args(argv)
        print(run(args.root, args.label, args.verify))
        return 0
    except (exp.Invalid, OSError, ValueError, TypeError, KeyError, IndexError):
        print("BA5-P rejected")
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
