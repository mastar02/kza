"""BA4-P. Freeze literal Parakeet vetoes before validating or scoring outcomes."""

import json
import re
from pathlib import Path

import bridge_admission as ba
import bridge_front as front
import bridge_preflight_score as score
import bridge_proof as proof
import experiment as exp
import p12_increment_inputs as src
from experiment import require
from hybrid_run import encode, sha

ROOM = r"(?: del (?:escritorio|living|hall)| de la cocina)?"
LIGHT = r" (?:la luz|las luces)" + ROOM
SWITCH = {
    "off": r"(?:apag[aá]|ap[aá]game)" + LIGHT,
    "on": r"(?:prend[eé]|pr[eé]ndeme|encend[eé]|enciende|enc[eé]ndeme)" + LIGHT,
}
QUERY = {
    "time": r"qu[eé] (?:hora (?:es|tenemos)|horas son)|(?:decime|dime) la hora",
    "temperature": r"(?:qu[eé] temperatura hace|cu[aá]ntos grados hace)(?: afuera)?",
    "state": r"c[oó]mo (?:est[aá] la luz|est[aá]n las luces)" + ROOM,
}


def literal(shadow):
    """A closed category for auditing a possible veto, never an authorization."""
    if type(shadow) is not str or not re.fullmatch(
        r"[a-zA-ZáéíóúÁÉÍÓÚ, ¡!¿?.]+", shadow
    ):
        return None
    text = re.sub(" +", " ", shadow.strip(" ").lower())
    name, _, body = text.partition(" ")
    if name not in ("nexa", "nexa,"):
        return None
    for rules, opening, closing in ((SWITCH, "¡", "!"), (QUERY, "¿", "?")):
        if body.startswith(opening):
            if not body.endswith(closing):
                continue
            core = body[1:-1]
        else:
            core = body[:-1] if body.endswith((".", closing)) else body
        for label, pattern in rules.items():
            if re.fullmatch(pattern, core):
                return label
    return None


def screen(root):
    # Read only the pinned index and the two capture streams. BA3-R will
    # independently certify every interval and both decision arms afterwards.
    pins = json.loads(
        src.read(root, "rc34ba1/summary.json", front.SUMMARY),
        object_pairs_hook=src.unique,
    )["inputs"]

    def events(name):
        return src.mapping(src.read(root, name, pins[name]))

    choices = {}
    for split in ba.GRID:
        ordinary = events(f"rc25pre2-cur-{split}/capture.jsonl")
        subordinate = events(f"rc26br2-{split}/capture.jsonl")
        require(list(ordinary) == list(subordinate), "capture_order")
        for key, event in subordinate.items():
            clips = event["clips"]
            if ordinary[key]["clips"] or not clips:
                continue
            require(len(clips) == 1 and key not in choices, "extra_slot")
            clip = clips[0]
            shadow = clip["shadow"]
            require(type(shadow) is str and shadow.strip(), "missing_shadow")
            choices[key] = dict(
                literal=literal(shadow), clip_sha256=proof.signature(clip)
            )
    return choices


def provenance():
    return dict(
        specification=exp.digest(exp.LAB / "BRIDGE_PREFLIGHT.md"),
        validation=src.provenance(),
        baseline=front.SUMMARY,
        caches=front.ARCHIVES,
    )


def run(root, label, verify=None):
    require(
        root == exp.outside(root)
        and root.is_dir()
        and re.fullmatch("ba4p-[a-z0-9]{1,16}", label),
        "destination",
    )
    path = root / (label + ".json")
    if verify is None:
        require(not path.exists() and not path.is_symlink(), "file")
    else:
        require(re.fullmatch("[0-9a-f]{64}", verify), "pin")
        src.read(root, path.name, verify)
    pins = provenance()
    choices = screen(root)
    data = src.load(root)
    _, rows, evidence, samples = data
    result = score.report(rows, evidence, [s.key for s in samples], choices)
    raw = encode(dict(source=pins, **result))
    require(
        screen(root) == choices and src.load(root) == data and provenance() == pins,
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
        print("BA4-P rejected")
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
