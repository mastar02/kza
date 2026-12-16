"""BA7-P. Retrospective shadow-only screen on BA5's sealed synthetic turns."""

import json
import re
from pathlib import Path

import bridge_admission as ba
import bridge_attrition as audit
import bridge_formulas as formulas
import bridge_front as front
import bridge_preflight as prior
import bridge_preflight_score as score
import bridge_proof as proof
import experiment as exp
import p12_increment_inputs as src
from experiment import require
from hybrid_run import encode, sha

FROZEN = {
    "BRIDGE_COURTESY.md": "81d54f8ce54138ae01a4fd1a8bfaffd628e8cfc9d2ee400a8038fbf18cb1d257",
    "bridge_formulas.py": "6bb091d3359834ded4dbdf10cdb651160734ff0f0840a662557b86d30c4dc24e",
    "bridge_attrition.py": "9711c4af3099fbe791fc07a1e268c6dc7e41a5e22e81d96fd2e1b5e6022bf94a",
}
LIGHT = r" (?:la luz|las luces)"
WISH = r"(?:quiero|te pido|necesito) que "
MODAL = r"(?:pod[eé]s|puedes|podrías) "
ASK = (
    r"(?:decime|dime|me dec[ií]s|me dices|me pod[eé]s decir|me podr[ií]as decir"
    r"|me puedes decir|pod[eé]s decirme|podr[ií]as decirme|puedes decirme) "
)
TIME = r"qu[eé] (?:hora (?:es|ten[eé]s|tenemos)|horas son)"
CLOCK = rf"(?:(?:{ASK})?{TIME}|{ASK}la hora)(?: ahora)?"
YELLOW = r"(?:pon[eé]|poneme|pon) (?:amarilla la luz|amarillas las luces)"


def _body(text, opener, closer):
    if text.startswith(opener):
        return text[1:-1] if text.endswith(closer) else ""
    return text[:-1] if text.endswith((".", closer)) else text


def _courtesy(text, leading):
    for phrase in ("por favor", "porfa"):
        for separator in (", ", " "):
            if leading and text.startswith(phrase + separator):
                return text.removeprefix(phrase + separator), True
            if text.endswith(separator + phrase):
                return text.removesuffix(separator + phrase), False
    return text, False


def literal(shadow):
    """A publication screen only. Never infer or authorize a household plan."""
    old = formulas.literal(shadow)
    if old is not None:
        return old
    if type(shadow) is not str or not re.fullmatch(
        r"[a-zA-ZáéíóúÁÉÍÓÚ, ¡!¿?.]+", shadow
    ):
        return None
    name, _, body = re.sub(" +", " ", shadow.strip(" ").lower()).partition(" ")
    if name not in ("nexa", "nexa,"):
        return None

    question = _body(body, "¿", "?")
    if re.fullmatch(CLOCK, _courtesy(question, False)[0]):
        return "time"
    if re.fullmatch(MODAL + "apagar" + LIGHT, question):
        return "off"
    if re.fullmatch(MODAL + "(?:prender|encender)" + LIGHT, question):
        return "on"

    imperative = _body(body, "¡", "!")
    if re.fullmatch(YELLOW, imperative):
        return "yellow"
    core, leading = _courtesy(imperative, True)
    if re.fullmatch(WISH + r"apagu[eé]s" + LIGHT, core):
        return "off"
    if re.fullmatch(WISH + r"(?:prend[aá]s|enciendas|encend[aá]s)" + LIGHT, core):
        return "on"
    if imperative != core:
        for category, pattern in prior.SWITCH.items():
            if re.fullmatch(pattern, core):
                return category
            group = "room_" + category
            if (
                not body.startswith("¡")
                and not (leading and core.partition(" ")[0].endswith("me"))
                and re.fullmatch(formulas.ADDITIONS[group], core)
            ):
                return group
    return None


def screen(root):
    # Re-establish the slots from occupancy alone. Freeze all three screens
    # before opening the original BA5 report, references or simulation receipts.
    ba4, ba5 = formulas.screen(root)
    pins = json.loads(
        src.read(root, "rc34ba1/summary.json", front.SUMMARY),
        object_pairs_hook=src.unique,
    )["inputs"]
    candidate = {}
    for split in ba.GRID:
        name = f"rc25pre2-cur-{split}/capture.jsonl"
        current = src.mapping(src.read(root, name, pins[name]))
        name = f"rc26br2-{split}/capture.jsonl"
        events = src.mapping(src.read(root, name, pins[name]))
        require(list(current) == list(events), "capture_order")
        for key, event in events.items():
            clips = event["clips"]
            if current[key]["clips"] or not clips:
                continue
            require(len(clips) == 1 and key in ba5 and key not in candidate, "slot")
            clip = clips[0]
            signature = proof.signature(clip)
            require(
                clip["kind"] == 5
                and signature == ba5[key]["clip_sha256"]
                and ba5[key]["literal"] == formulas.literal(clip["shadow"]),
                "identity",
            )
            label = literal(clip["shadow"])
            require(ba5[key]["literal"] in (None, label), "changed_category")
            candidate[key] = dict(literal=label, clip_sha256=signature)
    require(
        list(ba4) == list(ba5) == list(candidate) and len(candidate) == 117, "order"
    )
    return ba4, ba5, candidate


def _checked_baseline(root, result):
    sealed = src.read(root, *audit.BA5)
    source = json.loads(sealed, object_pairs_hook=src.unique)["source"]
    metadata = source["preflight"]["validation"]
    require(
        source["frozen"] == formulas.FROZEN
        and metadata["git"] == audit.BA5_COMMIT
        and metadata["dirty"] is False
        and metadata["lab"]["bridge_formulas.py"] == FROZEN["bridge_formulas.py"]
        and encode(dict(source=source, **result)) == sealed,
        "stale_projection",
    )


def _delta(rows, before, after, added, kept):
    # BA5's monotonicity checks apply unchanged to the two adjacent arms.
    delta = formulas._delta(before, after)
    for hits in delta["requests"].values():
        hits["ba7"] = hits.pop("ba5")
        hits["ba5"] = hits.pop("ba4")
        hits["recovered_vs_ba5"] = hits.pop("recovered_vs_ba4")
        hits["all_p12_hits_preserved"] = not hits["lost_vs_p12"]
    additions = [r for r in rows if r["id"] in added]
    controls = [r["id"] for r in rows if r["id"] in kept and r["cohort"] == "control"]
    require(
        score._counts(additions) == delta["added_publications"]
        and len(controls) == after["projected_extra_publications"]["control"],
        "publication_delta",
    )
    return dict(
        **delta,
        added_ids=[r["id"] for r in additions],
        published_control_ids=controls,
    )


def report(root):
    ba4, ba5, ba7 = screen(root)
    _, rows, evidence, samples = src.load(root)
    keys = [s.key for s in samples]
    baseline = formulas.compare(rows, evidence, keys, ba4, ba5)
    _checked_baseline(root, baseline)
    old = baseline["ba5"]
    new = score.report(rows, evidence, keys, ba7)
    new["rule"] = "literal_v3"
    kept = {k for k, choice in ba7.items() if choice["literal"] is not None}
    added = {k for k in kept if ba5[k]["literal"] is None}
    total = [row for split in ba.GRID for row in rows[split]]
    pooled = _delta(total, old["pooled"], new["pooled"], added, kept)
    return dict(
        schema="nexa-synthetic-bridge-courtesy-v1",
        synthetic_only=True,
        production_authorized_by_report=False,
        independent_validation=False,
        ba5=old,
        ba7=new,
        delta=dict(
            by_bank={
                s: _delta(rows[s], old["by_bank"][s], new["by_bank"][s], added, kept)
                for s in ba.GRID
            },
            pooled=pooled,
        ),
        all_p12_hits_preserved=all(
            p["all_p12_hits_preserved"] for p in pooled["requests"].values()
        ),
        zero_new_control_publications=new["zero_new_control_publications"],
        zero_new_internal_control_checks=new["zero_new_internal_control_checks"],
    )


def provenance():
    require(
        all(exp.digest(exp.LAB / name) == pin for name, pin in FROZEN.items()),
        "protocol",
    )
    return dict(frozen=FROZEN, prior=audit.provenance())


def run(root, label, verify=None):
    require(
        root == exp.outside(root)
        and root.is_dir()
        and re.fullmatch("ba7p-[a-z0-9]{1,16}", label),
        "destination",
    )
    path = root / (label + ".json")
    if verify is None:
        require(not path.exists() and not path.is_symlink(), "file")
    else:
        require(re.fullmatch("[0-9a-f]{64}", verify), "pin")
        src.read(root, path.name, verify)
    source = provenance()
    data = encode(dict(source=source, **report(root)))
    require(
        encode(dict(source=source, **report(root))) == data and source == provenance(),
        "changed",
    )
    digest = sha(data)
    if verify is None:
        front._publish(path, data)
    require(
        src.read(root, path.name, digest) == data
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
        print("BA7-P rejected")
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
