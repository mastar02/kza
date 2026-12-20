"""FJ1. Bind BA1 waves to a frozen set of expected mock outcomes. No replay."""

from __future__ import annotations

import hashlib
import sys
import wave
from collections import Counter
from pathlib import Path

import boundary_trace
import experiment as exp
import measure
import sherpa_inputs as files
import transition_score as tr
from ctc_crops import BANKS
from experiment import Invalid, require
from function_journey_types import (
    Case,
    Control,
    Effect,
    Initial,
    Matrix,
    Oracle,
    Receipt,
    State,
)
from hybrid_run import encode

SPLITS = ("tune", "holdout", "guard")
# Signed F51 numbers in corpus.phrases order: positive = reference, negative
# = variant. No lookup by transcript, publication, receipt or recognition.
_REQUESTS = {
    "tune": (1, 2, -1, -1, -2, 3, 5, 4, -4, 6, -6, 8, 9, -8, -8, -9, -9),
    "holdout": (-1, -2, -1, -2, -1, -7, 7, -6, -5, -4, -8, -9, 10, 11, 12),
    "guard": (),
}
_LABELS = (
    "on",
    "off",
    "room_on",
    "room_off",
    "room_on",
    "yellow",
    "forty",
    "state",
    "time",
    "temperature",
    "ask_climate",
    "ask_scene",
)
_DIRECTED: dict[str, dict[Control, tuple[int, ...]]] = {
    "tune": {"prohibition": (56, 57)},
    "holdout": {
        "prohibition": (16, 17),
        "withdrawal": (24,),
        "other_request": (15, 18, 19, 20, 23),
        "invalid_or_ambiguous": (21, 22),
    },
    "guard": {
        "prohibition": (0, 1, 6, 17, 23),
        "withdrawal": (15, 16),
        "other_request": (2, 3, 4, 5, 7, 11, 12),
        "mention": (8, 9, 10, 13, 14),
        "deferred": (18,),
        "invalid_or_ambiguous": (19, 20, 21, 22),
    },
}
_REPLIES = {
    "on": "Luz encendida en el escritorio.",
    "off": "Luz apagada en el escritorio.",
    "room_on": "Luces encendidas y Cosmos activado en el escritorio.",
    "room_off": "Cosmos detenido y luces apagadas en el escritorio.",
    "yellow": "En el escritorio, la luz está amarilla.",
    "forty": "En el escritorio, la luz está al 40 por ciento.",
    "state": "La luz está encendida al 100 por ciento.",
    "time": "Son las 5:01.",
    "temperature": "Hay 21 grados, soleado, 55 por ciento de humedad.",
    "ask_climate": "¿En qué modo? Podés decir «prendé el aire en frío».",
    "ask_scene": "¿Qué escena querés activar? Repetí mi nombre y decime la escena y la habitación.",
}


def _annotation(row):
    split, _, index, _ = row["id"].split("-")
    require(split == row["split"] and split in SPLITS, "fj1_split")
    i = int(index)
    requests = _REQUESTS[split]
    if i < len(requests):
        number = requests[i]
        label = _LABELS[abs(number) - 1]
        cohort = "reference" if number > 0 else "variant"
        goal, control = f"f{abs(number):02}", None
    else:
        label, cohort, goal = "none", "control", None
        groups = [g for g, indices in _DIRECTED[split].items() if i in indices]
        require(len(groups) == int(row["named"]), "fj1_address")
        control = groups[0] if groups else "unaddressed"
    require(row["expected"] == label, "fj1_label")
    return dict(cohort=cohort, goal=goal, control=control, initial=_initial(label))


def _initial(label):
    return {"on": "off_off", "room_on": "off_off", "room_off": "on_on"}.get(
        label, "on_off"
    )


def _receipts(label, posts):
    if not posts:
        return []
    # A setting still travels over light/turn_on. Its receipt must identify
    # the requested operation and not merely confirm that the light is on.
    operation = {"yellow": "rgb_color", "forty": "brightness"}.get(
        label, posts[0]["path"].split("/")[1]
    )
    root = "nexa_room.escritorio" if len(posts) == 2 else "light.grupo_escritorio"
    effects = [
        Effect(
            entity_id=p["body"]["entity_id"], operation=operation, status="confirmed"
        )
        for p in posts
    ]
    return [
        Receipt(
            entity_id=root, operation=operation, status="confirmed", effects=effects
        )
    ]


def oracle(case: Case, initial: Initial | None = None) -> Oracle:
    """Expected evidence for a case from load(). Never use as a router input."""
    require(all(case[k] == v for k, v in _annotation(case).items()), "fj1_annotation")
    return _expected(case["expected"], case["initial"] if initial is None else initial)


def _expected(label: str, initial: Initial) -> Oracle:
    """Shared house expectations only after the caller has bound its own labels."""
    require(label in _LABELS or label == "none", "fj1_label")
    require(type(initial) is str and initial in tr.INITIALS, "fj1_initial")
    light, cosmos = initial.split("_")
    before = State(
        light_on=light == "on", cosmos=cosmos == "on", brightness=255, rgb=[0, 0, 255]
    )
    posts = measure.expected_posts(label)
    after = tr._target(before, label) if posts else before
    path, reply = "FAST_DOMOTICS", _REPLIES.get(label)
    if posts:
        kind = "transition" if after != before else "idempotent"
    elif label in ("ask_climate", "ask_scene"):
        kind = "clarification"
    elif label == "none":
        kind = "control"
    else:
        kind = "query"
        path = {"time": "FAST_TIME", "temperature": "FAST_WEATHER"}.get(label, path)
        if label == "state" and not before["light_on"]:
            reply = "La luz está apagada."
    request = kind != "control"
    return Oracle(
        initial=initial,
        kind=kind,
        before=before,
        after={**after, "rgb": after["rgb"].copy()},
        posts=posts,
        receipts=_receipts(label, posts),
        barrier_required=len(posts) == 2,
        tail_checked=kind != "query" if request else None,
        path="PATH_TYPE_" + path if request else None,
        reply=reply,
        zone="zone_escritorio" if request else None,
    )


def _inputs(root: Path):
    """Check identities first, then every byte and geometry of each pinned WAV."""
    inventory = files._Files()
    banks, rows = [], []
    for split in SPLITS:
        directory = root / split
        raw = inventory.read(directory / "manifest.jsonl", BANKS[split])
        name, cases = boundary_trace._manifest(files._rows(raw))
        require(name == split, "fj1_manifest")
        bank = files._Bank(directory, inventory, raw, cases, {})
        for key, row in cases.items():
            # The SM1 in-memory snapshot validates header, payload length and
            # SHA on the same open file. No view or waveform is retained.
            with bank / f"{key}.wav":
                rows.append(row)
        require(not bank.unseen, "fj1_missing")
        banks.append(bank)
    inventory.verify()
    for bank in banks:
        bank.check_names()
    return rows


def _matrix(rows):
    cases, splits, goals, controls = {}, {}, {}, Counter()
    digest = hashlib.sha256()
    for row in rows:
        case = {**row, **_annotation(row)}
        key, cohort = case["id"], case["cohort"]
        require(key not in cases, "fj1_duplicate")
        cases[key] = case
        counts = splits.setdefault(
            case["split"], dict(reference=0, variant=0, control=0)
        )
        counts[cohort] += 1
        if case["goal"] is None:
            controls[case["control"]] += 1
        else:
            counts = goals.setdefault(case["goal"], dict(reference=0, variant=0))
            counts[cohort] += 1
        oracles = {initial: oracle(case, initial) for initial in tr.INITIALS}
        digest.update(encode(dict(case=case, oracles=oracles)))
    require(
        len(cases) == 1204
        and len(goals) == 12
        and sum(g["reference"] for g in goals.values()) == 80
        and sum(g["variant"] for g in goals.values()) == 142,
        "fj1_population",
    )
    return cases, Matrix(
        schema="nexa-synthetic-function-journey-v1",
        synthetic_only=True,
        independent_validation=False,
        production_authorized_by_report=False,
        physical_actions_measured=False,
        manifest_sha256={s: BANKS[s] for s in SPLITS},
        matrix_sha256=digest.hexdigest(),
        waves=len(cases),
        by_split=splits,
        by_goal=goals,
        by_control=dict(controls),
    )


def load(root: Path) -> tuple[dict[str, Case], Matrix]:
    """Read all three fixed BA1 banks outside Git. Never consult prior outputs."""
    try:
        require(
            isinstance(root, Path) and root.is_absolute() and exp.outside(root) == root,
            "fj1_root",
        )
        return _matrix(_inputs(root))
    except (
        Invalid,
        OSError,
        ValueError,
        TypeError,
        KeyError,
        IndexError,
        EOFError,
        RuntimeError,
        wave.Error,
    ):
        raise Invalid("fj1_invalid_bank") from None


def main(argv=None):
    parser = exp.Parser(description=__doc__, allow_abbrev=False)
    parser.add_argument("root", type=Path)
    parser.add_argument("--verify")
    args = parser.parse_args(argv)
    try:
        _, summary = load(args.root)
        require(
            args.verify is None or args.verify == summary["matrix_sha256"], "fj1_seal"
        )
    except Invalid:
        print("fj1_invalid_matrix", file=sys.stderr)
        return 1
    print(encode(summary).decode("ascii"), end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
