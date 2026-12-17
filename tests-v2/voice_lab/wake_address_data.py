"""WN4 — partition signed training rows before adding any perturbation."""

from collections import Counter
from dataclasses import dataclass

from experiment import require
from hybrid_run import encode, sha
import wake_address_augment as noise
import wake_address_front as front
import wake_sequence_fit as old

DIRECT = ("on", "off", "payment", "negative", "retract_on", "retract_off")
OTHER = ("bare", "quote", "rival")
ROLES = DIRECT + OTHER
ARMS = ("original", "augmented")
CUT = 0.99


@dataclass
class Split:
    train: dict
    held: list
    diagnostics: list
    inventory: dict
    exposures: set


def _entries(bank):
    for index, (example, original) in enumerate(bank):
        role = example.line.role
        held = example.line.group in old.model.HOLD
        require(
            role in ROLES
            and (old.model.dec.labels(example)[0] == 1) == (role in DIRECT),
            "wn4_labels",
        )
        yield index, role, "held" if held else "train", original
        if not held:
            extra = noise.apply(original, index)
            require(len(extra) == len(original), "wn4_timing")
            yield index, role, "augmented", extra


def _extract(engine, rows):
    seen, exposures, labels, missing = set(), set(), Counter(), Counter()
    schedule = []
    train = {arm: [] for arm in ARMS}
    held, diagnostics = [], []
    for index, role, part, pcm in rows:
        y = int(role in DIRECT)
        pin = sha(pcm)
        padded = sha(pcm + bytes(-len(pcm) % (2 * front.FRAME)))
        require({pin, padded}.isdisjoint(exposures), "wn4_repetition")
        exposures.update((pin, padded))
        require((part, index) not in seen, "wn4_index")
        seen.add((part, index))
        labels[part, role] += 1
        first, closed = front.window(engine, pcm, internal=True)
        schedule.append([index, role, part, pin, first, closed is not None])
        if closed is None:
            missing[part, "no_vad" if first is None else "short"] += 1
            if part == "held":
                diagnostics.append((role, None))
            continue
        x = front.features(closed)
        e = x, y
        if part == "held":
            diagnostics.append((role, x))
            held.append(e)
        else:
            if part == "train":
                train["original"].extend((e, e))
            train["augmented"].append(e)

    inventory = dict(
        rows=len(schedule),
        rows_sha256=sha(encode(schedule)),
        exposure_sha256=sha(encode(sorted(exposures))),
        missing={
            p: {r: missing[p, r] for r in ("no_vad", "short")}
            for p in ("train", "augmented", "held")
        },
        valid_train={a: len(train[a]) for a in ARMS},
        valid_held=len(held),
    )
    return Split(train, held, diagnostics, inventory, exposures), labels


def prepare(root):
    bank = old.bank(root)
    split, labels = _extract(front.engine(root), _entries(bank))
    require(
        labels
        == Counter(
            {
                (part, role): n
                for part, n in (("train", 324), ("augmented", 324), ("held", 36))
                for role in ROLES
            }
        )
        and len(split.diagnostics) == 324
        and 0 < len(split.held) <= 324
        and all(0 < len(rows) <= 5832 for rows in split.train.values()),
        "wn4_groups",
    )
    return split


def internal(split, judge):
    by_role = {}
    for role in ROLES:
        by_role[role] = dict(total=0, missing=0, detected=0)
    values = []
    for role, x in split.diagnostics:
        group = by_role[role]
        group["total"] += 1
        if x is None:
            group["missing"] += 1
            values.append(None)
        else:
            p = judge(x)
            require(type(p) is float and 0 <= p <= 1, "wn4_score")
            group["detected"] += int(p >= CUT)
            values.append(p)
    return dict(by_role=by_role, scores_sha256=sha(encode(values)))
