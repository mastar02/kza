"""No inference or score enters the deterministic two-origin control grid."""

from collections import Counter, defaultdict

import array_lab as lab
import corpus
from experiment import require

TAGS = {
    "no_call": (range(17, 31), [24, *range(29, 34), *range(42, 48)], 4),
    "phonetic": (range(31, 39), range(25, 29), 3),
    "conversation": (range(39, 53), range(39, 42), 3),
    "mention": (range(53, 56), range(34, 39), 2),
    "negation": ([56, 57], [0, 1, 6, 8, 17, 23], 2),
    "cancellation": ([], [15, 16], 2),
    "other_directed": (
        [],
        [2, 3, 4, 5, 7, 9, 10, 11, 12, 13, 14, 18, 19, 20, 21, 22],
        2,
    ),
}
GROUPS = 18
SHIFT_A = 8
PROFILE = lab.PROFILES["clear"]


def category(tag):
    if tag == "mention":
        return "mentioned"
    if tag in ("negation", "cancellation", "other_directed"):
        return "addressed"
    return "unnamed"


def rank(x):
    return lab.fixed(f"controls/{x[0]}/{x[1]}"), x


def controls():
    first, remaining = [], []
    for tag, (tune, guard, n) in TAGS.items():
        values = sorted(
            [(s, i, tag) for s, ids in (("tune", tune), ("guard", guard)) for i in ids],
            key=rank,
        )
        first.extend(values[:n])
        remaining.extend(values[n:])
    require(len(first) == GROUPS, "unbalanced_smoke")
    ordered = sorted(first, key=rank) + sorted(remaining, key=rank)
    negatives = {
        (s, i)
        for s in ("tune", "guard")
        for i, (_, expected) in enumerate(corpus.phrases(s))
        if expected == "none"
    }
    require(
        len(ordered) == len(negatives) == 89
        and {(s, i) for s, i, _ in ordered} == negatives,
        "changed_control_inventory",
    )
    return ordered


def group_codes():
    # Each (voice, media phrase) appears at both offsets. The third voice
    # differs from the program's own voice and its baked-in second speaker.
    return [(i % 3, 39 + i // 6, 16 * (i % 2)) for i in range(GROUPS)]


def assignment():
    # Alternate offsets within each class (the two odd fast strata start
    # on opposite sides). Balance speaker use by offset, then source split.
    tags, speakers, assigned, groups = Counter(), Counter(), Counter(), Counter()
    pairs = []
    codes = group_codes()
    for n, (split, index, tag) in enumerate(controls()):
        offset = (tags[tag] + int(tag == "conversation")) % 2
        candidates = [
            (
                assigned[offset, v],
                speakers[split, v],
                groups[g],
                lab.fixed(f"{split}/{index}/{g}"),
                g,
            )
            for g, (v, j, delay) in enumerate(codes)
            if delay == 16 * offset
            and (split, index) != ("guard", j)
            and groups[g] < (1 if n < GROUPS else 5)
        ]
        require(candidates, "no_disjoint_media_slot")
        g = min(candidates)[-1]
        v, j, shift = codes[g]
        tags[tag] += 1
        speakers[split, v] += 1
        assigned[offset, v] += 1
        groups[g] += 1
        a = f"{split}-{(v+2)%3}-{index:03}-0"
        b = f"guard-{v}-{j:03}-3"
        pairs.append((a, b, g, tag, shift))
    return pairs


def trials(group, seed, sample):
    order = sorted(range(4), key=lambda r: lab.fixed(f"controls/order/{group}/{r}"))
    return [
        dict(sample=sample, profile="clear", rotation=k, order=release, seed=seed)
        for k in range(4)
        for release in (order, order[::-1])
    ]


def make(cases, full):
    pairs = assignment()
    keys = sorted({key for a, b, *_ in pairs for key in (a, b)})
    ids = {k: i for i, k in enumerate(keys)}
    samples = [
        {
            field: cases[key][field]
            for field in ("id", "sha256", "onset", "end", "samples")
        }
        for key in keys
    ]
    lengths = defaultdict(int)
    for a, b, g, tag, shift in pairs:
        x, y = cases[a], cases[b]
        require(
            x["request"] is y["request"] is False
            and x["profile"] == "near"
            and y["profile"] == "overlap"
            and x["voice"] != y["voice"]
            and x["text"] != y["text"]
            and not y["named"]
            and x["named"] == (category(tag) == "addressed"),
            "invalid_control_pair",
        )
        lengths[g] = max(
            lengths[g],
            x["samples"] // lab.FRAME + SHIFT_A,
            y["samples"] // lab.FRAME + shift,
        )
    scenes = []
    labels = []

    def add(a, b, g, tag, shift):
        seed = lab.fixed("controls/noise/" + str(g))
        frames = lengths[g] + max(PROFILE["delay"])
        ia, ib = ids.get(a), ids.get(b)
        scenes.append(
            dict(
                a=ia,
                b=ib,
                shift_b=shift,
                frames=frames,
                seed=seed,
                trials=trials(g, seed, ia if a else ib),
            )
        )
        # These fields never reach a detector or a room pipeline.
        active = [cases[k]["samples"] for k in (a, b) if k]
        labels.append(
            dict(
                group=g,
                control=a,
                media=b,
                split=a.split("-")[0] if a else "guard",
                tag=tag,
                category=category(tag),
                mix="ab" if a and b else "a" if a else "b",
                order=("media_leads" if not shift else "control_leads")
                if a and b
                else "single",
                offset_samples=(
                    cases[b]["onset"]
                    + shift * lab.FRAME
                    - cases[a]["onset"]
                    - SHIFT_A * lab.FRAME
                    if a and b
                    else None
                ),
                frames=frames,
                longest_input_frames=max(active) // lab.FRAME,
            )
        )

    for a, b, g, tag, shift in pairs[: None if full else GROUPS]:
        add(a, None, g, tag, shift)
        add(a, b, g, tag, shift)
    for _, b, g, _, shift in pairs[:GROUPS]:
        add(None, b, g, "media", shift)
    require(len(scenes) == (196 if full else 54), "wrong_scene_grid")
    return dict(profile=PROFILE, samples=samples, scenes=scenes), labels
