"""Competing CTC paths at the name/verb boundary. PCM only, no labels."""

from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import dataclass, fields

from experiment import require
from initial_ctc import BLANK
from verb_ctc_phonemes import PHONES, VETO, Detector

# IPA classes follow the original name recognizer for the first five labels,
# then the lexical probe. Distinct raw vowel IDs must not collapse together.
LEAD = "neksa"
NAME = ("n", "eɛ", "kɡɣ", "sz", "aɑɐ")
VERB = {LEAD + "apaga": "split", LEAD + "paga": "shared"}
RIVALS = (
    "apara",
    "para",
    "papa",
    "tapaba",
    "aprende",
    "prende",
    "ensende",
    "ensjende",
    "esta",
    "komo",
    "ke",
    "porke",
    "repeti",
    "eʝa",
    "eʃa",
    "eʎa",
    "no",
)
CUTOFF = VETO


@dataclass(frozen=True)
class Evidence:
    named: bool
    previous: bool
    anchor: float
    split: float
    shared: float
    dental: float
    rhotic: float
    terminal: float
    rival: float
    negative: float

    def __post_init__(self):
        require(type(self.named) is type(self.previous) is bool, "invalid_flags")
        scores = [getattr(self, f.name) for f in fields(self)[2:]]
        require(
            all(
                type(s) in (int, float) and math.isfinite(s) and 0 <= s <= 1
                for s in scores
            )
            and sum(scores[1:]) <= 1 + 1e-8,
            "invalid_boundary",
        )

    def decisions(self):
        match = self.split + self.shared + self.rhotic + self.terminal
        against = self.rival + self.negative + self.dental
        broad = self.named and match >= CUTOFF and match > 4 * against
        rest = against + self.shared + self.rhotic + self.terminal
        separated = self.named and self.split >= CUTOFF and self.split > 4 * rest
        return {"previous": self.previous, "broad": broad, "separated": separated}


class Probe(Detector):
    """Intersect initial pronunciation alternatives with the CTC collapse rule."""

    def __init__(self, vocab):
        super().__init__(vocab)
        self.dental = tuple(vocab[k] for k in PHONES["d"])
        self.rhotic = tuple(vocab[k] for k in PHONES["r"])
        self.rivals_off = {LEAD + s for s in RIVALS}
        graph = self.graph = defaultdict(dict)
        for path in (*VERB, *sorted(self.rivals_off)):
            for i, letter in enumerate(path):
                chars = (
                    NAME[i]
                    if i < len(NAME)
                    else PHONES.get(letter, "bβ" if letter == "b" else letter)
                )
                for raw in chars:
                    links = graph[path[:i]]
                    require(
                        links.setdefault(vocab[raw], path[: i + 1]) == path[: i + 1],
                        "ambiguous_graph",
                    )
        require(
            not set(graph).intersection((*VERB, *self.rivals_off)), "overlapping_prefix"
        )
        self.columns = sorted(
            set(self.columns).union(
                self.dental, self.rhotic, *(d.keys() for d in graph.values())
            )
        )

    def boundary(self, frames):
        pending = {("", BLANK): 1.0}
        scores = dict.fromkeys(
            (
                "anchor",
                "split",
                "shared",
                "dental",
                "rhotic",
                "terminal",
                "rival",
                "negative",
            ),
            0.0,
        )
        for i, frame in enumerate(frames):
            following = defaultdict(float)
            blank = frame.get(BLANK, 0)
            dental = sum(frame.get(k, 0) for k in self.dental)
            rhotic = sum(frame.get(k, 0) for k in self.rhotic)
            for (state, last), mass in pending.items():
                following[state, BLANK] += mass * blank
                same = frame.get(last, 0) if last != BLANK else 0
                if same:
                    following[state, last] += mass * same
                if state in VERB:
                    # The first emitted label after final /a/. All symbols
                    # outside the selected columns count in the residual.
                    rest = 1.0 - blank - same - dental - rhotic
                    require(rest >= -1e-9, "bad_continuation_mass")
                    scores["dental"] += mass * dental
                    scores["rhotic"] += mass * rhotic
                    scores[VERB[state]] += mass * max(0.0, rest)
                    continue
                if not state and i >= self.limit:
                    continue
                for token, dest in self.graph[state].items():
                    if token == last or not (p := mass * frame.get(token, 0)):
                        continue
                    if dest in self.rivals_off:
                        scores["negative" if dest == LEAD + "no" else "rival"] += p
                    else:
                        if dest == LEAD:
                            scores["anchor"] += p
                        following[dest, token] += p
            pending = {k: v for k, v in following.items() if v}
            if not pending:
                break
        scores["terminal"] = sum(p for (s, _), p in pending.items() if s in VERB)
        anchor = scores.pop("anchor")
        require(
            0 <= anchor <= 1 + 1e-9 and sum(scores.values()) <= anchor + 1e-9,
            "bad_anchor_mass",
        )
        # Avoid interpreting underflow in an effectively impossible name path.
        return {
            "anchor": min(1.0, anchor),
            **{
                k: min(1.0, v / anchor) if anchor >= 1e-12 else 0.0
                for k, v in scores.items()
            },
        }

    def posterior(self, frames):
        frames = list(frames)
        prior = super().posterior(frames)
        return Evidence(
            named=prior.named,
            previous=prior.choose(VETO, conservative=True) == "apagar",
            **self.boundary(frames),
        )
