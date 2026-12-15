"""IPA evidence only. No transcript, command label or timing annotation as input."""

from collections import defaultdict
from dataclasses import dataclass

import ctc_crops as crops
import initial_ctc as ctc
from experiment import require

# Disjoint token classes. Vocab uses U+0261, not Latin g. The model emits
# individual IPA symbols and has no word separator or stress annotations.
PHONES = {
    "a": "aɑɐ",
    "e": "eɛ",
    "i": "iɪ",
    "o": "oɔ",
    "d": "dð",
    "g": "ɡɣ",
    "n": "nŋ",
    "r": "ɾrɹ",
    "s": "szθ",
}
PATTERNS = {
    "prender": ("prende", "prenda"),
    "encender": ("ensende", "ensenda", "ensjende", "ensjenda", "ensiende", "ensienda"),
    "apagar": ("apaga", "apage"),
    "no": ("no",),
    # Deliberately weak rivals, never a classifier of grammatical mood.
    # "aprende" alone also occurs in "Nexa prendé" without a boundary.
    "rival": (
        "aaprende",
        "prendi",
        "apagad",
        "apagaste",
        "esta",
        "komo",
        "ke",
        "kjen",
        "si",
        "frase",
        "dise",
        "kansela",
        "ora",
    ),
}
FAMILIES = ("prender", "encender", "apagar")
ABSTAIN = "abstain"
VETO = 0.025
NAME = crops.Rule(0.025, 6, 1)


class Contains:
    """Probability of at least one occurrence under the raw CTC frame posterior."""

    def __init__(self, patterns, vocab):
        require(all(len(p) >= 2 for p in patterns), "short_pattern")
        alphabet = {
            vocab[c]: letter
            for letter in sorted(set("".join(patterns)))
            for c in PHONES.get(letter, letter)
        }
        prefixes = sorted({p[:i] for p in patterns for i in range(len(p))})
        self.edges = []
        for prefix in prefixes:
            links = {}
            for token, letter in alphabet.items():
                suffix = prefix + letter
                if suffix.endswith(patterns):
                    links[token] = ctc.ACCEPT
                else:
                    # An overlapping start can survive a mismatch.
                    while suffix not in prefixes:
                        suffix = suffix[1:]
                    if suffix:
                        links[token] = prefixes.index(suffix)
            self.edges.append(links)
        self.columns = set(alphabet) | {ctc.BLANK}

    def posterior(self, frames):
        pending = {(0, ctc.BLANK): 1.0}
        hit = 0.0
        for frame in frames:
            following = defaultdict(float)
            for (state, last), mass in pending.items():
                if state:
                    following[state, ctc.BLANK] += mass * frame.get(ctc.BLANK, 0)
                    if last:
                        following[state, last] += mass * frame.get(last, 0)
                for token, dest in self.edges[state].items():
                    if token == last or not (step := mass * frame.get(token, 0)):
                        continue
                    if dest == ctc.ACCEPT:
                        hit += step
                    else:
                        following[dest, token] += step
            # Any other symbol resets the suffix. The empty state cannot
            # follow a raw token that starts a match, so it needs no last ID.
            rest = 1.0 - hit - sum(following.values())
            require(rest >= -1e-9 and hit >= 0, "invalid_ctc_mass")
            following[0, ctc.BLANK] = max(rest, 0.0)
            pending = {k: v for k, v in following.items() if v}
        return min(1.0, hit)


def polarity(family):
    if family == ABSTAIN:
        return ABSTAIN
    return "off" if family == "apagar" else "on"


@dataclass(frozen=True)
class Evidence:
    named: bool
    prender: float
    encender: float
    apagar: float
    no: float
    rival: float

    def choose(self, cutoff, *, conservative):
        top, second, _ = sorted(
            ((getattr(self, family), family) for family in FAMILIES), reverse=True
        )
        if top[0] < cutoff or top[0] <= 4 * second[0]:
            return ABSTAIN
        opposite = min(self.apagar, max(self.prender, self.encender))
        if conservative and (
            not self.named or max(opposite, self.no, self.rival) >= VETO
        ):
            return ABSTAIN
        return top[1]


class Detector(crops.Boundary):
    def __init__(self, vocab):
        super().__init__(vocab)
        self.patterns = {k: Contains(v, vocab) for k, v in PATTERNS.items()}
        self.columns = sorted(
            set(self.columns).union(*(p.columns for p in self.patterns.values()))
        )

    def posterior(self, frames):
        frames = list(frames)
        return Evidence(
            named=NAME(super().posterior(frames)),
            **{k: p.posterior(frames) for k, p in self.patterns.items()},
        )
