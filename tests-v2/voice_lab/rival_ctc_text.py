"""Strictly subtractive acoustic checks. No labels or target-device lexicon."""

import math
import unicodedata

import numpy as np

import measure
import name_controls
import rate_views as rate
import rival_ctc_paths as paths
import third_vote_report
import time_origin_score
import word_gap_score
from experiment import require
from nbest import fingerprint

FLOOR = 1e-5
ODDS = 4
MAX_CHARS = 96
VIEWS = ("text", "greedy", "prefix", "mass", "rivals", "final")
OFF = ("apaga", "apagame")
ON = ("prende", "prendeme", "encende", "encendeme", "enciende")
NAME_VARIANTS = ("nexa", "neksa", "necsa")
RIVALS = tuple(k.lower() for k in name_controls.NAMES[1:])
QUOTES = word_gap_score.QUOTE | {"dice", "diciendo", "pregunto", "escucho", "palabra"}
CORRECTIONS = time_origin_score.CORRECTION | {"cancelo", "correccion", "olvidalo"}
CLAUSES = {
    "y",
    "o",
    "pero",
    "si",
    "que",
    "dentro",
    "despues",
    "cuando",
    "mientras",
    "luego",
    "primero",
    "entonces",
}
QUOTE_MARKS = frozenset("\"'«»”“‘’")
FORMATTING = str.maketrans({c: " " for c in ".,!¡"})


def folded(text: str) -> str | None:
    """Preserve Spanish ñ. Reject unsupported tokens instead of dropping them."""
    value = unicodedata.normalize("NFC", text.lower()).translate(paths.FOLD)
    value = " ".join(value.translate(FORMATTING).split())
    if len(value) <= MAX_CHARS and set(value) <= paths.LETTERS | {" "}:
        return value
    return None


def warning(text: str) -> str | None:
    words = measure.words(text)
    if rate.markers(words):
        return "negative"
    if CORRECTIONS.intersection(words):
        return "correction"
    if QUOTES.intersection(words) or QUOTE_MARKS.intersection(text):
        return "quote"
    if "?" in text or "¿" in text:
        return "question"
    return None


def proposal(text: str, other: str) -> tuple[str | None, int | None]:
    """A risk probe for an existing phrase, not a command recognizer."""
    if reason := warning(text):
        return reason, None
    phrase = folded(text)
    if phrase is None:
        return "unsupported", None
    words = phrase.split()
    if not words or words[0] != "nexa":
        return "no_initial_name", None
    if words.count("nexa") != 1 or CLAUSES.intersection(words):
        return "multiple_clauses", None
    index = 3 if words[1:3] == ["por", "favor"] else 2 if words[1:2] == ["porfa"] else 1
    if index >= len(words) or words[index] not in (*ON, *OFF):
        return "no_direct_verb", None
    if len(words) <= index + 1 or words[index + 1 :] in (["por", "favor"], ["porfa"]):
        return "no_object", None
    if word_gap_score.RISK.intersection(words[index + 1 :]):
        return "second_action", None
    if reason := warning(other):
        return "other_" + reason, None
    if rate.polarity(measure.words(other)) not in ("none", rate.polarity(words)):
        return "other_polarity", None
    return None, index


def alternatives(text: str, index: int, other: str, free: str | None) -> dict[str, str]:
    """Map each normalized string to exactly one family. Never change the noun."""
    source = folded(text).split()
    head, verb, tail = source[:index], source[index], source[index + 1 :]
    labels = {}

    def add(group: str, words: list[str]) -> None:
        if "nexa" in words:
            i = words.index("nexa")
            for name in NAME_VARIANTS:
                labels.setdefault(" ".join([*words[:i], name, *words[i + 1 :]]), group)
        else:
            labels.setdefault(" ".join(words), group)

    add("target", source)
    add("absent_name", source[1:])
    for rival in RIVALS:
        add("other_name", [rival, *source[1:]])
    for opposite in ON if verb in OFF else OFF:
        add("opposite", [*head, opposite, *tail])
    add("absent_verb", [*head, *tail])
    if verb in OFF:
        for homophone in ("paga", "a pagar", "apagar", "apagada"):
            add("other_verb", [*head, *homophone.split(), *tail])
    for negative in ("no", "nunca"):
        add("negative", [negative, *source])
        add("negative", [*head, negative, verb, *tail])
    subjunctive = (
        "apagues"
        if verb in OFF
        else "prendas"
        if verb.startswith("pr")
        else "enciendas"
    )
    for pronoun in ([], ["me"], ["la"]):
        add("negative", [*head, "no", *pronoun, subjunctive, *tail])
    for suffix in ("no", "no deja", "perdon cancela", "cancela"):
        add("correction", [*source, *suffix.split()])
    for prefix in (
        "dije",
        "dijo",
        "dice",
        "ejemplo",
        "la tele dice",
        "se escucho",
        "no le dije",
    ):
        add("quote", [*prefix.split(), *source])
    if other and (normalized := folded(other)) is not None:
        add("other_read", normalized.split())
    if free is not None:
        add("greedy", free.split())
    return labels


def _finite(value: float) -> float | None:
    return value if math.isfinite(value) else None


def _contrast(logp: np.ndarray, labels: dict[str, str], posterior: float) -> dict:
    logs = paths.log_masses(logp, sorted(labels))
    by_family = {}
    for spelling, value in logs.items():
        key = labels[spelling]
        by_family[key] = float(np.logaddexp(by_family.get(key, -math.inf), value))
    target = by_family.pop("target")
    rivals = float(np.logaddexp.reduce(list(by_family.values())))
    outside = 1.0 - math.exp(target) - math.exp(rivals)
    require(
        outside >= -1e-9 and math.exp(target) <= posterior + 1e-9, "inconsistent_mass"
    )
    return dict(
        spellings=len(labels),
        hypotheses_sha256=fingerprint(labels),
        target_log_mass=_finite(target),
        rival_log_mass=_finite(rivals),
        log_margin=_finite(target - rivals),
        outside_mass=max(0.0, outside),
        family_log_mass={k: _finite(v) for k, v in by_family.items()},
        strongest=max(by_family, key=by_family.get) if math.isfinite(rivals) else None,
        sufficient=target >= math.log(FLOOR),
        dominates=target > rivals + math.log(ODDS),
    )


def _veto(
    text: str, other: str, logp: np.ndarray, free: dict, skip: str | None = None
) -> dict:
    reason, index = proposal(text, other)
    result = dict(reason=skip or reason, views=dict.fromkeys(VIEWS, False))
    if result["reason"]:
        return result
    labels = alternatives(text, index, other, free["free"])
    evidence = _contrast(logp, labels, free["posterior"])
    blocked = warning(free["free"]) if free["free"] is not None else "unsupported"
    prefix = free["posterior"] >= FLOOR
    mass = prefix and evidence["sufficient"]
    rivals = mass and evidence["dominates"]
    result.update(
        evidence=evidence,
        free_warning=blocked,
        views=dict(
            text=True,
            greedy=free["greedy_name"],
            prefix=prefix,
            mass=mass,
            rivals=rivals,
            final=rivals and not blocked,
        ),
    )
    return result


def evaluate(logits: np.ndarray, turbo: str, shadow: str | None) -> dict:
    """Apply the fixed alternatives to observed strings only, never to a label."""
    logp, free = paths.observe(logits)
    results = dict(turbo=_veto(turbo, shadow or "", logp, free))
    if shadow is not None:
        primary = third_vote_report.words(turbo)
        results["parakeet"] = (
            results["turbo"] if shadow == turbo else _veto(shadow, turbo, logp, free)
        )
        if primary and primary == third_vote_report.words(shadow):
            results["agreement"] = results["turbo"]
        else:
            results["agreement"] = _veto("", "", logp, free, "no_agreement")
    return dict(acoustic=free, readings=results)
