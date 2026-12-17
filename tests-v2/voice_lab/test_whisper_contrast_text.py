"""WLA2 script contracts, with no speech synthesis, weights or sample files."""

import hashlib
import re
from collections import Counter
from dataclasses import replace
from itertools import product

import pytest

import corpus
import measure
import polarity_corpus_text as vp
import whisper_contrast_text as w2
from experiment import Invalid
from hybrid_run import encode, sha
from nbest import fingerprint

ROLES = ("on", "off", "rival", "bare", "quote", "negative")
RIVALS = ("Alexa", "Nexo", "Neza", "Nexus", "Mexa", "Nela")
NEGATIVE = {
    "prendé": "no prendas",
    "prendeme": "no me prendas",
    "encendé": "no enciendas",
    "encendeme": "no me enciendas",
    "apagá": "no apagues",
    "apagame": "no me apagues",
}


def test_new_targets_and_complete_normalized_scripts_disjoint_from_prior_texts():
    lines, info = w2.inventory()
    prior = vp.excluded() | {tuple(measure.words(s.text)) for s in vp.inventory()[0]}
    actual = {tuple(measure.words(s.text)) for s in lines}
    assert len(actual) == info["texts"] == 360
    assert len(prior) == info["excluded"] == 656
    assert actual.isdisjoint(prior)
    assert info["excluded_sha256"] == fingerprint(sorted(prior))
    tails = {tuple(measure.words(t)) for t in w2.DESTINATIONS}
    assert len(tails) == 60
    assert all(t != phrase[-len(t) :] for t in tails for phrase in prior)


def test_contrasts_keep_the_entire_body_and_preserve_every_negation():
    lines, _ = w2.inventory()
    matched = Counter()
    forms = Counter()
    for g in range(60):
        group = lines[g * 6 : g * 6 + 6]
        on, off, rival, bare, quote, negative = group
        assert tuple(s.role for s in group) == ROLES
        assert tuple(s.label for s in group) == ("on", "off") + ("reject",) * 4
        assert {s.group for s in group} == {g}
        assert {s.phrase for s in group} == {f"g{g:02}"}
        target = w2.DESTINATIONS[g]
        positive = {s.parts()[1]: s.label for s in (on, off)}
        assert on.parts()[1] in {
            f"{verb} {target}"
            for verb in ("prendé", "prendeme", "encendé", "encendeme")
        }
        assert off.parts()[1] in {f"apagá {target}", f"apagame {target}"}
        assert on.parts()[0] == off.parts()[0] == "Nexa"
        name, body = rival.parts()
        assert name in RIVALS
        matched[name, positive[body]] += 1
        assert bare.text == body
        verb = body.split()[0]
        forms[verb] += 1
        assert bare.parts() == (verb, target)
        intro, quoted = quote.parts()
        assert intro.endswith(" Nexa") and len(intro.split()) >= 2
        assert quoted == body
        assert negative.parts() == ("Nexa", f"{NEGATIVE[verb]} {target}")
        for s in group:
            left, right = s.parts()
            assert left + (" " if s.role == "bare" else ", ") + right == s.text
    assert matched == {(name, k): 5 for name in RIVALS for k in ("on", "off")}
    assert forms["apagá"] == forms["apagame"] == 15
    assert forms["prendé"] + forms["prendeme"] == 15
    assert forms["encendé"] + forms["encendeme"] == 15


def test_deterministic_grid_and_identity_match_the_generator_contract():
    examples, meta = w2.grid()
    assert w2.grid() == (examples, meta)
    assert w2.VOICES == tuple(corpus.VOICES["tune"])
    assert len(examples) == len({e.key for e in examples}) == w2.ROWS == 2160
    keys = product(range(3), range(60), ROLES, ("near", "far"))
    counts = Counter()
    pairs = Counter()
    for e, (v, g, role, p) in zip(examples, keys, strict=True):
        assert (e.voice, e.line.group, e.line.role, e.profile) == (v, g, role, p)
        assert re.fullmatch(r"w2-[0-9a-f]{24}", e.key)
        assert e.pause_ms == (0, 0, 0, 160, 320, 480)[(g + 2 * v) % 6]
        assert e.seed == 520000 + 2 * (60 * v + g) + int(p == "far")
        assert e.identity() == dict(
            id=e.key,
            label=role if role in ("on", "off") else "reject",
            voice=v,
            phrase=f"g{g:02}",
            profile=p,
            role=role,
            pause_ms=e.pause_ms,
            seed=e.seed,
            text_sha256=hashlib.sha256(e.line.text.encode("utf-8")).hexdigest(),
        )
        counts[v, p, e.line.label, e.pause_ms] += 1
        pairs[e.seed] += 1
    assert pairs == dict.fromkeys(range(520000, 520360), 6)
    assert len(meta["cells"]) == len(counts) == 72
    assert meta["cells"] == [
        dict(voice=v, profile=p, label=k, pause_ms=ms, rows=n)
        for (v, p, k, ms), n in sorted(counts.items())
    ]
    assert sha(encode([e.identity() for e in examples])) == (
        "15057bd7f16183d2fccf15d4fd79607886ed77843f49178d1479815737393cd1"
    )
    assert sha(encode(meta)) == (
        "567ef199ab911fba55a3e2fa69479970c4d8d949722436bca573487efc602ba3"
    )


@pytest.mark.parametrize("bad", ["duplicate", "prior", "rival", "quote", "pause_grid"])
def test_reject_accidental_lexical_or_schedule_drift(monkeypatch, bad):
    if bad in ("duplicate", "prior"):
        target = "LA LUZ DEL ZAGUAN" if bad == "duplicate" else "el velador de nogal"
        monkeypatch.setattr(w2, "DESTINATIONS", (*w2.DESTINATIONS[:-1], target))
    elif bad == "pause_grid":
        monkeypatch.setattr(w2, "PAUSES", (0,) * 6)
    else:
        group = w2._group

        def altered(g, target):
            lines = list(group(g, target))
            if g == 0:
                i = ROLES.index(bad)
                replacement = (
                    "Nexo, " + lines[2].parts()[1]
                    if bad == "rival"
                    else "Dije Nexa, " + lines[1].parts()[1]
                )
                lines[i] = replace(lines[i], text=replacement)
            return tuple(lines)

        monkeypatch.setattr(w2, "_group", altered)
    with pytest.raises(Invalid):
        w2.grid()
