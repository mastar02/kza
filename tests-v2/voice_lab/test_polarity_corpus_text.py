"""VP1-D text contracts. Do not open any bank or run a synthesizer."""

from collections import Counter, defaultdict

import pytest

import corpus
import experiment as exp
import measure
import polarity_corpus_text as text


def test_all_training_texts_are_distinct_and_exclude_only_declared_evaluation_sets(
    monkeypatch,
):
    splits = []
    original = corpus.phrases

    def visible(split):
        assert split in ("tune", "guard", "holdout")
        splits.append(split)
        return original(split)

    monkeypatch.setattr(corpus, "phrases", visible)
    scripts, check = text.inventory()
    assert splits == ["tune", "guard", "holdout"]
    assert check == dict(
        texts=360,
        excluded=296,
        excluded_sha256="bab0e196976553f190e064bf140d0c664b5c76c66b7c4e4c62b9f6914b28d4f3",
        templates_sha256="64e9b53c79b109fca83d216eaee4a595eb2450d6c5308d59681d8a1207e68ea0",
    )
    normal = {tuple(measure.words(line.text)) for line in scripts}
    banned = text.excluded()
    assert normal.isdisjoint(banned) and len(normal) == 360
    assert all(
        tuple(measure.words(t)) in banned
        for t in (
            "Nexa, apagá la luz",
            "Nexa, pagá la luz",
            "Mi vecina dijo Nexa, prendé la luz del living",
            "Nexus, ¿qué hora es ahora?",
            "Nexa, apagá el escritorio, perdón, cancelá",
        )
    )
    monkeypatch.setattr(
        text,
        "excluded",
        lambda: {tuple(measure.words("¡NEXA! PRENDE el velador de nogal."))},
    )
    with pytest.raises(exp.Invalid, match="overlap"):
        text.inventory()


def test_matched_triplets_have_one_target_and_unambiguous_positive_contrasts():
    role_count = Counter()
    verb_count = Counter()
    for d, destination in enumerate(text.DESTINATIONS):
        controls = []
        for f in range(10):
            on, off, reject = text.trio(d, f)
            assert {s.phrase for s in (on, off, reject)} == {f"d{d:02}-f{f:02}"}
            assert (on.label, off.label, reject.label) == ("on", "off", "reject")
            controls.append(reject.role)
            role_count[reject.role] += 1
            for sentence in (on, off, reject):
                lead, body = sentence.parts()
                assert measure.words(lead) + measure.words(body) == measure.words(
                    sentence.text
                )
                assert sentence.text.rstrip("?").endswith(" " + destination)
            for item, verb in zip((on, off), text.verbs(d, f), strict=True):
                verb_count[verb] += 1
                assert item.parts()[0] == "Nexa"
                assert item.text.split().count(verb) == 1 and verb in item.text.split()
                assert not set(measure.words(item.text)).intersection(
                    {"no", "o", "y", "pero"}
                )
            if reject.role == "unaddressed":
                assert reject.text in {on.parts()[1], off.parts()[1]}
            if reject.role == "quote":
                assert reject.text in {"Ella dijo " + s.text for s in (on, off)}
            if reject.role == "rival":
                assert reject.parts()[0] != "Nexa" and reject.parts()[1] in {
                    on.parts()[1],
                    off.parts()[1],
                }
            if reject.role == "no_verb":
                assert reject.text == "Nexa, " + destination
        assert sorted(controls) == sorted(text.CATEGORIES)
    assert role_count == dict.fromkeys(text.CATEGORIES, 12)
    assert verb_count == {
        w: (24 if j == 2 else 12)
        for verbs in text.PRONUNCIATIONS
        for j, w in enumerate(verbs)
    }


def test_no_voice_profile_timing_or_target_exclusive_to_one_class():
    examples, _ = text.grid()
    assert len(examples) == len({x.key for x in examples}) == 2160
    assert text.VOICES == tuple(corpus.VOICES["tune"])
    assert {v[0] for v in text.VOICES} == {
        "es_AR-daniela-high",
        "es_MX-ald-medium",
        "es_ES-sharvard-medium",
    }
    assert Counter(x.line.phrase for x in examples) == {
        f"d{d:02}-f{f:02}": 18 for d in range(12) for f in range(10)
    }
    families = defaultdict(list)
    for x in examples:
        families[x.voice, x.profile, x.line.phrase].append(x)
        assert x.pause_ms in (0, 160, 320, 480)
        assert x.identity()["id"] == x.key and "text" not in x.identity()
    assert len(families) == len({x.seed for x in examples}) == 720
    for members in families.values():
        assert sorted(x.line.label for x in members) == ["off", "on", "reject"]
        assert len({(x.seed, x.pause_ms) for x in members}) == 1
    for role in text.CATEGORIES:
        assert Counter(x.pause_ms for x in examples if x.line.role == role) == {
            0: 36,
            160: 12,
            320: 12,
            480: 12,
        }
    for v in range(3):
        for p in text.PROFILES:
            for label in text.LABELS:
                assert Counter(
                    x.pause_ms
                    for x in examples
                    if (x.voice, x.profile, x.line.label) == (v, p, label)
                ) == {
                    0: 60,
                    160: 20,
                    320: 20,
                    480: 20,
                }


def test_name_rivals_and_quoted_or_unaddressed_requests_span_both_directions():
    by_gender = Counter()
    rivals = defaultdict(set)
    for d in range(12):
        for f in range(10):
            on, off, reject = text.trio(d, f)
            if reject.role not in ("rival", "quote", "unaddressed"):
                continue
            label = next(
                s.label for s in (on, off) if reject.text.endswith(s.parts()[1])
            )
            by_gender[reject.role, d % 2, label] += 1
            if reject.role == "rival":
                rivals[reject.parts()[0]].add(label)
    assert by_gender == {
        (k, d, label): 3
        for k in ("rival", "quote", "unaddressed")
        for d in (0, 1)
        for label in ("on", "off")
    }
    assert len(rivals) == 4 and all(v == {"on", "off"} for v in rivals.values())
