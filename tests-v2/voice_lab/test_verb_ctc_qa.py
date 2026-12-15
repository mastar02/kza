"""Independent probes of the frozen v1 assumptions. Do not refit or change the detector."""

import json
from dataclasses import replace
from types import SimpleNamespace

import pytest

import corpus
import test_verb_ctc as fixtures
import verb_ctc as v
from verb_ctc_phonemes import Contains, Detector, PATTERNS, PHONES

cli = fixtures.cli
control_bank = fixtures.control_bank
study = fixtures.study
VOCAB = fixtures.VOCAB


@pytest.mark.parametrize(
    "tail,veto",
    [
        ("delakosina", "rival"),  # /si/ in cocina
        ("delpasiʃo", "rival"),  # /si/ in pasillo
        ("delalaβaðoɾa", "rival"),  # /ora/ in lavadora
        ("delaaspiɾaðoɾa", "rival"),
        ("delestante", "rival"),  # /esta/ in estante
        ("delpaɾke", "rival"),  # /ke/ in parque
        ("deloɾno", "no"),  # /no/ in horno
    ],
)
def test_v1_conservative_rule_can_veto_a_room_or_device_substring(tail, veto):
    prefix = "neksapɾendelalus"
    plain = fixtures.score(prefix)
    assert plain.choose(v.VETO, conservative=True) == "prender"
    ending = fixtures.score(prefix + tail)
    assert ending.named and getattr(ending, veto) == 1
    assert ending.choose(v.VETO, conservative=False) == "prender"
    assert ending.choose(v.VETO, conservative=True) == v.ABSTAIN


def test_idealized_paths_for_the_nine_tune_targets_do_not_cover_these_collisions():
    # One manually specified token path per text, not acoustic results per voice.
    sounds = dict(
        nexa="neksa",
        prende="pɾende",
        encende="ensende",
        apaga="apaɣa",
        apagame="apaɣame",
        la="la",
        luz="lus",
        el="el",
        escritorio="eskɾitoɾjo",
    ) | {"del": "del"}
    targets = [text for text, effect in corpus.phrases("tune") if effect in v.TARGETS]
    assert len(targets) == 9
    for sentence in targets:
        path = "_".join(sounds[word] for word in v.measure.words(sentence))
        e = fixtures.score(path)
        assert e.no == e.rival == 0
        assert e.choose(v.VETO, conservative=True) != v.ABSTAIN


def test_two_weak_positions_can_cross_the_veto_without_either_crossing_alone():
    # /si/ may start once at each position. The residual mass is an unrelated token.
    single = [{VOCAB["s"]: 0.013}, {VOCAB["i"]: 1.0}]
    rival = Contains(PATTERNS["rival"], VOCAB)
    assert rival.posterior(single) == pytest.approx(0.013)
    assert rival.posterior(single * 2) == pytest.approx(1 - 0.987**2)
    assert rival.posterior(single) < v.VETO < rival.posterior(single * 2)


def test_bad_raw_mass_rejected_but_full_adapter_normalizes_before_column_selection():
    np = pytest.importorskip("numpy")
    n = VOCAB["n"]
    p = float(np.nextafter(np.float32(0.5), np.float32(1)))
    with pytest.raises(v.Invalid, match="invalid_ctc_mass"):
        Contains(("no",), VOCAB).posterior([{n: 1.0}, {0: p, n: p}])

    # Same production-independent adapter as the study. CPU-only fake logits.
    pcm = bytes(12 * 16000 * 2)
    frames = v.ctc.steps(len(pcm) // 2)
    y = np.full((1, frames, 392), -500, dtype=np.float32)
    y[0, :, n] = 0
    y[0, 1:, 0] = 0.001
    y[0, -1, VOCAB["o"]] = 0
    y[0, -1, 391] = 0  # column intentionally outside the selected alphabet
    engine = v.ctc.Engine.__new__(v.ctc.Engine)
    engine.np, engine.width = np, 392
    engine.session = SimpleNamespace(run=lambda *args: [y])
    engine.prefix = Detector(VOCAB)
    engine.prefix.limit = frames
    result, _ = engine(pcm)
    # Initial /n/ is certain. All intervening non-blanks are /n/.
    assert result.no == pytest.approx(1 / (3 + np.exp(float(y[0, -1, 0]))), abs=1e-12)


def test_phoneme_classes_are_disjoint_and_required_even_for_optional_rivals():
    letters = set("".join(p for group in PATTERNS.values() for p in group))
    symbols = [symbol for c in letters for symbol in PHONES.get(c, c)]
    assert len(symbols) == len(set(symbols))
    assert set(symbols) <= VOCAB.keys()
    assert "ɡ" in symbols and "g" not in symbols
    without_f = {k: val for k, val in VOCAB.items() if k != "f"}
    with pytest.raises(KeyError):
        Detector(without_f)


def test_last_tune_wave_is_verified_before_an_earlier_wave_is_scored(study):
    root, args, calls = study
    paths = sorted((root / "tune").glob("*.wav"))
    assert len(paths) > 1
    with paths[-1].open("ab") as sink:
        sink.write(b"tampered")
    assert v.main(args) == 2 and calls == []
    run = json.loads((root / "result/run.json").read_text())
    assert run["stage"] == "evidence" and run["reason"] == "wav_hash_mismatch"


def test_uppercase_run_pin_rejected_as_option_before_writing_results(study):
    root, args, calls = study
    args[5] = args[5].upper()
    assert any(c in "ABCDEF" for c in args[5])
    with pytest.raises(SystemExit) as err:
        v.main(args)
    assert err.value.code == 2 and not calls and not (root / "result").exists()


def test_turbo_mixed_and_missing_remain_distinct_with_two_negation_flags():
    rows = []
    for text, ipa in (("prendé o apagá", "neksanoprendas"), ("no sé", "neksaprende")):
        words = v.measure.words(text)
        rows.append(
            replace(
                fixtures.training()[0],
                source="native",
                scores=fixtures.score(ipa),
                turbo=(v.rate_views.polarity(words), "no" in words),
            )
        )
    metrics = v.summary(rows, v.VETO)
    assert metrics["conservative"]["turbo_to_ipa"] == {
        "both->abstain": 1,
        "none->on": 1,
    }
    assert metrics["no_by_reference_turbo_to_ipa"] == {
        "absent/0->1": 1,
        "absent/1->0": 1,
    }
