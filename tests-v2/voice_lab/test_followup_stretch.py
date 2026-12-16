from types import SimpleNamespace as NS

import numpy as np
import pytest

import experiment as exp
import followup_stretch as s


@pytest.mark.parametrize("verb", ["ˌapaɣˈa", "pɾendˈe", "nˈo pɾˈɛndas"])
@pytest.mark.parametrize("lamp", ["lˈus", "lˈuθ"])
def test_exact_increment_and_disjoint_control(verb, lamp):
    name = "nˈeksa, "
    a = name + verb
    phrase = a + " la " + lamp
    base, x, y, both = [np.array(s._extra(list(phrase), arm)) for arm in s.ARMS]
    assert not base.any() and not (x * y).any()
    assert np.array_equal(x + y, both) and both.sum() == 16
    for add, i in [(x, len(a)), (y, len(phrase))]:
        n = 2 + 2 * i
        assert np.flatnonzero(add).tolist() == list(range(n - 8, n))
    assert len(base) == 3 + 2 * len(phrase)
    assert not both[: 2 + 2 * len(name)].any() and not both[-1]


@pytest.mark.parametrize(
    "phrase", ["ˌapaɣˈa las lˈus", "x la lˈus", "ˌapaɣˈa la lˈus "]
)
def test_unexpected_phones_rejected(phrase):
    with pytest.raises(exp.Invalid, match="of10_symbols"):
        s._extra(list(phrase), "verb")


def test_must_observe_the_exact_modified_schedule():
    phones = list("ˌapaɣˈa la lˈus")
    n = len(phones) * 2 + 3
    ids = list(range(n))
    feed = {"input": np.array([ids])}
    chunk = dict(phonemes=phones, effective_ids=ids)
    audio = np.zeros((1, 1, (n + 8) * s.timing.STEP))
    session = NS(run=lambda _, d: (audio, d["of10_extra"] + 1))
    model = s._Alter(session, chunk, [1] * n, "lamp")
    assert model.run(None, feed)[0] is audio and list(feed) == ["input"]
    session.run = lambda _, d: (audio, np.array([[s._extra(phones, "verb")]]) + 1)
    with pytest.raises(exp.Invalid, match="of10_schedule"):
        model.run(None, input_feed=feed)
    with pytest.raises(exp.Invalid, match="of10_input"):
        model.run(None, {"input": feed["input"] + 1})


def test_publish_verify_rebuild_and_refuse_changes(tmp_path, monkeypatch):
    root = tmp_path.resolve()
    out = root / "of10-stretch-toy"
    waves = {key + "-" + arm: b"w" for key, arm in s.COHORT}
    lengths = {key: 1 for key in waves}
    monkeypatch.setattr(s.exp, "source", lambda: {"git": "1" * 40})
    monkeypatch.setattr(s, "_inputs", lambda *_: ({},))
    monkeypatch.setattr(s, "_synthesize", lambda *_: (waves, lengths))

    def report(_, sounds, sizes):
        return (
            [],
            b"list",
            dict(
                source=s.exp.source(),
                lengths=sizes,
                digest=s.sha(b"".join(sounds[k] for k in sorted(sounds))),
            ),
        )

    monkeypatch.setattr(s, "_report", report)
    _, r = s._run(root, out, None, generate=True)
    pin = s.sha(s.encode(r))
    assert s._run(root, out, pin, generate=True) == ([], r)
    monkeypatch.setattr(
        s, "_synthesize", lambda *_: pytest.fail("must not load a model")
    )
    assert s.load_verified(root, out, pin) == ([], r)
    with pytest.raises(exp.Invalid):
        s.load_verified(root, out, "0" * 64)
    (out / "bank" / (next(iter(waves)) + ".wav")).write_bytes(b"z")
    with pytest.raises(exp.Invalid, match="replica"):
        s.load_verified(root, out, pin)
    (out / "bank" / "extra.wav").touch()
    with pytest.raises(exp.Invalid, match="inventory"):
        s.load_verified(root, out, pin)
