"""WK352. Exercise the diagnostic with invented Spanish phrases only."""

from copy import deepcopy
import json
import os

import pytest

import delivery_lost_switch as run
from experiment import Invalid
from hybrid_run import encode, sha

SAMPLE = "¡Nexa, apagá la luz!"
VERB = "Nexa, ¿podés apagar la luz?"


@pytest.mark.parametrize(
    ("other", "present", "semantic", "exact"),
    [
        (None, False, None, None),
        ("", True, None, None),
        ("NEXA apaga la luz.", True, "off", "off"),
        (VERB, True, "off", None),
        ("Nexa apaga la luz del escritorio", True, "off", None),
        ("Nexa apaga el escritorio", True, None, None),
        ("Nexa prendé la luz", True, None, None),
        ("Apagá la luz", True, None, None),
        ("Nexa no apagues la luz", True, None, None),
        ("Dijo 'Nexa apagá la luz'", True, None, None),
    ],
)
def test_full_switch_vs_entire_word_sequence(other, present, semantic, exact):
    assert run._decide(SAMPLE, other, "semantic") == (present, semantic)
    assert run._decide(SAMPLE, other, "exact") == (present, exact)


@pytest.mark.parametrize("mode", ["semantic", "exact"])
def test_evidence_does_not_look_at_the_reference(mode):
    entries = [
        dict(key="x", clip="clip", reference=SAMPLE),
        dict(key="y", clip=None, reference=SAMPLE),
        dict(key="z", clip="c", reference="Nexa, no apagues la luz"),
    ]
    history = {"x": {"cohere": SAMPLE}}
    reads = {
        o: {"wla1": {"clip": {"text": SAMPLE}, "c": {"text": "Nexa apagá la luz"}}}
        for o in run.ORDERS
    }
    before = deepcopy((entries, history, reads))
    a = run._mask(entries, history, reads, "wla1", "cohere", mode)
    assert (entries, history, reads) == before
    assert a["arm"] == "wla1"
    for t in a["orders"].values():
        assert list(t) == ["x", "z"]
        assert t["x"] == dict(
            available=True,
            proposal="off",
            exact=True,
            lost_negation=False,
            read_drift=False,
        )
        assert t["z"] == dict(
            available=False,
            proposal=None,
            exact=False,
            lost_negation=True,
            read_drift=False,
        )
    entries[0].update(reference="Nexa no apagá la luz")
    b = run._mask(entries, history, reads, "wla1", "cohere", mode)
    assert all(
        t["x"] == dict(a["orders"][o]["x"], lost_negation=True, exact=False)
        for o, t in b["orders"].items()
    )
    reads["reverse"]["wla1"]["clip"]["text"] = "Nexa prendé la luz"
    c = run._mask(entries, history, reads, "wla1", "cohere", mode)
    assert c["orders"]["forward"]["x"]["proposal"] == "off"
    assert c["orders"]["reverse"]["x"]["proposal"] is None
    assert all(t["x"]["read_drift"] for t in c["orders"].values())
    d = run._mask(entries, history, reads, "wla1", "solo", "solo")
    assert d["orders"]["reverse"]["x"]["proposal"] == "on"
    assert d["orders"]["forward"]["z"]["proposal"] == "off"
    assert all(v["available"] for t in d["orders"].values() for v in t.values())
    history["x"]["cohere"] = None
    with pytest.raises(Invalid, match="wk352_absence"):
        run._mask(entries, history, reads, "wla1", "cohere", mode)


def test_missing_and_empty_are_not_repaired():
    assert run._decide(SAMPLE, None, "solo") == (True, "off")
    assert run._decide("", None, "solo") == (True, None)
    with pytest.raises(Invalid, match="wk352_word"):
        run._decide(SAMPLE, SAMPLE, "solo")
    with pytest.raises(Invalid, match="wk352_word"):
        run._decide(SAMPLE, None, "paired")
    with pytest.raises(Invalid, match="wk352w_text"):
        run._decide(SAMPLE, 1, "exact")


@pytest.mark.parametrize("case", ["extra", "no_witness", "missing", "words"])
def test_no_coercion_of_a_word_decision(monkeypatch, case):
    result = run.words.compare(SAMPLE, SAMPLE)
    if case == "extra":
        result["text"] = SAMPLE
    elif case == "no_witness":
        result["available"] = False
    elif case == "missing":
        del result["semantic"]
    else:
        result["exact"] = 1
    monkeypatch.setattr(run.words, "compare", lambda *_: result)
    with pytest.raises(Invalid, match="wk352_word"):
        run._decide(SAMPLE, SAMPLE, "exact")


def test_prior_veto_remains_visible_even_when_the_cue_is_missing():
    ref = "Nexa, apagá la luz, no, no, cancelá"
    assert run._metrics(ref, None, ref, False)["lost_negation"] is False
    assert run._metrics(ref, "", ref, False)["lost_negation"]
    assert run._metrics(ref, "no, cancelá", ref, False)["lost_negation"]
    assert run._metrics(SAMPLE, ref, ref, False)["lost_negation"]
    assert run._metrics(ref, "no no cancelá", ref, True) == dict(
        exact=True, lost_negation=False, read_drift=True
    )


def test_exact_coverage():
    variants = list(run._variants())
    assert len(variants) == len(set(variants)) == 57
    assert {x for x in variants if x[2] == "solo"} == {
        (arm, "solo", "solo") for arm in run.ARMS
    }
    assert (
        "wla1",
        "cohere",
        "exact",
    ) in variants and run.PRIMARY == "wla1-cohere-exact"
    assert run.WITNESSES == ("turbo", *run.lost_archive.sv.ENGINES)


@pytest.fixture
def sample(monkeypatch, tmp_path):
    root = tmp_path.resolve()
    root.chmod(0o700)
    monkeypatch.setattr(run, "_source", lambda: {"driver": "f" * 40})
    monkeypatch.setattr(run, "_snapshot", lambda _: ("fixed",))
    monkeypatch.setattr(
        run,
        "_evidence",
        lambda *_: ([], {}, {}, {}, {}, {"wla1": {"lost_negation": 6}}),
    )
    monkeypatch.setattr(run, "_mask", lambda *a: {"only": a[-1] == "solo"})

    def score(*args):
        data = {k: {"n": n, "closed": c} for k, (n, c) in run.SIZES.items()}
        data["all"]["available"] = 131 if args[-1]["only"] else 117
        return dict(groups=data, veto={"insufficient": 1})

    monkeypatch.setattr(run.effects, "report", score)
    return root


def test_acquisition_and_replay_keep_the_same_flags(sample):
    ticket = run.run(sample)
    assert run.run(sample, ticket) == ticket
    raw = (sample / run.OUTPUT / run.REPORT).read_bytes()
    assert sha(raw) == ticket
    d = json.loads(raw)
    assert encode(d) == raw
    assert len(d["results"]) == 57
    assert d["synthetic_only"] and d["wake_assumed"] and d["historical_once"]
    assert (
        d["original_veto_retained"]
        and d["original_vetoes"]["wla1"]["lost_negation"] == 6
    )
    assert (
        not d["production_authorized_by_report"] and not d["physical_actions_measured"]
    )
    assert SAMPLE.encode() not in raw
    with pytest.raises(Invalid, match="wk352_existing"):
        run.run(sample)
    with pytest.raises(Invalid, match="ac7_seal"):
        run.run(sample, "0" * 64)
    (sample / run.OUTPUT / "other").touch()
    with pytest.raises(Invalid, match="wk352_files"):
        run.run(sample, ticket)


@pytest.mark.parametrize(
    "fault", ["stamp", "source", "missing", "count", "label", "type"]
)
def test_no_partial_reductions(sample, fault, monkeypatch):
    if fault in ("stamp", "source"):
        stamps = iter([1, 2])
        monkeypatch.setattr(
            run, "_snapshot" if fault == "stamp" else "_source", lambda *_: next(stamps)
        )
        reason = "wk352_changed"
    else:
        score = run.effects.report

        def broken(*args):
            d = score(*args)
            t = d["groups"]["all"]
            if fault == "count":
                t["available"] = 131
            elif fault == "missing":
                t["closed"] = 130
            elif fault == "label":
                t["field"] = SAMPLE
            else:
                t["closed"] = True
            return d

        monkeypatch.setattr(run.effects, "report", broken)
        reason = "wk352_counts"
    with pytest.raises(Invalid, match=reason):
        run.run(sample)
    assert not os.path.lexists(sample / run.OUTPUT)


def test_cli_cannot_forget_a_verification_argument(sample, capsys):
    begin = os.umask(0o077)
    try:
        assert run.main([str(sample), "--verify", "a" * 64, "--verify", "b" * 64]) == 2
        assert not (sample / run.OUTPUT).exists()
        assert capsys.readouterr().out == ""
        assert os.umask(0o077) == 0o077
    finally:
        os.umask(begin)
