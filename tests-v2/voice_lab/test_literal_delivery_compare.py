"""WN13-A. Synthetic fixtures only, with both ordinary and corrupted inputs."""

import json
from types import SimpleNamespace

import pytest

from experiment import Invalid
from hybrid_run import encode, sha
import literal_delivery_compare as a

PINS = ("a" * 64, "b" * 64)


def _new(root, out, files):
    assert out.parent == root
    out.mkdir(mode=0o700)
    for name, value in files.items():
        file = out / name
        file.write_bytes(value)
        file.chmod(0o600)


@pytest.fixture
def trial(tmp_path, monkeypatch):
    root = tmp_path.resolve()
    root.chmod(0o700)
    lookup = root / a.prior.enc.CATALOG
    lookup.write_bytes(b"fixture")
    lookup.chmod(0o600)
    monkeypatch.setattr(a.prior.gr, "INTERVALS", sha(b"fixture"))
    bank = SimpleNamespace(keys=["k1", "k2"], identity=lambda: dict(intervals=2))
    metrics = dict(blocked_by=[], rows=12)
    ledger = dict(metrics=metrics.copy())
    baseline = dict(
        encoder=a.ENCODER,
        reads=a.READS,
        inputs=bank.identity(),
        blocked_by={"evidence": ["older_trial"]},
        decoder=metrics.copy(),
    )
    text = {k: {"base": [("private sentinel", True)]} for k in a.ORDERS}
    votes = ([(1, 3), None], [(1, 3), None])
    state = SimpleNamespace(
        root=root,
        bank=bank,
        baseline=baseline,
        metrics=metrics,
        ledger=ledger,
        text=text,
        votes=votes,
        seen=[],
        verified=[],
        reads=0,
        version=0,
        out=root / a.REPORT / a.INDEX,
    )

    def original(d, encoder, reads, *, verify):
        assert (d, encoder, reads, verify) == (root, a.ENCODER, a.READS, a.REFERENCE)
        state.reads += 1
        return verify

    def load(d, name, pin, *, ledger):
        assert d == root
        if ledger:
            assert (name, pin) == (a.prior.TRIAL, a.READS)
            return encode(state.ledger), state.ledger, b"tape"
        assert (name, pin) == (a.prior.REPORT, a.REFERENCE)
        return encode(baseline), baseline, None

    def decode(tape, keys, *lexicon):
        assert tape == b"tape" and keys is bank.keys and lexicon == ("lex",)
        return text, metrics

    def verified(d, index, pins, original_bank, *, producer):
        assert original_bank is bank
        assert (d, index, pins, producer) == (
            root,
            a.review.INDEX_SHA,
            PINS,
            a.PRODUCER,
        )
        state.verified.append(pins)
        return state.votes

    def summarize(original_bank, v, readings):
        assert original_bank is bank
        state.seen.append((v, readings))
        return dict(blockers=[], evidence=int(v[0] == (1, 3)))

    monkeypatch.setattr(a, "_source", lambda: dict(analysis=str(state.version)))
    monkeypatch.setattr(a.prior, "evaluate", original)
    monkeypatch.setattr(a.prior, "_open", load)
    monkeypatch.setattr(a.prior.gr, "inventory", lambda d: bank)
    monkeypatch.setattr(a.prior.enc.inputs, "catalog", lambda b: b"fixture")
    monkeypatch.setattr(a.prior.prior, "_lexicon", lambda d: ("lex",))
    monkeypatch.setattr(a.prior.decoder, "decode", decode)
    monkeypatch.setattr(a.review, "verified", verified)
    monkeypatch.setattr(a.score, "summarize", summarize)
    monkeypatch.setattr(a.stage, "store_new", _new)
    return state


def test_two_independent_orders_and_verified_report(trial, capsys):
    t = trial
    argv = [str(t.root), "--reviews", *PINS]
    assert a.main(argv) == 0
    raw = t.out.read_bytes()
    result = json.loads(raw)
    pin = capsys.readouterr().out.strip()
    assert pin == sha(raw)
    assert t.seen == list(zip(t.votes, t.text.values(), strict=True))
    for i, order in enumerate(a.ORDERS):
        assert t.seen[i][0] is t.votes[i] and t.seen[i][1] is t.text[order]
    assert result["synthetic_only"] and not result["production_authorized_by_report"]
    assert (
        not result["independent_validation"] and not result["physical_actions_measured"]
    )
    assert result["reference_blockers"] == t.baseline["blocked_by"]
    assert result["same_reads"] and result["same_result"] and not result["discard"]
    assert result["reviews"] == list(PINS) and result["changed_votes"] == 0
    assert b"private sentinel" not in raw and b"k1" not in raw
    assert a.main(argv + ["--verify", pin]) == 0
    assert t.reads == 2 and t.verified == [PINS] * 4
    assert a.main(argv) == 1
    assert t.out.read_bytes() == raw


@pytest.mark.parametrize(
    "reason",
    [
        "literal_order",
        "read_order",
        "score_order",
        "lost",
        "decoder_order",
        "token_limit",
    ],
)
def test_changes_and_losses_cannot_cancel_one_another(trial, reason, monkeypatch):
    t = trial
    if reason == "literal_order":
        t.votes[1][1] = (0, 0)
    elif reason == "read_order":
        t.text["reverse"]["base"][0] = ("private sentinel", False)
    elif reason == "score_order":
        t.votes[1][0] = (0, 0)
    elif reason == "lost":
        monkeypatch.setattr(
            a.score,
            "summarize",
            lambda _b, v, _r: dict(blockers=["lost"] if v is t.votes[1] else []),
        )
    else:
        t.metrics["blocked_by"].append(reason)
    a.evaluate(t.root, PINS)
    d = json.loads(t.out.read_bytes())
    assert d["discard"] and reason in d["blocked_by"]
    if reason == "literal_order":
        assert d["same_result"] and d["changed_votes"] == 1
    if reason == "read_order":
        assert d["same_result"] and not d["same_reads"]
    if reason == "lost":
        assert "score_order" in d["blocked_by"]


@pytest.mark.parametrize(
    "field",
    [
        "encoder",
        "reads",
        "inputs",
        "decoder",
        "header",
        "catalog",
        "order",
        "length",
        "producer",
        "prior",
    ],
)
def test_unbound_inputs_fail_before_publish(trial, field, monkeypatch):
    t = trial
    if field in t.baseline:
        t.baseline[field] = None
    elif field == "header":
        t.ledger["metrics"] = {}
    elif field == "catalog":
        monkeypatch.setattr(a.prior.enc.inputs, "catalog", lambda b: b"different")
    elif field == "order":
        del t.text["forward"]
    elif field == "length":
        t.votes[1].pop()
    elif field == "producer":
        monkeypatch.setattr(a, "_source", lambda: {"analysis": len(t.seen)})
    elif field == "prior":
        monkeypatch.setattr(a.prior, "evaluate", lambda *x, **kw: "f" * 64)
    with pytest.raises(Invalid):
        a.evaluate(t.root, PINS)
    assert not t.out.exists()


@pytest.mark.parametrize("field", ["ledger", "baseline", "votes", "tape"])
def test_replacement_mid_comparison(trial, field, monkeypatch):
    t = trial
    if field == "tape":
        get = a.prior._open

        def swapped(*args, **kwargs):
            data, doc, body = get(*args, **kwargs)
            return data, doc, b"other" if body and t.seen else body

        monkeypatch.setattr(a.prior, "_open", swapped)
    else:
        read = a.score.summarize

        def after(*args):
            result = read(*args)
            if field == "votes":
                t.votes = ([(0, 0), None], [(0, 0), None])
            else:
                getattr(t, field)["extra"] = 1
            return result

        monkeypatch.setattr(a.score, "summarize", after)
    with pytest.raises(Invalid, match="changed_inputs"):
        a.evaluate(t.root, PINS)
    assert not t.out.exists()


@pytest.mark.parametrize(
    "pairs,verify",
    [
        (None, None),
        (PINS[:1], None),
        ([PINS[0]] * 2, None),
        ("a" * 128, None),
        ([True, PINS[1]], None),
        (["A" * 64, PINS[1]], None),
        (PINS, ""),
        (PINS, 0),
        (PINS, b"0" * 64),
        (PINS, "0" * 63),
    ],
)
def test_exact_pins_only(trial, pairs, verify):
    with pytest.raises(Invalid, match="seals"):
        a.evaluate(trial.root, pairs, verify)
    assert trial.reads == 0


@pytest.mark.parametrize(
    "bad", ["bytes", "extra", "mode", "replacement", "wrong_pin", "size"]
)
def test_sealed_non_overwriting_read(trial, bad, monkeypatch):
    t = trial
    pin = a.evaluate(t.root, PINS)
    if bad == "bytes":
        t.out.write_bytes(b"other")
    elif bad == "extra":
        (t.out.parent / "unknown").touch()
    elif bad == "mode":
        t.out.chmod(0o640)
    elif bad == "replacement":
        t.version = 1
    elif bad == "wrong_pin":
        pin = "d" * 64
    else:
        monkeypatch.setattr(a.stage, "LIMIT", len(t.out.read_bytes()) - 1)
    old = t.out.read_bytes()
    with pytest.raises(Invalid):
        a.evaluate(t.root, PINS, pin)
    assert t.out.read_bytes() == old


def test_error_surface_is_closed(tmp_path, monkeypatch, capsys):
    def broken(*args):
        raise RuntimeError("private sentinel")

    monkeypatch.setattr(a, "evaluate", broken)
    assert a.main([str(tmp_path), "--reviews", *PINS]) == 1
    assert capsys.readouterr() == ("", "")
