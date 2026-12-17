"""WLA2. Exercise receipt, storage and independent verification with small doubles."""

from types import SimpleNamespace as Obj
import pytest

from experiment import Invalid
from hybrid_run import encode, sha
import whisper_contrast_greedy as m


@pytest.fixture
def study(tmp_path, monkeypatch):
    root = tmp_path.resolve()
    root.chmod(0o700)
    args = m.arguments(
        [
            str(root),
            str(root / "wla2-enc1"),
            "1" * 64,
            "2" * 40,
            str(root / "wla2-fit1"),
            "3" * 64,
            "4" * 40,
            str(root / "wla2-read1"),
        ]
    )
    receipt = dict(schema="trial", production_authorized_by_report=False)
    data = (dict(ledger=sha(b"old")), b"old")
    observed = []
    cost = dict(peak_rss_kib=3, cpu_ns=15, wall_ns=10)

    def inputs(*pos, **kw):
        assert pos == (root, args.cache, args.encoder_pin, args.encoder_commit)
        assert kw == {"full": True}
        observed.append("authenticated")

    def predict(location, context, signals, cache):
        assert observed[-1] == "authenticated"
        observed.append("decoder")
        return b"ledger", cost, ("synthetic",)

    def score(prior, ledger, signals, lexicon):
        assert prior == data and lexicon == ("synthetic",)
        assert signals == ("keys",)
        return dict(ledger=sha(ledger), signals=len(signals))

    monkeypatch.setattr(m, "_context", lambda a: (receipt, "initial", b"weights"))
    monkeypatch.setattr(m, "_prior", lambda home: data)
    monkeypatch.setattr(m.extra, "training", inputs)
    monkeypatch.setattr(m, "_signals", lambda home: (("keys",), {"pins": ("one",)}))
    monkeypatch.setattr(m, "_predict", predict)
    monkeypatch.setattr(m, "_score", score)
    monkeypatch.setattr(m, "_lexicon", lambda home: ("synthetic",))
    return args, observed, cost


def test_search_and_independent_rebuild(study, monkeypatch):
    a, counts, _ = study
    a.verify = pin = m.run(a)
    assert counts == ["authenticated", "decoder"]
    assert sha((a.out / m.greedy.INDEX).read_bytes()) == pin
    assert (a.out / m.greedy.LEDGER).read_bytes() == b"ledger"
    monkeypatch.setattr(m, "_predict", None)
    monkeypatch.setattr(m.stage, "store_new", None)
    assert m.run(a) == pin and counts[-1] == "authenticated"
    (a.out / m.greedy.LEDGER).write_bytes(b"not the same")
    with pytest.raises(Invalid):
        m.run(a)


@pytest.mark.parametrize(
    "name",
    ["wla-read1", "wla2-read00", "wla2-read1000", "wla2-read0", "wrong/wla2-read1"],
)
def test_path(study, name):
    a, counts, _ = study
    a.out = a.root / name
    with pytest.raises(Invalid):
        m.run(a)
    assert not counts and not a.out.exists()


@pytest.mark.parametrize(
    "change", ["prior", "context", "bank", "summary", "cost", "new", "write"]
)
def test_aborts_without_replacing_results(study, monkeypatch, change):
    a, _, cost = study
    if change in ("prior", "context", "bank"):
        key = {"prior": "_prior", "context": "_context", "bank": "_signals"}[change]
        actual = getattr(m, key)(a)
        seq = iter((actual, (None, {}, None)))
        monkeypatch.setattr(m, key, lambda *a: next(seq))
    if change == "summary":
        a.verify = m.run(a)
        monkeypatch.setattr(
            m, "_score", lambda *args: {"ledger": sha(b"ledger"), "signals": 2}
        )
    if change == "cost":
        cost["wall_ns"] = True
    if change == "new":
        a.out.symlink_to(a.root / "missing")
    if change == "write":
        a.verify = m.run(a)
        old = m.stage.record((a.out / m.greedy.INDEX).read_bytes(), "bad")
        old["schema"] = "relabelled"
        (a.out / m.greedy.INDEX).write_bytes(encode(old))
        a.verify = sha(encode(old))
    with pytest.raises(Invalid):
        m.run(a)
    if a.verify is None:
        assert not a.out.exists()
    else:
        assert (a.out / m.greedy.LEDGER).read_bytes() == b"ledger"


@pytest.mark.parametrize("error", [None, "initial", "modified", "during", "restore"])
def test_only_read_frozen_evaluation_and_remove_adapter(monkeypatch, tmp_path, error):
    class Toy:
        removed = False
        tensor = b"zero"

        def export(self):
            return self.tensor

        def restore(self, torch, raw):
            self.tensor = raw if error != "restore" else b""

        def remove(self):
            self.removed = True

    adapter = Toy()
    model = Obj(adapter=adapter, tokenizer=1, suppressed=2, begin=3)
    monkeypatch.setattr(m.model, "runtime", lambda: "cpu")
    monkeypatch.setattr(m.model, "Decoder", lambda *args: model)

    def predict(net, folder, pins, keys):
        assert folder == tmp_path / "wla-enc1" and pins == ("pin",) and keys == ("key",)
        assert net.adapter.tensor == b"weights"
        if error == "during":
            raise Invalid("failure")
        if error == "modified":
            net.adapter.tensor = b"changed"
        return b"done", {}

    monkeypatch.setattr(m.greedy, "_predict", predict)
    initial = sha(b"" if error == "initial" else b"zero")
    params = tmp_path, ({}, initial, b"weights"), Obj(keys=("key",)), {"pins": ("pin",)}
    if error:
        with pytest.raises(Invalid):
            m._predict(*params)
    else:
        assert m._predict(*params) == (b"done", {}, (1, 2, 3))
    assert adapter.removed


def test_score_refuses_changed_old_clock_and_adds_blockers(monkeypatch):
    def scores(ledger, *args):
        return dict(ledger=sha(ledger), frozen=1, blocked_by=["order"])

    monkeypatch.setattr(m.greedy, "_scores", scores)
    monkeypatch.setattr(m, "_delta", lambda *a: dict(blocked_by=["lexical", "order"]))
    before = scores(b"old")
    prior = (before, b"old")
    now = m._score(prior, b"next", None, ())
    assert now["blocked_by"] == ["lexical", "order"] and now["ledger"] == sha(b"next")
    before["frozen"] = True
    with pytest.raises(Invalid):
        m._score(prior, b"next", None, ())


@pytest.mark.parametrize("kind", [OSError, KeyboardInterrupt, ValueError])
def test_cli_suppresses_details(monkeypatch, capsys, kind):
    def fail(_):
        raise kind("not public")

    monkeypatch.setattr(m, "run", fail)
    assert m.main(["private"] * 8) == 1
    io = capsys.readouterr()
    assert not io.out and io.err == "wla2_read_failed\n"
