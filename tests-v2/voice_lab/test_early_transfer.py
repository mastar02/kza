"""WK276-R. Synthetic driver checks. Never load a bank or run a model."""

from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import pytest

import early_transfer as t
from experiment import Invalid
from hybrid_run import encode, sha
import segmental_ba1
import segmental_grid
from test_segmental_transfer import costs, evidence


@pytest.fixture
def root(tmp_path, monkeypatch):
    tmp_path.chmod(0o700)
    for key in (
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "HF_HUB_OFFLINE",
    ):
        monkeypatch.setenv(key, "1")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    monkeypatch.setattr(t.np, "__version__", "2.5.5")
    monkeypatch.setattr(
        t.exp, "source", lambda: dict(git="a" * 40, dirty=False, runners={})
    )
    return tmp_path


class Probe:
    pin = "d" * 64
    cut = 0.125

    def fingerprint(self):
        return self.pin

    def scan(self, pcm):
        assert pcm.shape == (150 * 1280,) and not pcm.flags.writeable and not pcm.any()
        return np.full(150, -1.0), None


def _training():
    counts = dict(
        initial=dict(n=1944, crossings=0),
        requests=dict(n=648, crossings=0),
        controls=dict(n=972, crossings=0),
        by_role={role: dict(n=324, crossings=0) for role in t.ev.ROLES},
    )
    return dict(
        schema="nexa-synthetic-early-token-v1",
        protocol_sha256=t.PLAN,
        synthetic_only=True,
        production_authorized_by_report=False,
        independent_validation=False,
        model=dict(sha256=Probe.pin, parameter_bytes=2320),
        train=2916,
        held=324,
        support=dict(used=2916, no_window=0, initial_under_three_quarters=0),
        calibration=dict(cut=Probe.cut, **deepcopy(counts)),
        oof=dict(
            folds=[dict(train=1296, test=324, cut=0.0) for _ in range(9)],
            nested=deepcopy(counts),
            controls_observed=972,
            controls_no_window=0,
            curve=[dict(cut=c, **deepcopy(counts)) for c in (0.0, Probe.cut)],
            upper_controls=[
                dict(
                    rank=k,
                    margin=Probe.cut,
                    n=972,
                    by_role=dict(rival=324, bare=324, quote=324),
                )
                for k in (1, 10, 50)
            ],
        ),
    )


@pytest.fixture
def fake(root, monkeypatch):
    # The loader, fit and bank readers are all sentinels. Source hashes,
    # traversal, vetoes, aggregate identity, file publication and replay are real.
    state = SimpleNamespace(
        models=[],
        loads=[],
        banks=[],
        report=_training(),
        info=dict(aligned=3240),
        costs=costs(),
        data=evidence(),
        mutate=None,
    )
    bank, spans = object(), object()

    def load(path, pin, producer):
        assert (path, pin, producer) == (root, t.wk265.TIMING, t.wk265.ORIGIN)
        state.loads.append(path)
        return bank, spans, state.info

    def partition(b, s):
        assert b is bank and s is spans
        return [("train", None)] * 2916, range(324)

    def fit(b, s):
        assert b is bank and s is spans
        state.models.append(Probe())
        return state.models[-1], deepcopy(state.report)

    class Observer:
        def __init__(self, model, *, reserve):
            assert model is state.models[-1]
            self.reserve = reserve
            self.inventory = []

        def finish(self, name):
            assert self.reserve is (name == "reserve")
            assert state.banks[-1][0] == name
            self.inventory = [(name, None)] * t.ev.SIZES[name]
            if name == state.mutate:
                state.models[-1].pin = "9" * 64
            order = "reverse" if state.banks[-1][1] else "forward"
            return state.data["margins"][name], deepcopy(
                state.costs[order]["groups"][name]
            )

    def evaluate(path, name, obs, reverse):
        assert path == root and type(reverse) is bool and isinstance(obs, Observer)
        state.banks.append((name, reverse))
        return deepcopy(state.data["groups"][name])

    def reserve(held, obs, reverse):
        assert len(held) == 324
        return evaluate(root, "reserve", obs, reverse)

    monkeypatch.setattr(t.wk265.alignment, "load", load)
    monkeypatch.setattr(t.ev, "partition", partition)
    monkeypatch.setattr(t.detector, "fit", fit)
    monkeypatch.setattr(
        t.detector.wk262, "fit", lambda *_: pytest.fail("historical fit")
    )
    monkeypatch.setattr(t.ev, "Observer", Observer)
    monkeypatch.setattr(t.ev, "reserve", reserve)
    monkeypatch.setattr(
        segmental_ba1, "evaluate", lambda p, o, r: evaluate(p, "ba1", o, r)
    )
    monkeypatch.setattr(segmental_grid, "evaluate", evaluate)
    return state


def test_full_driver_two_fresh_fits_reversed_orders_and_original_costs(
    root, fake, capsys
):
    old = root / t.wk265.OUT
    old.mkdir(mode=0o700)
    (old / t.FILE).write_bytes(b"historical")
    stamp = fake.costs["reverse"]["groups"]["ba1"]
    stamp.update(wave=t.ev._clock([1, 80000001]), slow=True)
    assert t.main([str(root)]) == 0
    out = root / t.OUT
    path = out / t.FILE
    raw = path.read_bytes()
    pin = sha(raw)
    assert capsys.readouterr() == (pin + "\n", "")
    doc = t.stage.record(raw, "test")
    assert doc["schema"] == "nexa-synthetic-early-transfer-v1"
    assert doc["columns"] == dict(
        p12="p12", segmental="wk276-early-token", union="first-p12-or-wk276-early-token"
    )
    assert doc["source"]["recipe"]["EARLY_TOKEN.md"] == t.PLAN
    assert "EARLY_TOKEN.md" not in t.wk265.PLANS
    local = doc["source"]["local"]
    assert local["early_transfer.py"] == t.exp.digest(t.exp.LAB / "early_transfer.py")
    assert all(local[k] == v for k, v in t._SOURCES.items())
    assert doc["evidence"]["training"] == fake.report
    assert doc["discard"] == dict(segmental=True, union=True)
    assert doc["slow"] == dict(forward=[], reverse=["ba1"])
    assert doc["synthetic_only"] and doc["repeated"]
    assert not any(
        doc[k]
        for k in (
            "production_authorized_by_report",
            "physical_actions_measured",
            "independent_validation",
        )
    )
    assert str(root).encode() not in raw
    fake.costs = costs()
    assert t.main([str(root), "--verify", pin]) == 0
    assert capsys.readouterr() == (pin + "\n", "")
    assert len(fake.loads) == len(set(fake.models)) == 4
    assert (
        fake.banks
        == (
            [(k, False) for k in t.ev.SIZES] + [(k, True) for k in reversed(t.ev.SIZES)]
        )
        * 2
    )
    with pytest.raises(Invalid, match="^wk276_exists$"):
        t.run(root)
    assert len(fake.loads) == 4 and path.read_bytes() == raw
    assert (old / t.FILE).read_bytes() == b"historical"


@pytest.mark.parametrize("name", ["EARLY_TOKEN.md", *t._SOURCES])
def test_pinned_source_mutation_before_start(root, fake, monkeypatch, name):
    original = t.exp.digest
    monkeypatch.setattr(
        t.exp, "digest", lambda p: "0" * 64 if p.name == name else original(p)
    )
    with pytest.raises(Invalid, match="^wk276_sources$"):
        t.run(root)
    assert not fake.loads and not (root / t.OUT).exists()


@pytest.mark.parametrize("edge", ["git", "driver", "token", "recipe"])
def test_change_during_run_never_publishes(root, fake, monkeypatch, edge):
    if edge == "git":
        monkeypatch.setattr(
            t.exp,
            "source",
            lambda: dict(git=("b" if fake.loads else "a") * 40, dirty=False),
        )
    else:
        name = dict(
            driver="early_transfer.py", token="early_token.py", recipe="EARLY_TOKEN.md"
        )[edge]
        original = t.exp.digest
        monkeypatch.setattr(
            t.exp,
            "digest",
            lambda p: "1" * 64 if fake.loads and p.name == name else original(p),
        )
    with pytest.raises(Invalid, match="^wk276_(changed|sources)$"):
        t.run(root)
    assert fake.loads and not (root / t.OUT).exists()


@pytest.mark.parametrize(
    "module", [t.ev, t.detector, t.detector.wk262, t.wk265.alignment.fit.model]
)
def test_wrong_hold_even_when_numerically_equal(root, fake, monkeypatch, module):
    monkeypatch.setattr(module, "HOLD", (False, 7, 14, 21, 28, 35))
    with pytest.raises(Invalid, match="^wk276_origin$"):
        t._fit(root)
    assert not fake.loads


@pytest.mark.parametrize(
    "damage",
    [
        lambda r: r.update(schema="nexa-synthetic-segmental-name-v1"),
        lambda r: r.update(protocol_sha256="a" * 64),
        lambda r: r.update(train=2916.0),
        lambda r: r.update(held=325),
        lambda r: r.update(production_authorized_by_report=0),
        lambda r: r.update(independent_validation=True),
        lambda r: r.update(synthetic_only=1),
        lambda r: r["model"].update(sha256="0" * 64),
        lambda r: r["model"].update(parameter_bytes=1),
        lambda r: r["model"].update(parameter_bytes=2320.0),
        lambda r: r["calibration"].update(cut=0.0),
        lambda r: r["calibration"]["controls"].update(crossings=False),
        lambda r: r["calibration"]["controls"].update(n=971),
        lambda r: r["oof"]["folds"].pop(),
        lambda r: r["oof"]["folds"][0].update(cut=float("nan")),
        lambda r: r["oof"]["folds"][8].update(test=323),
    ],
)
def test_inconsistent_training_never_reaches_transfer(root, fake, damage):
    damage(fake.report)
    with pytest.raises(Invalid, match="^wk276_fit$"):
        t._pass(root, False)
    assert not fake.banks


@pytest.mark.parametrize("name", ["reserve", "ba1", "hf2", "wn4"])
def test_mutation_at_any_bank_including_final(root, fake, name):
    fake.mutate = name
    with pytest.raises(Invalid, match="^wk276_mutated$"):
        t._pass(root, False)
    assert fake.banks[-1] == (name, False)


def test_silence_probe_must_not_trigger(root, fake, monkeypatch):
    monkeypatch.setattr(Probe, "scan", lambda *_: (np.ones(150), 1))
    with pytest.raises(Invalid, match="^wk276_silence$"):
        t._pass(root, False)
    assert not fake.banks


def test_independent_blockers_and_common_veto():
    a = evidence()
    a["groups"]["hf2"]["blockers"]["segmental"].append("lost")
    summary = t._summary({}, a, deepcopy(a), costs())
    assert summary["discard"] == dict(segmental=True, union=False)
    a["overlap"]["veto"] = True
    assert all(t._summary({}, a, deepcopy(a), costs())["discard"].values())
    a["overlap"]["veto"] = False
    a["groups"]["reserve"]["blockers"].append("control")
    assert all(t._summary({}, a, deepcopy(a), costs())["discard"].values())


def test_reverse_changes_only_margins_never_publishes(root, fake, monkeypatch):
    run = t._pass

    def unstable(path, reverse):
        if reverse:
            fake.data["margins"]["hf2"] = "c" * 64
        return run(path, reverse)

    monkeypatch.setattr(t, "_pass", unstable)
    with pytest.raises(Invalid, match="^wk265_reversal$"):
        t.run(root)
    assert len(fake.loads) == 2 and not (root / t.OUT).exists()


@pytest.mark.parametrize(
    "damage",
    [
        lambda doc: doc.update(schema="nexa-synthetic-segmental-transfer-v1"),
        lambda doc: doc.update(unexpected="never-echo-input"),
        lambda doc: doc.pop("repeated"),
        lambda doc: doc["columns"].update(segmental="wk262"),
        lambda doc: doc["source"]["producer"].update(git="b" * 40),
        lambda doc: doc["source"]["producer"].update(dirty=0),
        lambda doc: doc["source"]["local"].update({"early_token.py": "0" * 64}),
        lambda doc: doc["source"]["recipe"].pop("EARLY_TOKEN.md"),
    ],
)
def test_resealed_substitutions_rejected_before_refitting(root, fake, damage):
    t.run(root)
    file = root / t.OUT / t.FILE
    doc = t.stage.record(file.read_bytes(), "test")
    damage(doc)
    raw = encode(doc)
    file.write_bytes(raw)
    with pytest.raises(Invalid, match="^wk276_wire$"):
        t.run(root, sha(raw))
    assert len(fake.loads) == 2 and file.read_bytes() == raw


@pytest.mark.parametrize(
    "damage",
    [
        lambda doc: doc["evidence"]["training"]["model"].update(sha256="0" * 64),
        lambda doc: doc["evidence"]["margins"].update(hf2="1" * 64),
        lambda doc: doc.update(physical_actions_measured=True),
        lambda doc: doc["discard"].update(union=True),
    ],
)
def test_resealed_evidence_requires_both_replays(root, fake, damage):
    t.run(root)
    file = root / t.OUT / t.FILE
    doc = t.stage.record(file.read_bytes(), "test")
    damage(doc)
    raw = encode(doc)
    file.write_bytes(raw)
    with pytest.raises(Invalid, match="^wk276_replay$"):
        t.run(root, sha(raw))
    assert len(fake.loads) == 4 and file.read_bytes() == raw


def test_modified_report_while_verifying_or_extra_file(root, fake, monkeypatch):
    pin = t.run(root)
    file = root / t.OUT / t.FILE
    with pytest.raises(Invalid, match="^ac7_seal$"):
        t.run(root, "0" * 64)
    other = file.with_name("other")
    other.touch()
    with pytest.raises(Invalid, match="^wk265_path$"):
        t.run(root, pin)
    other.unlink()
    run = t._pass

    def replace(path, reverse):
        result = run(path, reverse)
        if reverse:
            file.write_bytes(b"changed")
        return result

    monkeypatch.setattr(t, "_pass", replace)
    with pytest.raises(Invalid, match="^ac7_seal$"):
        t.run(root, pin)
    assert len(fake.loads) == 4 and file.read_bytes() == b"changed"


@pytest.mark.parametrize("stage", ["fit", "reverse", "publish"])
def test_injected_failure_is_opaque_and_does_not_publish(
    root, fake, monkeypatch, stage, capsys
):
    def fail(*_):
        raise RuntimeError("never-echo-input")

    if stage == "fit":
        monkeypatch.setattr(t.detector, "fit", fail)
    elif stage == "reverse":
        run = t._pass
        monkeypatch.setattr(
            t, "_pass", lambda path, reverse: fail() if reverse else run(path, False)
        )
    else:
        publish = t.stage.publish

        def interrupted(path, raw):
            publish(path, raw)
            fail()

        monkeypatch.setattr(t.stage, "publish", interrupted)
    assert t.main([str(root)]) == 2
    assert capsys.readouterr() == ("", "wk276_invalid\n")
    assert list(root.iterdir()) == []


def test_cannot_replace_competing_destination(root, fake, monkeypatch):
    publish = t.stage.store_new

    def race(path, out, files):
        out.mkdir(mode=0o700)
        (out / "prior").write_bytes(b"existing")
        publish(path, out, files)

    monkeypatch.setattr(t.stage, "store_new", race)
    with pytest.raises(Invalid, match="^ac7_new$"):
        t.run(root)
    assert (root / t.OUT / "prior").read_bytes() == b"existing"
    assert not (root / t.OUT / t.FILE).exists()


def test_never_creates_output_during_verify_or_accepts_duplicate_flag(
    root, fake, capsys
):
    args = [str(root), "--verify", "0" * 64]
    for argv in (args, args + args[1:]):
        assert t.main(argv) == 2
        assert capsys.readouterr() == ("", "wk276_invalid\n")
    assert not fake.loads and not (root / t.OUT).exists()


def test_root_and_offline_environment_are_required(root, fake, monkeypatch):
    root.chmod(0o755)
    with pytest.raises(Invalid, match="^ac7_private$"):
        t.run(root)
    root.chmod(0o700)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    with pytest.raises(Invalid, match="^wk265_scope$"):
        t.run(root)
    assert not fake.loads


def test_silence_probe_cannot_change_the_model(root, fake, monkeypatch):
    scan = Probe.scan

    def changed(self, pcm):
        self.pin = "3" * 64
        return scan(self, pcm)

    monkeypatch.setattr(Probe, "scan", changed)
    with pytest.raises(Invalid, match="^wk276_mutated$"):
        t._fit(root)
    assert not fake.banks


def test_individually_consistent_but_distinct_fits_veto_publication(
    root, fake, monkeypatch
):
    fit = t.detector.fit

    def changed(bank, spans):
        model, report = fit(bank, spans)
        if len(fake.models) == 2:
            model.pin = "5" * 64
            report["model"]["sha256"] = model.pin
        return model, report

    monkeypatch.setattr(t.detector, "fit", changed)
    with pytest.raises(Invalid, match="^wk265_reversal$"):
        t.run(root)
    assert len(fake.banks) == 8 and not (root / t.OUT).exists()


@pytest.mark.parametrize(
    "damage",
    [
        lambda d: d.pop("cost"),
        lambda d: d.update(cost=None),
        lambda d: d["cost"].pop("forward"),
        lambda d: d["cost"].pop("reverse"),
        lambda d: d["cost"].update(extra=1),
        lambda d: d["cost"]["reverse"].update(fit_ns=0),
        lambda d: d["cost"]["forward"]["groups"]["ba1"].update(slow=True),
        lambda d: d["cost"]["reverse"]["groups"]["wn4"]["wave"].update(warm_ns=None),
        lambda d: d["cost"]["forward"]["groups"]["hf2"]["first_block"]["warm_ns"].pop(
            "99"
        ),
    ],
)
def test_pinned_cost_preflight_runs_before_any_load(root, fake, capsys, damage):
    t.run(root)
    path = root / t.OUT / t.FILE
    doc = t.stage.record(path.read_bytes(), "test")
    damage(doc)
    raw = encode(doc)
    path.write_bytes(raw)
    fake.loads.clear()
    fake.models.clear()
    fake.banks.clear()
    assert t.main([str(root), "--verify", sha(raw)]) == 2
    assert capsys.readouterr() == ("", "wk276_invalid\n")
    assert not fake.loads and not fake.models and not fake.banks
    assert path.read_bytes() == raw


@pytest.mark.parametrize(
    "path,key",
    [
        ((), "support"),
        (("support",), "no_window"),
        (("model",), "sha256"),
        (("oof",), "upper_controls"),
        (("oof",), "controls_no_window"),
        (("oof", "folds", 8), "cut"),
        (("calibration",), "requests"),
        (("calibration", "by_role", "quote"), "crossings"),
        (("oof", "nested", "by_role"), "off"),
        (("oof", "upper_controls", 0, "by_role"), "rival"),
        (("oof", "curve", 1, "requests"), "n"),
    ],
)
@pytest.mark.parametrize("extra", [False, True])
def test_fit_shape_drift_is_opaque_and_never_published(
    root, fake, capsys, path, key, extra
):
    item = fake.report
    for part in path:
        item = item[part]
    if extra:
        item["must-not-echo"] = "secret-sentinel"
    else:
        item.pop(key)
    assert t.main([str(root)]) == 2
    assert capsys.readouterr() == ("", "wk276_invalid\n")
    assert len(fake.models) == 1 and not fake.banks and not (root / t.OUT).exists()


@pytest.mark.parametrize(
    "info", [None, {}, {"detail": "secret-sentinel"}, {"aligned": 3240.0}]
)
def test_missing_alignment_metadata_never_reaches_fit(root, fake, capsys, info):
    fake.info = info
    assert t.main([str(root)]) == 2
    assert capsys.readouterr() == ("", "wk276_invalid\n")
    assert len(fake.loads) == 1 and not fake.models and not (root / t.OUT).exists()


@pytest.mark.parametrize(
    "args", [[], ["--verify"], ["--bad=secret-sentinel"], ["a", "b"], ["a", "--verify"]]
)
def test_malformed_arguments_are_opaque(fake, capsys, args):
    assert t.main(args) == 2
    assert capsys.readouterr() == ("", "wk276_invalid\n")
    assert not fake.loads


@pytest.mark.parametrize("during_parse", [False, True])
def test_keyboard_interrupt_returns_the_existing_error_status(
    root, fake, monkeypatch, capsys, during_parse
):
    def interrupted(*args, **kwargs):
        raise KeyboardInterrupt("secret-sentinel")

    if during_parse:
        monkeypatch.setattr(t.exp.Parser, "parse_args", interrupted)
    else:
        monkeypatch.setattr(t.detector, "fit", interrupted)
    assert t.main([str(root)]) == 2
    assert capsys.readouterr() == ("", "wk276_invalid\n")
    assert not fake.banks and not (root / t.OUT).exists()
