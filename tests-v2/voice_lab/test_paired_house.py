"""TR1-P2. Synthetic receipts, real exclusive staging and verification, no child."""

import os
import subprocess
from types import SimpleNamespace

import pytest

import experiment as exp
from experiment import Invalid
from hybrid_run import encode, sha
import paired_house as house
import profile_stage as stage
from test_profile_stage import column, receipts

DEPS = ("transition_score.py", "profile_repeat.py")
PLAN = (
    ("r2.jsonl", "b.jsonl", "on_off", "silent"),
    ("r1.jsonl", "a.jsonl", "off_on", "turn_off"),
    ("r3.jsonl", "b.jsonl", "off_off", "turn_on"),
)


def forbidden(*args, **kwargs):
    pytest.fail("unexpected child or real execution during verification")


@pytest.fixture
def lab(tmp_path, monkeypatch):
    root = tmp_path.resolve() / "lab"
    root.mkdir(mode=0o700)
    brain = root.parent / "brain"
    brain.mkdir(mode=0o700)
    t = SimpleNamespace(
        root=root,
        out=root / "ba16-r1",
        brain=brain,
        calls=[],
        scores=[],
        loads=0,
        columns={"a.jsonl": column("a"), "b.jsonl": column("b", 2)},
        plan=PLAN,
        metadata={"recipe": 1},
    )

    def execute(brain, version, src, dest, pin, initial, mode):
        assert brain == t.brain and src.parent == dest.parent
        assert src.parent.parent == root and src.parent != t.out
        stage.private(src.parent, folder=True)
        assert not os.path.lexists(dest) and not os.path.lexists(t.out)
        body = stage.locked(src, pin)
        assert body == t.columns[src.name]
        t.calls.append((version, dest.name, src.name, initial, mode))
        result = receipts(body, initial, mode)
        stage.publish(dest, result)
        return sha(result)

    def score(after):
        t.scores.append(dict(after))
        return {"count": sum(len(body.splitlines()) for body in after.values())}

    def load():
        t.loads += 1
        return house.Batch(dict(t.columns), t.plan, dict(t.metadata), t.score)

    t.execute, t.score, t.load = execute, score, load
    monkeypatch.setattr(subprocess, "Popen", forbidden)
    monkeypatch.setattr(
        exp, "source", lambda: dict(git="1" * 40, dirty=False, runners={})
    )
    monkeypatch.setattr(house.frozen, "execute", execute)
    return t


def run(t, suite="ba16", version="51", deps=DEPS, **opts):
    return house.run(t.root, t.out, suite, version, t.load, deps, **opts)


def create(t):
    return run(t, brain=t.brain)


def sealed(t, monkeypatch):
    seal = create(t)
    monkeypatch.setattr(house.frozen, "execute", forbidden)
    return seal


@pytest.mark.parametrize(
    "suite,version,name",
    [
        ("ba16", "51", "ba16-r1"),
        ("sfw2", "50", "sfw2-h1"),
        ("ba22", "52", "ba22-r1"),
        ("ba23", "52f", "ba23-r1"),
    ],
)
def test_launch_then_verify_exact_private_bundle_without_relaunch(
    lab, monkeypatch, suite, version, name
):
    t = lab
    t.out = t.root / name
    seal = run(t, suite, version, brain=t.brain)
    assert t.calls == [(version, *job) for job in PLAN]
    assert t.loads == 2
    stage.private(t.out, folder=True)
    output = {
        dest: receipts(t.columns[src], initial, mode)
        for dest, src, initial, mode in PLAN
    }
    assert t.scores == [output]
    bundle = {p.name: stage.locked(p) for p in t.out.iterdir()}
    index = bundle["index.json"]
    assert bundle == {**t.columns, **output, "index.json": index}
    assert sha(index) == seal
    report = stage.record(index, "bad_index")
    assert report["production_authorized_by_report"] is False
    assert report["synthetic_only"] is True
    assert report["physical_actions_measured"] is False
    assert report["independent_validation"] is False
    assert report["simulation"] == house.frozen.identity(version)
    assert report["schedule"] == list(map(list, PLAN))
    assert report["outcome"] == {"count": 5}
    assert report["input_sha256"] == {n: sha(body) for n, body in t.columns.items()}
    assert report["output_sha256"] == {n: sha(body) for n, body in output.items()}
    assert set(DEPS) <= report["dependencies"].keys()
    t.loads = 0
    t.scores.clear()
    monkeypatch.setattr(house.frozen, "execute", forbidden)
    assert run(t, suite, version, verify=seal) == seal
    assert t.loads == 2 and t.scores == [output]
    assert {p.name: stage.locked(p) for p in t.out.iterdir()} == bundle


@pytest.mark.parametrize(
    "suite,version",
    [
        ("ba16", "50"),
        ("sfw2", "51"),
        ("unknown", "51"),
        ("ba16", 51),
        ("ba22", "51"),
        ("ba23", "52"),
        ("ba22", "52f"),
        ("ba23", "51"),
        ("ba16", "52"),
        ("ba22", 52),
    ],
)
def test_unregistered_campaign_or_wrong_snapshot_before_execution(lab, suite, version):
    with pytest.raises(Invalid):
        run(lab, suite, version, brain=lab.brain)
    assert not lab.calls and not list(lab.root.iterdir())


@pytest.mark.parametrize("both", [True, False])
def test_exactly_one_of_verify_or_brain(lab, both):
    options = dict(brain=lab.brain, verify="f" * 64) if both else {}
    with pytest.raises(Invalid):
        run(lab, **options)
    assert not lab.calls and not list(lab.root.iterdir())


@pytest.mark.parametrize(
    "change",
    [
        {0: "a.jsonl"},
        {0: "r2.jsonl"},
        {0: "../escape.jsonl"},
        {0: "index.json"},
        {0: "sub/name.jsonl"},
        {0: ".hidden.jsonl"},
        {0: "x.jsonl\n"},
        {1: "missing.jsonl"},
        {1: "../a.jsonl"},
        {2: "on"},
        {3: "none"},
        {3: False},
    ],
)
def test_invalid_last_job_fails_before_any_invocation(lab, change):
    last = tuple(change.get(i, x) for i, x in enumerate(PLAN[-1]))
    lab.plan = (*PLAN[:-1], last)
    with pytest.raises(Invalid):
        create(lab)
    assert not lab.calls and not list(lab.root.iterdir())
    assert not (lab.root.parent / "escape.jsonl").exists()


@pytest.mark.parametrize("fault", ["exists", "dangling", "nested", "dot", "world"])
def test_reject_a_redirect_or_existing_destination_without_mutating_it(lab, fault):
    if fault == "exists":
        lab.out.mkdir(mode=0o700)
    elif fault == "dangling":
        lab.out.symlink_to(lab.root / "absent")
    elif fault == "nested":
        lab.out = lab.root / "nested" / "result"
    elif fault == "dot":
        lab.out = lab.root / ".git"
    else:
        lab.root.chmod(0o750)
    before = {p: p.lstat().st_ino for p in lab.root.iterdir()}
    with pytest.raises(Invalid):
        create(lab)
    assert not lab.calls
    assert before == {p: p.lstat().st_ino for p in lab.root.iterdir()}


@pytest.mark.parametrize(
    "fault", ["unused", "blank", "type", "metadata", "steps", "dependency", "producer"]
)
def test_invalid_batch_or_creation_options_never_launch(lab, fault):
    opts = {}
    if fault == "unused":
        lab.columns["unused.jsonl"] = column("unused")
    elif fault == "blank":
        lab.columns["b.jsonl"] = b""
    elif fault == "type":
        lab.columns["b.jsonl"] = bytearray(lab.columns["b.jsonl"])
    elif fault == "metadata":
        lab.metadata.clear()
    elif fault == "steps":
        lab.plan = ()
    elif fault == "dependency":
        opts["deps"] = ("../profile_repeat.py",)
    else:
        opts["producer"] = "1" * 40
    with pytest.raises(Invalid, match="^paired_house$"):
        run(lab, brain=lab.brain, **opts)
    assert not lab.calls and not list(lab.root.iterdir())


@pytest.mark.parametrize(
    "fault", ["bad_pin", "wrong_pin", "column", "prior", "extra", "mode"]
)
def test_launch_checks_each_pin_and_rechecks_earlier_files_before_publication(
    lab, monkeypatch, fault
):
    def faulty(brain, version, src, dest, pin, initial, mode):
        result = lab.execute(brain, version, src, dest, pin, initial, mode)
        if fault == "bad_pin":
            return result.upper()
        if fault == "wrong_pin":
            return pin
        if dest.name == PLAN[-1][0]:
            if fault == "column":
                src.write_bytes(column("changed", 2))
            elif fault == "prior":
                (src.parent / PLAN[0][0]).write_bytes(dest.read_bytes())
            elif fault == "extra":
                stage.publish(src.parent / "extra.jsonl", b"\n")
            else:
                dest.chmod(0o640)
        return result

    monkeypatch.setattr(house.frozen, "execute", faulty)
    with pytest.raises(Invalid, match="^paired_house$"):
        create(lab)
    expected = 1 if fault in {"bad_pin", "wrong_pin"} else len(PLAN)
    assert lab.calls == [("51", *job) for job in PLAN[:expected]]
    assert not list(lab.root.iterdir())


@pytest.mark.parametrize("change", ["source", "order", "metadata", "mutable"])
def test_late_drift_even_if_the_receipts_and_score_match(lab, change):
    load = lab.load

    def new_batch():
        batch = load()
        if lab.loads == 2:
            if change == "source":
                batch.columns["b.jsonl"] = column("new", 2)
            elif change == "order":
                return house.Batch(
                    batch.columns, batch.schedule[::-1], batch.metadata, batch.score
                )
            elif change == "metadata":
                batch.metadata["recipe"] = (
                    True  # Different JSON bytes despite True == 1.
                )
        elif change == "mutable":

            def edit(after):
                batch.metadata["recipe"] = 2
                return lab.score(after)

            return house.Batch(batch.columns, batch.schedule, batch.metadata, edit)
        return batch

    lab.load = new_batch
    with pytest.raises(Invalid, match="^paired_house$"):
        create(lab)
    assert len(lab.scores) == 1 and not list(lab.root.iterdir())
    if change != "mutable":
        assert lab.loads == 2


@pytest.mark.parametrize("bad", [{}, [], {"count": float("nan")}, None])
def test_failed_scoring_cannot_publish_or_expose_raw_error(lab, bad, capsys):
    def fail(after):
        if bad is None:
            raise RuntimeError("synthetic-private-marker")
        return bad

    lab.score = fail
    with pytest.raises(Invalid, match="^paired_house$"):
        create(lab)
    assert len(lab.calls) == len(PLAN) and not list(lab.root.iterdir())
    assert "synthetic-private-marker" not in str(capsys.readouterr())


@pytest.mark.parametrize(
    "fault",
    [
        "sha",
        "input",
        "output",
        "extra",
        "symlink",
        "hardlink",
        "rootlink",
        "permissions",
    ],
)
def test_verify_rejects_tampering_and_redirects_without_running(
    lab, monkeypatch, fault
):
    pin = sealed(lab, monkeypatch)
    dest = lab.out / PLAN[0][0]
    if fault == "sha":
        pin = "0" * 64
    elif fault == "input":
        (lab.out / "b.jsonl").write_bytes(column("changed", 2))
    elif fault == "output":
        dest.write_bytes((lab.out / PLAN[-1][0]).read_bytes())
    elif fault == "extra":
        stage.publish(lab.out / "extra", b"\n")
    elif fault == "symlink":
        original = dest.rename(lab.root / "saved")
        dest.symlink_to(original)
    elif fault == "hardlink":
        os.link(dest, lab.root / "copy")
    elif fault == "rootlink":
        original = lab.out.rename(lab.root / "original")
        lab.out.symlink_to(original, target_is_directory=True)
    else:
        (lab.out / "index.json").chmod(0o644)
    with pytest.raises(Invalid, match="^paired_house$"):
        run(lab, verify=pin)
    assert dest.exists()


@pytest.mark.parametrize(
    "fault", ["missing", "extra", "numeric", "authorization", "score"]
)
def test_index_must_rebuild_even_with_an_updated_seal(lab, monkeypatch, fault):
    pin = sealed(lab, monkeypatch)
    target = lab.out / "index.json"
    report = stage.record(stage.locked(target, pin), "index")
    pins = report["output_sha256"]
    if fault == "missing":
        del pins[PLAN[1][0]]
    elif fault == "extra":
        pins["other.jsonl"] = pin
    elif fault == "numeric":
        pins[PLAN[1][0]] = 1
    elif fault == "authorization":
        report["production_authorized_by_report"] = 0
    else:
        report["outcome"]["count"] += 1
    raw = encode(report)
    target.write_bytes(raw)
    with pytest.raises(Invalid, match="^paired_house$"):
        run(lab, verify=sha(raw))
    assert stage.locked(target) == raw


def test_rebuild_can_pin_only_the_original_producer_not_replace_dependencies_or_score(
    lab, monkeypatch
):
    pin = sealed(lab, monkeypatch)
    monkeypatch.setattr(
        exp, "source", lambda: dict(git="2" * 40, dirty=False, runners={})
    )
    with pytest.raises(Invalid, match="^paired_house$"):
        run(lab, verify=pin)
    opts = dict(producer="1" * 40, verify=pin)
    assert run(lab, **opts) == pin
    with pytest.raises(Invalid, match="^paired_house$"):
        run(lab, deps=DEPS[:1], **opts)
    lab.score = lambda after: dict(count=6)
    with pytest.raises(Invalid, match="^paired_house$"):
        run(lab, **opts)


def test_reloading_cannot_empty_the_first_batch_evidence_just_before_sealing(lab):
    # Both loads return fresh, valid batches. The second call discards its
    # predecessor's mutable metadata. A context still aliasing that dict
    # could otherwise serialize empty evidence and fail its own verification.
    load = lab.load
    previous = []

    def refresh():
        fresh = load()
        if previous:
            previous[0].metadata.clear()
        assert fresh.metadata == {"recipe": 1}
        previous.append(fresh)
        return fresh

    lab.load = refresh
    with pytest.raises(Invalid, match="^paired_house$"):
        create(lab)
    assert lab.loads == 2 and len(lab.scores) == 1
    assert not list(lab.root.iterdir())


@pytest.mark.parametrize("replacement", [{}, {"count": 4}])
def test_a_reused_score_buffer_cannot_publish_an_empty_or_changed_outcome(
    lab, replacement
):
    # Unlike evidence, the score is computed only once. Copying it before
    # reloading or aborting on mutation both preserve the contract.
    load = lab.load
    result = {}

    def score(after):
        result["count"] = len(after)
        return result

    def refresh():
        result.clear()
        result.update(replacement)
        return load()

    lab.load, lab.score = refresh, score
    try:
        seal = create(lab)
    except Invalid as e:
        assert str(e) == "paired_house"
        assert lab.loads == 2 and not list(lab.root.iterdir())
    else:
        index = stage.locked(lab.out / "index.json", seal)
        assert stage.record(index, "index")["outcome"] == {"count": len(PLAN)}
