"""HX963. Exclusive offline handoff, tiny WAVs and readers without models."""

from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import pytest

from experiment import Invalid
from hybrid_run import encode, sha
from temporal_reads_bank import Bank
import temporal_reads_jobs as lab
import test_temporal_reads_pcm as rig

small = rig.small


@pytest.fixture
def inventory(small, monkeypatch):
    root, rows = small
    root.chmod(0o700)
    bank = Bank({"a": {}, "b": {}}, list(range(18)), {"x": {}, "y": {}}, rows, {})
    monkeypatch.setattr(lab, "_SIZE", 2)
    monkeypatch.setattr(lab, "revision", lambda p: "a" * 40)
    return root, bank


@pytest.fixture
def published(inventory):
    root, bank = inventory
    index = lab.publish(root, "t1", bank)
    return root, bank, index


@pytest.fixture
def readers(monkeypatch):
    calls = []

    def acquire(*args):
        signals, binding, order = args[-3:]
        calls.append(order)
        return dict(binding=binding, order=order, keys=list(signals))

    def verify(*args):
        signals, binding, order, item = args[-4:]
        assert item == dict(binding=binding, order=order, keys=list(signals))
        return dict.fromkeys(signals, order)

    model = SimpleNamespace(acquire=acquire, verify=verify)
    old = lab._engine

    def engine(job, binary):
        _, options, order = old(job, binary)
        return model, options, order

    monkeypatch.setattr(lab, "_engine", engine)
    return model, calls


def test_schedule_uses_all_occurrences_but_partitions_only_whole_frames(published):
    root, bank, index = published
    doc = lab.bound(root, "t1", bank, index)
    assert doc["jobs"] == ["wla-forward", "wla-reverse", "nano-000"]
    assert doc["manifest"] == bank.manifest()
    assert doc["source"]["git"] == "a" * 40
    assert index == sha(encode(doc))
    with pytest.raises(Invalid, match="^ac7_new$"):
        lab.publish(root, "t1", bank)
    bank.evidence["veto"] = True
    with pytest.raises(Invalid, match="^hx963_changed$"):
        lab.bound(root, "t1", bank, index)


@pytest.mark.parametrize("n", [0, 1, 221, 222, 223, 444, 445, 4608])
def test_contiguous_batch_numbers(n):
    rows = [[k, 640, 1920] for k in range(n)]
    schedule = lab._jobs([[0, 0, 640], *rows, [0, 1280, 1920]])
    assert schedule[2:] == [f"nano-{i:03d}" for i, _ in enumerate(rows[::222])]


@pytest.mark.parametrize("bad", ["", ".git", "/", "..", "A", "a/b", 4, "t" * 32])
def test_reject_ambiguous_tag_before_acquisition(inventory, bad):
    root, bank = inventory
    with pytest.raises(Invalid, match="^hx963_target$"):
        lab.publish(root, bad, bank)


@pytest.mark.parametrize("job", ["../", "nano-001", "wla", "nano-0", "nano-٠٠٠", 0])
def test_reject_job_outside_schedule_before_acquisition(published, readers, job):
    root, _, index = published
    with pytest.raises(Invalid, match="^hx963_job$"):
        lab.run(root, "t1", index, job)
    assert not readers[1]


@pytest.mark.parametrize("job", ["wla-forward", "wla-reverse", "nano-000"])
def test_acquire_then_replay_and_no_overwrite(published, readers, job):
    root, bank, index = published
    kw = {"binary": root / "fake"} if job.startswith("wla") else {}
    pin, result = lab.run(root, "t1", index, job, **kw)
    assert list(result) == [r[0] for r in bank.rows]
    assert lab.run(root, "t1", index, job, verify=pin, **kw) == (pin, result)
    assert readers[1] == [0 if not kw else job[4:]]
    item = lab.receipt(root, "t1", job, pin)
    assert item["binding"] == index and sha(encode(item)) == pin
    with pytest.raises(Invalid, match="^hx963_existing$"):
        lab.run(root, "t1", index, job, **kw)
    with pytest.raises(Invalid, match="^ac7_seal$"):
        lab.run(root, "t1", index, job, verify="a" * 64, **kw)
    assert len(readers[1]) == 1


def test_cli_issues_only_two_pins(published, readers, capsys):
    root, _, index = published
    args = [str(root), "t1", index, "wla-reverse", "--binary", str(root / "fake")]
    lab.main(args)
    first = capsys.readouterr().out
    pin, proof = first.split()
    assert lab._pin(pin) and lab._pin(proof)
    lab.main(args + ["--verify", pin])
    assert capsys.readouterr().out == first
    assert len(readers[1]) == 1


@pytest.mark.parametrize("job", ["wla-forward", "nano-000"])
def test_incorrect_binary_option_is_invalid(published, readers, job):
    root, _, index = published
    with pytest.raises(Invalid, match="^hx963_binary$"):
        lab.run(root, "t1", index, job, binary=root if job.startswith("nano") else None)
    assert not readers[1]


@pytest.mark.parametrize("field", ["jobs", "tag", "source", "binding", "rows", "flags"])
def test_resealed_index_still_checks_internal_bindings(published, field):
    root, _, index = published
    doc = lab.schedule(root, "t1", index)
    if field == "jobs":
        doc["jobs"].reverse()
    elif field == "tag":
        doc["tag"] = "other"
    elif field == "source":
        doc["source"]["git"] = "b" * 40
    elif field == "binding":
        doc["binding"] = "c" * 64
    elif field == "rows":
        doc["rows"].reverse()
    else:
        doc["manifest"]["physical_actions_measured"] = 0
        doc["binding"] = sha(encode(doc["manifest"]))
    raw = encode(doc)
    (root / "hx904-t1" / "index.json").write_bytes(raw)
    with pytest.raises(Invalid):
        lab.schedule(root, "t1", sha(raw))


@pytest.mark.parametrize("fault", ["substitution", "wav", "git", "receipt", "extra"])
def test_changed_during_read_leaves_no_receipt(published, readers, monkeypatch, fault):
    root, _, index = published
    model, _ = readers
    saved = model.verify

    def change(*args):
        result = saved(*args)
        if fault == "substitution":
            pcm = args[-4]
            key = next(iter(pcm))
            pcm[key] = np.frombuffer(bytes(pcm[key].nbytes), dtype="<f4")
        if fault == "wav":
            rig._write(root, rig.TUNE, rig._signal(4, 3))
        if fault == "git":
            monkeypatch.setattr(lab, "revision", lambda p: "9" * 40)
        if fault == "receipt":
            args[-1]["keys"] = deepcopy(args[-1]["keys"])[::-1]
        if fault == "extra":
            (root / "hx904-t1" / "extra").touch()
        return result

    model.verify = change
    with pytest.raises(Invalid):
        lab.run(root, "t1", index, "nano-000")
    assert not lab._path(root, "t1", "nano-000").exists()


@pytest.mark.parametrize("alter", ["mode", "link", "alias", "raw", "pin"])
def test_job_requires_private_canonical_index(published, readers, alter):
    root, _, index = published
    f = root / "hx904-t1" / "index.json"
    if alter == "mode":
        f.chmod(0o644)
    elif alter == "link":
        (root / "copy").hardlink_to(f)
    elif alter == "alias":
        other = f.rename(root / "copy")
        f.symlink_to(other)
    elif alter == "raw":
        f.write_bytes(f.read_bytes() + b"\n")
        index = sha(f.read_bytes())
    else:
        index = None
    with pytest.raises(Invalid):
        lab.run(root, "t1", index, "nano-000")
    assert not readers[1]


@pytest.mark.parametrize("value", [None, "/tmp/impostor/temporal_reads_pcm.py"])
def test_refuse_foreign_pcm_before_a_job(published, readers, monkeypatch, value):
    root, _, pin = published
    monkeypatch.setattr(lab.pcm, "__file__", value)
    with pytest.raises(Invalid, match="^hx963_modules$"):
        lab.run(root, "t1", pin, "nano-000")
    assert not readers[1]


@pytest.mark.parametrize("role", ["wla", "nano", "bank"])
def test_current_reader_and_bank_paths_are_checked(monkeypatch, inventory, role):
    import importlib

    other = importlib.import_module("temporal_reads_" + role)
    root, bank = inventory
    monkeypatch.setattr(other, "__file__", str(root / "unrelated.py"))
    with pytest.raises(Invalid, match="^hx963_modules$"):
        if role == "bank":
            lab.publish(root, "t2", bank)
        else:
            lab._engine(
                "nano-000" if role == "nano" else "wla-forward",
                root / "fake" if role == "wla" else None,
            )
    assert not (root / "hx904-t2").exists()


@pytest.mark.parametrize("bad", [[], {"x": (1,)}, {7: 1}, {"x": float("nan")}])
def test_bad_reader_return_is_not_published(published, readers, bad):
    root, _, index = published
    engine, _ = readers
    engine.acquire = lambda *args: bad
    engine.verify = lambda *args: pytest.fail("bad shape reached verifier")
    with pytest.raises(Invalid, match="^hx963_document$"):
        lab.run(root, "t1", index, "nano-000")
    assert not lab._path(root, "t1", "nano-000").exists()


def test_publication_is_owned_by_the_current_checkout(inventory, monkeypatch):
    root, bank = inventory
    monkeypatch.setattr(lab.exp, "LAB", root)
    with pytest.raises(Invalid, match="^hx963_modules$"):
        lab.publish(root, "t2", bank)
    assert not (root / "hx904-t2").exists()
