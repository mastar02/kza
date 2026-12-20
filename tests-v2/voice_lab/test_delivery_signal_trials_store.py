"""FT64-C. The full synthetic campaign fixture never patches this filesystem."""

import pytest

import delivery_signal_trials as trials
from experiment import Invalid
from hybrid_run import encode, sha


@pytest.fixture
def saved(tmp_path, monkeypatch):
    root = tmp_path.resolve()
    root.chmod(0o700)
    args = root, root / "local", "5" * 64, "7" * 64

    def build(folder, binary, pin, readings, stored):
        assert (folder, binary, pin, readings) == args
        files = {key: encode([key]) for key in trials.FILES}
        files[trials.INDEX] = encode(
            dict(pilot=False, outputs={k: sha(v) for k, v in files.items()})
        )
        return files

    monkeypatch.setattr(trials, "_files", build)
    seal = trials.run(*args)
    assert len(trials._stored(root / trials.FOLDER, seal)) == 26
    assert trials.run(*args, verify=seal) == seal
    return args, root / trials.FOLDER, seal


def test_no_cross_stage_or_duplicate_submission(saved):
    args, folder, seal = saved
    with pytest.raises(Invalid, match="ft64c_new"):
        trials.run(*args)
    with pytest.raises(Invalid, match="ft64_files"):
        trials.signals._stored(folder, seal, False)
    with pytest.raises(Invalid, match="ft64_manifest"):
        trials.signals._stored(folder, seal, True, names=trials.FILES)


@pytest.mark.parametrize(
    "bad",
    ["extra", "index", "readings", "pin", "record", "rebuilt", "renamed", "symlink"],
)
def test_any_unverified_result_invalidates_the_comparison(saved, bad):
    args, folder, seal = saved
    file = folder / "forward-original.jsonl"
    if bad == "extra":
        (folder / "extra").touch(mode=0o600)
    elif bad == "index":
        seal = "0" * 64
    elif bad == "readings":
        args = (*args[:-1], b"1" * 64)
    elif bad == "pin":
        args = (*args[:-2], "A" * 64, args[-1])
    elif bad in ("record", "rebuilt"):
        file.write_bytes(encode(dict(unsafe=True)))
        if bad == "rebuilt":
            index = folder / trials.INDEX
            record = trials.stage.record(index.read_bytes(), "index")
            record["outputs"][file.name] = sha(file.read_bytes())
            index.write_bytes(encode(record))
            seal = sha(index.read_bytes())
    elif bad == "renamed":
        file.rename(folder / "bad")
    else:
        dest = folder.parent / "external"
        file.rename(dest)
        file.symlink_to(dest)
    with pytest.raises(Invalid):
        trials.run(*args, verify=seal)


def test_anchor_binds_the_original_silent_model_and_both_directions(
    monkeypatch, tmp_path
):
    def read(folder, pilot, seal):
        assert (
            folder == tmp_path / "ft63-echo1"
            and pilot is False
            and seal == trials.ANCHOR
        )
        return {
            f"{m}-{o}.jsonl": encode([m, o])
            for m in trials.echo.MODELS
            for o in trials.signals.PASSES
        }

    monkeypatch.setattr(trials.echo, "_saved", read)
    assert trials._anchor(tmp_path) == {
        o: encode(["silent", o]) for o in trials.signals.PASSES
    }
