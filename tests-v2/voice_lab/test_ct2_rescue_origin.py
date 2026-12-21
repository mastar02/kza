"""CS166-U. Exercise provenance checks at the overlay boundary."""

import os
from pathlib import Path

import pytest

import ct2_rescue_run as run
from experiment import Invalid


@pytest.fixture
def origin(tmp_path, monkeypatch):
    # In production local files are loaded after the pinned reader's lab.
    # Keep the original reader modules here, isolate just the new overlay.
    base = tmp_path.resolve()
    here = base / "driver/tests-v2/voice_lab"
    reader = run.exp.ROOT
    top = here.parents[1]
    here.mkdir(parents=True)
    root = base / "private-data"
    root.mkdir(mode=0o700)
    for mod in (run, run.scoring):
        name = Path(mod.__file__).name
        path = here / name
        path.write_bytes(Path(mod.__file__).read_bytes())
        monkeypatch.setattr(mod, "__file__", str(path))
    (here / "CT2_RESCUE.md").write_bytes((run.exp.LAB / "CT2_RESCUE.md").read_bytes())
    binary = base / "binary"
    paths = [str(reader / "workers/nexa-ml/src"), str(run.exp.LAB), str(here)]
    monkeypatch.setenv("PYTHONPATH", os.pathsep.join(paths))
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    for name in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE"):
        monkeypatch.setenv(name, "1")
    monkeypatch.chdir(top)
    stub = dict(head="e" * 40, dirty="", target=run.READER)

    def git(wt, *args):
        assert wt == top
        return {
            ("rev-parse", "--show-toplevel"): str(top),
            ("rev-parse", "HEAD"): stub["head"],
            ("status", "--porcelain", "--untracked-files=all"): stub["dirty"],
        }[args]

    def target(path, pin):
        assert path == binary and pin == run.BINARY
        return stub["target"], (1, 2)

    monkeypatch.setattr(run, "git", git)
    monkeypatch.setattr(run.prior.link.route.router, "_target", target)
    return root, binary, stub, here, paths


def test_source_uses_the_historical_reader_and_distinct_driver(origin):
    r, b, s, _, _ = origin
    stamp, source = run._source(r, b)
    assert source == dict(
        runner=s["head"], reader=run.READER, binary=run.BINARY, plan=run.PLAN
    )
    assert stamp[:2] == (r.stat().st_dev, r.stat().st_ino)


@pytest.mark.parametrize(
    "fault",
    "gpu hf transformers order suffix modified bank plan head dirty target cwd".split(),
)
def test_every_origin_guard_fails_before_the_catalog(origin, fault, monkeypatch):
    r, b, s, here, paths = origin
    tag = "cs166u_context"
    if fault == "gpu":
        monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    elif fault == "hf":
        monkeypatch.delenv("HF_HUB_OFFLINE")
    elif fault == "transformers":
        monkeypatch.setenv("TRANSFORMERS_OFFLINE", "0")
    elif fault == "order":
        monkeypatch.setenv("PYTHONPATH", os.pathsep.join(paths[::-1]))
    elif fault == "suffix":
        monkeypatch.setenv("PYTHONPATH", os.pathsep.join([*paths, "."]))
    elif fault == "cwd":
        monkeypatch.chdir(r)
    elif fault in ("bank", "modified", "plan"):
        tag = "cs166u_source"
        if fault == "plan":
            (here / "CT2_RESCUE.md").write_text("outdated")
        else:
            m = run.reader.bank if fault == "bank" else run.prior.paired
            path = here / Path(m.__file__).name
            path.touch()
            monkeypatch.setattr(m, "__file__", str(path))
    else:
        tag = "cs166u_checkout"
        s[fault] = "?" if fault != "target" else "a" * 40
    with pytest.raises(Invalid, match=tag):
        run._source(r, b)


@pytest.mark.parametrize("source", [None, "", [], {"head": None}])
def test_malformed_source_is_a_rejected_comparison(source):
    row = dict(
        schema="nexa-synthetic-wt102-comparison-v1",
        suite="vd54",
        baseline=run.BASELINES["vd54"],
        exported=run.EXPORTED,
        binary=run.BINARY,
        source=source,
    )
    with pytest.raises(Invalid, match="cs166u_prior"):
        run._inputs(row, "vd54")
