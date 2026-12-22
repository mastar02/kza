"""VD256. Exercise synthetic ledgers with compensating response changes."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory

import pytest

from experiment import Invalid
from hybrid_run import encode, sha
import test_design_release as fixtures
from test_prompt_pair import _exposes_phrase, _phrases
import verified_transition_run as lab

references = fixtures.references
source = fixtures.source
VERSION = "73"


def test_partition_rechecks_twenty_indices_and_preserves_both_oracles(
    tmp_path, references, monkeypatch, capsys
):
    with TemporaryDirectory(dir=tmp_path.resolve()) as tmp:
        root = Path(tmp)
        old = fixtures._guide_batches(root, references, monkeypatch)
        pins = fixtures._split(root, old, VERSION)
        pin = lab.release.run(root, VERSION, pins)
        args = [str(root), VERSION, pin]
        assert lab.main(args) == 0
        out = root / "vd256-safe73.json"
        raw = out.read_bytes()
        seal = sha(raw)
        assert capsys.readouterr() == (seal + "\n", "")
        doc = json.loads(raw)
        assert doc["source"] == pin and doc["comparison"]["oracles"] == {
            "a": "FJ1",
            "b": "PJ87",
        }
        assert doc["report"]["physical_actions_measured"] is False
        assert doc["report"]["production_authorized_by_report"] is False
        assert not _exposes_phrase(
            doc, _phrases(c for _, c, _, _ in fixtures.vd._grid())
        )
        assert b"blind-vd54" not in raw and encode(doc) == raw
        for name, pair in doc["report"]["pairs"].items():
            n = 6 if name in ("af_bf", "ar_br") else 0
            group = pair["requests"]["total"]
            assert group["n"] == 118
            assert group["bits"]["success"] == dict(before=6, after=6, lost=n, gained=n)
            assert group["bits"]["reply_unflagged"] == group["bits"]["success"]
        moment = out.stat().st_ctime_ns
        verify = [*args, "--verify", seal]
        assert lab.main(verify) == 0
        assert capsys.readouterr() == (seal + "\n", "")
        assert lab.main(verify + ["--verify", seal]) == 2
        assert lab.main(args) == 2
        assert lab.main([*args, "--verify", pin]) == 2
        assert lab.main([str(root), VERSION, seal, "--verify", seal]) == 2
        slot = fixtures._folder(root, 14, VERSION) / "index.json"
        slot.write_bytes(slot.read_bytes() + b" ")
        assert lab.main(verify) == 2
        assert capsys.readouterr() == ("", "vd256_invalid\n" * 5)
        assert out.read_bytes() == raw and out.stat().st_ctime_ns == moment


@pytest.mark.parametrize(
    ("version", "pin", "verify"),
    [
        ("60", "a" * 64, None),
        (73, "a" * 64, None),
        ("73", None, None),
        ("73", "x" * 64, None),
        ("73", "a" * 64, True),
        ("73", "a" * 64, "a" * 63),
        ("../73", "a" * 64, None),
    ],
)
def test_fail_before_opening_any_path(version, pin, verify):
    with pytest.raises(Invalid, match="vd256_arguments"):
        lab._scope(version, pin, verify)
