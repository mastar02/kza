"""WLA6-P. All six readings belong to the same synthetic reference."""

from unittest.mock import Mock

import pytest

from experiment import Invalid
from hybrid_run import encode, sha
import test_whisper_edges_decode as fixture
import whisper_edges_anchor as w


def test_ignore_only_elapsed_time(monkeypatch):
    tape, _, (reads, metrics) = fixture.run(fixture.w, 521, monkeypatch)
    rows = list(fixture.toy.slots(521))
    rows[14]["cpu_ns"] += 1
    altered = b"".join(map(encode, rows))
    result = w._compare(fixture.KEYS[:521], tape, altered, fixture.LEXICON)
    assert result["rows"] == 3126 and result["signals"] == 521
    assert result["decoded"] == sha(encode(reads))
    assert result["normalized_tokens"] == sha(encode(w._slots(tape)))
    assert result["generation"].keys() == metrics["cost"].keys()


def test_even_token_changes_without_a_text_difference_fail(monkeypatch):
    rows = list(fixture.toy.slots(1))
    tape = b"".join(map(encode, rows))
    rows[-1]["tokens"] = [202, 204]
    different = b"".join(map(encode, rows))
    projected = ({}, dict(blocked_by=[]))
    monkeypatch.setattr(w.run.prior.decoder, "decode", Mock(return_value=projected))
    monkeypatch.setattr(w.run.decoder, "decode", Mock(return_value=projected))
    with pytest.raises(Invalid, match="wla6p_changed"):
        w._compare(["a" * 64], tape, different, ())


def test_no_cli_details_on_unverified_anchor(monkeypatch, capsys):
    monkeypatch.setattr(w, "check", Mock(side_effect=RuntimeError("test only")))
    assert w.main(["root"]) == 1
    assert capsys.readouterr() == ("", "")
