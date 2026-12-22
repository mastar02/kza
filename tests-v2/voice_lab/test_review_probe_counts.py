"""Synthetic RV549 tests. No system journal or review access."""

from io import BytesIO

import pytest

import review_probe_counts as counts

_LITERAL = (
    b"INFO nexa_ml.server: ml_review_probes reader=literal n=32 skipped=0 late=0 "
    b"unavailable=0 rejected=0 measured=32\n"
)
_SPANISH = (
    b"INFO nexa_ml.server: ml_review_probes reader=spanish n=32 skipped=20 late=1 "
    b"unavailable=3 rejected=2 measured=6\n"
)
_PREP = (
    b"WARNING nexa_ml.review: Private review auxiliary model preparation failed "
    b"reason=late reader=literal\n"
)
_ZERO = {
    "batches": 0,
    "skipped": 0,
    "late": 0,
    "unavailable": 0,
    "rejected": 0,
    "measured": 0,
    "prepare_late": 0,
    "prepare_unavailable": 0,
}


def _read(body):
    return counts.summarize(BytesIO(body))


def test_closed_batches_count_unequal_readers_and_keep_setup_separate():
    warning = _PREP.replace(b"late", b"unavailable").replace(b"literal", b"spanish")
    rows = [_PREP, _LITERAL, warning, _SPANISH, _PREP, _LITERAL]
    expected = {
        "literal": dict(_ZERO, batches=2, measured=64, prepare_late=2),
        "spanish": dict(
            batches=1,
            skipped=20,
            late=1,
            unavailable=3,
            rejected=2,
            measured=6,
            prepare_late=0,
            prepare_unavailable=1,
        ),
    }
    for ordered in (rows, reversed(rows)):
        assert _read(b"".join(ordered)) == expected
    assert _read(b"") == {"literal": _ZERO, "spanish": _ZERO}
    assert _read(_PREP) == {"literal": dict(_ZERO, prepare_late=1), "spanish": _ZERO}


@pytest.mark.parametrize(
    "name", ("skipped", "late", "unavailable", "rejected", "measured")
)
@pytest.mark.parametrize("reader", ("literal", "spanish"))
def test_all_opportunities_can_share_one_outcome(name, reader):
    body = _LITERAL.replace(b"literal", reader.encode()).replace(b"=32\n", b"=0\n")
    key = name.encode()
    single = body.replace(key + b"=0", key + b"=32")
    assert _read(single)[reader] == dict(_ZERO, batches=1, **{name: 32})


@pytest.mark.parametrize(
    "invalid",
    (
        b"\n",
        b"\x00" + _LITERAL,
        b"prefix " + _SPANISH,
        _LITERAL[:-1],
        _SPANISH[:-1] + b"\r\n",
        _PREP[:-1] + b" value=other\n",
        _LITERAL[:-1] + b" measured=0\n",
        _LITERAL.replace(b"INFO", b"WARNING"),
        _PREP.replace(b"nexa_ml.review", b"nexa_mlXreview"),
        _PREP.replace(b"late", b"ready"),
        _PREP.replace(b" reader=literal", b""),
        _LITERAL.replace(b"literal", b"other"),
        _LITERAL.replace(b"literal", b"literal "),
        _LITERAL.replace(b" n=32", b" n=31"),
        _LITERAL.replace(b"n=32", b"n=032"),
        _LITERAL.replace(b"late=0", b"late=1"),
        _LITERAL.replace(b"=32\n", b"=31\n"),
        _LITERAL.replace(b"late=0", b"late=00"),
        _LITERAL.replace(b"late=0", b"late=-0"),
        _LITERAL.replace(b"late=0", b"late=+0"),
        _LITERAL.replace(b"late=0", b"late=\xd9\xa0"),
        _LITERAL.replace(b"late=0", b"late=\xff"),
        _LITERAL.replace(b"rejected=0 measured=32", b"measured=32 rejected=0"),
        _LITERAL.replace(b"skipped=0", b"skipped=" + b"1" * 64),
        _LITERAL.replace(b"reader", b"reader\nINFO"),
    ),
)
def test_discard_even_a_valid_prefix(invalid):
    with pytest.raises(ValueError, match="^probe_counts$") as error:
        _read(_SPANISH + invalid)
    assert error.value.__context__ is None


def test_boundaries(monkeypatch):
    monkeypatch.setattr(counts, "_MAX_LINES", 2)
    monkeypatch.setattr(counts, "_LIMIT", len(_LITERAL))
    assert _read(_LITERAL * 2)["literal"]["batches"] == 2
    with pytest.raises(ValueError, match="^probe_counts$"):
        _read(_LITERAL * 3)
    monkeypatch.setattr(counts, "_LIMIT", len(_LITERAL) - 1)
    with pytest.raises(ValueError, match="^probe_counts$"):
        _read(_LITERAL)


@pytest.mark.parametrize("failure", [True, None, "", bytearray(), _LITERAL + _LITERAL])
def test_stream_failure_has_no_partial_output_or_chained_message(failure, capsys):
    class Stream:
        calls = 0

        def readline(self, size):
            assert size == counts._LIMIT + 1
            self.calls += 1
            if self.calls == 1:
                return _LITERAL
            if failure is True:
                raise OSError("untrusted")
            return failure

    stream = Stream()
    with pytest.raises(ValueError, match="^probe_counts$") as error:
        counts.summarize(stream)
    assert stream.calls == 2
    assert error.value.__context__ is None and error.value.__cause__ is None
    assert capsys.readouterr() == ("", "")
