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


@pytest.mark.parametrize("failure", [None, "", bytearray(), _LITERAL + _LITERAL])
def test_stream_failure_has_no_partial_output_or_chained_message(failure, capsys):
    class Stream:
        calls = 0

        def readline(self, size):
            assert size == counts._LIMIT + 1
            self.calls += 1
            if self.calls == 1:
                return _LITERAL
            return failure

    stream = Stream()
    with pytest.raises(ValueError, match="^probe_counts$") as error:
        counts.summarize(stream)
    assert stream.calls == 2
    assert error.value.__context__ is None and error.value.__cause__ is None
    assert capsys.readouterr() == ("", "")


@pytest.mark.parametrize(
    "failure, expected, message",
    [
        (None, ValueError, "probe_counts"),
        (OSError, OSError, "probe_read"),
        (PermissionError, OSError, "probe_read"),
        (EOFError, OSError, "probe_read"),
        (ValueError, RuntimeError, "probe_reader"),
        (RuntimeError, RuntimeError, "probe_reader"),
    ],
)
def test_failed_scan_does_not_keep_the_partial_scan_in_its_exception(
    failure, expected, message, capsys
):
    class Broken:
        calls = 0

        def readline(self, size):
            self.calls += 1
            if self.calls == 1:
                return _LITERAL
            if failure:
                raise failure("bad sample")
            return b"bad sample\n"

    stream = Broken()
    with pytest.raises(expected) as captured:
        counts.summarize(stream)
    assert stream.calls == 2
    assert capsys.readouterr() == ("", "")
    exc = captured.value
    assert str(exc) == message
    assert exc.__cause__ is None and exc.__context__ is None
    trace = exc.__traceback__.tb_next
    assert trace is not None and trace.tb_next is None
    assert trace.tb_frame.f_code is counts.summarize.__code__
    assert not {"line", "totals", "stream"}.intersection(trace.tb_frame.f_locals)


def test_both_setup_outcomes_are_independent():
    warning = _PREP.replace(b"late", b"unavailable")
    both = warning + _PREP.replace(b"literal", b"spanish")
    assert _read(both) == {
        "literal": dict(_ZERO, prepare_unavailable=1),
        "spanish": dict(_ZERO, prepare_late=1),
    }


def test_empty_input_is_not_evidence_of_zero_events():
    with pytest.raises(ValueError, match="^probe_counts$"):
        _read(b"")


def test_parser_error_is_distinct_from_invalid_evidence(monkeypatch):
    def broken(*_args):
        raise ValueError("internal")

    monkeypatch.setattr(counts, "_add", broken)
    with pytest.raises(RuntimeError, match="^probe_reader$") as err:
        _read(_LITERAL)
    assert err.value.__context__ is None


def test_service_batches_in_expected_cat_format_with_synthetic_stages(caplog):
    import logging
    from collections import Counter

    from nexa_ml import server

    stage = server.ProbeStage
    with caplog.at_level(logging.INFO, logger="nexa_ml.server"):
        left, right = Counter(), Counter()
        for index in range(32):
            server._ProbeTally._add(left, "literal", stage.FINISHED, True)
            outcome = (
                stage.SKIPPED
                if index < 20
                else stage.LATE
                if index == 20
                else stage.UNAVAILABLE
                if index < 24
                else stage.FINISHED
            )
            server._ProbeTally._add(right, "spanish", outcome, index >= 26)
    formatter = logging.Formatter("%(levelname)s %(name)s: %(message)s")
    data = b"".join(
        (formatter.format(r) + "\n").encode("ascii")
        for r in caplog.records
        if r.name == "nexa_ml.server"
    )
    assert not left and not right and data == _LITERAL + _SPANISH
    assert _read(data)["spanish"]["rejected"] == 2
