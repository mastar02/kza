"""RV549. Reduce the two ML diagnostics from a single local service run.

The caller must scope journalctl to one invocation, select only these two
events in cat mode and check both its exit and the original grant before
using the result. The two readers have independent batches. Missing rows
and partially filled batches are unknowable. Measurements are opportunities,
not completed deliveries, transcriptions, wake hits or unique requests.
"""

import re

_READERS = ("literal", "spanish")
_OUTCOMES = ("skipped", "late", "unavailable", "rejected", "measured")
_FIELDS = ("batches", *_OUTCOMES, "prepare_late", "prepare_unavailable")
_MAX_LINES = 65_536
_LIMIT = 192
_NUMBER = rb"(0|[1-9][0-9]?)"
_BATCH = re.compile(
    rb"INFO nexa_ml\.server: ml_review_probes reader=(literal|spanish) n=32"
    + b"".join(b" " + key.encode("ascii") + b"=" + _NUMBER for key in _OUTCOMES)
    + b"\n"
)
_LOAD = re.compile(
    rb"WARNING nexa_ml\.review: Private review auxiliary model preparation failed"
    rb" reason=(late|unavailable) reader=(literal|spanish)\n"
)


def _add(totals, line):
    if match := _BATCH.fullmatch(line):
        reader, *counts = match.groups()
        values = tuple(map(int, counts))
        if sum(values) != 32:
            raise ValueError
        target = totals[reader.decode("ascii")]
        target["batches"] += 1
        for field, value in zip(_OUTCOMES, values, strict=True):
            target[field] += value
    elif match := _LOAD.fullmatch(line):
        reason, reader = match.groups()
        totals[reader.decode("ascii")]["prepare_" + reason.decode("ascii")] += 1
    else:
        raise ValueError


def _scan(stream):
    totals = {name: dict.fromkeys(_FIELDS, 0) for name in _READERS}
    for index in range(_MAX_LINES + 1):
        line = stream.readline(_LIMIT + 1)
        if type(line) is not bytes or len(line) > _LIMIT:
            break
        if not line and index:
            return totals
        if not line or index == _MAX_LINES:
            break
        _add(totals, line)
    raise ValueError


def summarize(stream):
    """Require at least one complete event. Suppress payloads on failure."""
    try:
        return _scan(stream)
    except (ValueError, OSError, EOFError):
        unexpected = False
    except Exception:
        # Distinguish an internal error without exposing the input or chaining
        # a stream exception. Raise outside the scope holding the partial tally.
        unexpected = True
    del stream
    if unexpected:
        raise RuntimeError("probe_reader")
    raise ValueError("probe_counts")
