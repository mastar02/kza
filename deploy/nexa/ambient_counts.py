"""Count local ambient events from binary stdin. No journal or panel access.

Python 3.11+. Supply LF-terminated UTF-8 lines from journalctl -o cat.
Accept tracing JSON with nested fields or tracing console (optional SGR
colors, UTC time, worker and spans, no console file/line). Require level,
target and exact event fields. Ignore lines without a literal marker. A
marker in an unrelated payload invalidates the scan. Limits including LF
are 32 KiB per line, 512 MiB total, 2,000,000 lines and 200,000 events.
Exit 0 prints only aggregate JSON. No candidates exits 3. Invalid input,
arguments, truncated lines and exceeded limits exit 2. Both are silent.

Only (room, UUID) and closed categories survive parsing. A missing endpoint
may reflect the selected journal window. Only the explicit full-queue event
means dropped. An observation alone cannot identify the private/legacy path.
Terminal and noise counts include unpaired arrivals. The paired versions and
the two outcomes in each duration band require a matching publication.
Unknown noise means no reason was logged. An invalid reason fails the scan.
"""

from dataclasses import dataclass
import json
import math
import re
import sys

ROOMS = ("escritorio", "living", "cocina", "hall")
SEGMENT = "Ambient segment"
OBSERVATION = "Ambient observation"
DROP = "Ambient room worker queue full; dropping utterance"
_MARKERS = (SEGMENT, OBSERVATION, "Ambient room worker queue full")
AUDIO = "nexa_audiod::runtime"
BRAIN = "nexa_brain::pipeline::turns"
TERMINALS = (
    "observed",
    "filtered_noise",
    "filtered_media_tv",
    "review_skipped",
    "private_paused",
    "memory_disabled",
    "paused",
    "before_resume",
    "control_changed",
    "cancelled",
    "expired_in_queue",
    "timed_out",
    "failed_closed",
    "dropped",
)
REASONS = (
    "invalid_capture",
    "invalid_scores",
    "empty",
    "no_speech",
    "low_logprob",
    "compression",
)
CODES = (
    "Cancelled",
    "Unknown",
    "InvalidArgument",
    "DeadlineExceeded",
    "NotFound",
    "AlreadyExists",
    "PermissionDenied",
    "ResourceExhausted",
    "FailedPrecondition",
    "Aborted",
    "OutOfRange",
    "Unimplemented",
    "Internal",
    "Unavailable",
    "DataLoss",
    "Unauthenticated",
)
BANDS = ("le_4000", "gt_4000_le_6960", "gt_6960")
MAX_LINE = 32768
MAX_LINES = 2_000_000
MAX_BYTES = 512 * 1024 * 1024
MAX_EVENTS = 200_000

_UUID = re.compile(
    r"[0-9a-f]{8}-[0-9a-f]{4}-4[0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}"
)
_COLOR = re.compile(r"(?:\x1b\[[0-9;]*m)+")
# tracing_subscriber::fmt: optional UTC time, level, optional worker/spans,
# then the emitting module. Never search arbitrary message bodies for fields.
_HEADER = re.compile(
    r"(?:[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}(?:\.[0-9]+)?Z +)?"
    r"(INFO|WARN) +(?:(?:main|tokio-runtime-worker) +)?(?:ThreadId\( *[0-9]+\) +)?"
    r"(?:[a-zA-Z_][a-zA-Z0-9_-]*(?:\{[^{}]*\})?: *)*([a-z_]+(?:::[a-z_]+)+): +"
)


def _need(ok):
    if not ok:
        raise ValueError


def _finite(value):
    number = float(value)
    _need(math.isfinite(number))
    return number


def _unique(pairs):
    result = {}
    for key, value in pairs:
        _need(key not in result)
        result[key] = value
    return result


def _console(line):
    header = _HEADER.match(line)
    _need(header)
    payload = line[header.end() :]
    message = next(
        m for m in (SEGMENT, OBSERVATION, DROP) if payload.startswith(m + " ")
    )
    fields = {"message": message}
    for token in payload[len(message) :].split(" "):
        if not token:
            continue
        key, sep, value = token.partition("=")
        _need(sep and key not in fields)
        if key == "capped":
            _need(value in ("true", "false"))
            value = value == "true"
        elif key in ("status", "noise_reason"):
            _need(value.startswith('"') and value.endswith('"'))
            value = value[1:-1]
        fields[key] = value
    level, target = header.groups()
    return level, target, fields


def _millis(value):
    # Rust's Duration::as_millis() is u128, also rendered as decimal by Debug.
    if type(value) is str:
        _need(re.fullmatch(r"0|[1-9][0-9]{0,22}", value))
        value = int(value)
    _need(type(value) is int and 0 <= value < (1 << 64) * 1000)
    return value


def _event(raw):
    _need(raw.endswith(b"\n") and b"\x00" not in raw)
    original = raw.decode("utf-8").strip(" \r\n")
    line = _COLOR.sub("", original).strip(" ")
    markers = sum(line.count(marker) for marker in _MARKERS)
    if not markers:
        return None
    _need(markers == 1)
    if line.startswith("{"):
        # An ANSI-decorated line is not JSON. Stripping control bytes
        # from payloads can otherwise turn invalid names into valid ones.
        _need(line == original)
        event = json.loads(
            line, object_pairs_hook=_unique, parse_constant=_finite, parse_float=_finite
        )
        data = event["fields"]
        _need(type(data) is dict)
        _need(data["message"] in (SEGMENT, OBSERVATION, DROP))
        _need(
            event.keys()
            <= {
                "timestamp",
                "level",
                "fields",
                "target",
                "span",
                "spans",
                "threadName",
                "threadId",
                "filename",
                "line_number",
            }
        )
        level, target = event["level"], event["target"]
    else:
        # Tracing colors whole fields, never the inside of a value or
        # key. Treat adjacent SGR sequences as one change of style.
        for start, end in (m.span() for m in _COLOR.finditer(original)):
            _need(
                start == 0
                or end == len(original)
                or original[start - 1] in " :="
                or original[end] in " :="
            )
        level, target, data = _console(line)

    message = data.pop("message")
    room, uid = data.pop("room_id"), data.pop("utterance_id")
    _need(room in ROOMS and type(uid) is str and _UUID.fullmatch(uid))
    _need(target == (AUDIO if message == SEGMENT else BRAIN))
    band = reason = None
    if message == DROP:
        status = "dropped"
    else:
        status = data.pop("status")
        _millis(data.pop("latency_ms"))
        if message == SEGMENT:
            _need(status in ("published", "publication_failed"))
            if status == "published":
                ms = _millis(data.pop("duration_ms"))
                capped = data.pop("capped")
                # At 150 frames only the last 0..7 quiet frames can be
                # trimmed on a cap. Natural closure trims eight frames.
                _need(800 <= ms <= 12000 and ms % 80 == 0 and capped is (ms > 142 * 80))
                band = BANDS[0] if ms <= 4000 else BANDS[1] if ms <= 6960 else BANDS[2]
        else:
            _need(status in TERMINALS and status != "dropped")
            _millis(data.pop("queue_ms"))
            if status == "filtered_noise":
                reason = "unknown"
                if "noise_reason" in data:
                    reason = data.pop("noise_reason")
                    _need(reason in REASONS)
    if status in ("expired_in_queue", "timed_out"):
        _need(data.pop("code") == "DeadlineExceeded")
    if status in ("failed_closed", "publication_failed"):
        _need(data.pop("code") in CODES)
    warning = status in (
        "expired_in_queue",
        "timed_out",
        "failed_closed",
        "publication_failed",
        "dropped",
    )
    _need(not data and level == ("WARN" if warning else "INFO"))
    return bytes.fromhex(uid.replace("-", "")), room, status, band, reason


@dataclass(slots=True)
class _Pair:
    segment: str | None = None  # band or publication_failed
    terminal: str | None = None
    reason: str | None = None
    duplicate_segments: int = 0
    duplicate_terminals: int = 0

    def add(self, status, band, reason):
        if status in ("published", "publication_failed"):
            self.duplicate_segments += int(self.segment is not None)
            self.segment = band or status
        else:
            self.duplicate_terminals += int(self.terminal is not None)
            self.terminal, self.reason = status, reason

    def count(self, out, collision):
        # One identity per room even in global. Quarantine every endpoint
        # of a reused ID, including an impossible terminal after send failure.
        out["identities"] += 1
        out["room_conflict"] += int(collision)
        out["duplicate_segments"] += self.duplicate_segments
        out["duplicate_terminals"] += self.duplicate_terminals
        if (
            collision
            or self.duplicate_segments
            or self.duplicate_terminals
            or (self.segment == "publication_failed" and self.terminal)
        ):
            out["ambiguous"] += 1
            return
        if self.segment == "publication_failed":
            out["publication_failed"] += 1
            return
        if self.terminal:
            out["terminal"][self.terminal] += 1
            if self.reason:
                out["noise_reason"][self.reason] += 1
        if self.segment is None:
            out["missing_segment"] += 1
            return
        durations = out["duration_ms"][self.segment]
        out["published"] += 1
        durations["published"] += 1
        if self.terminal is None:
            out["missing_terminal"] += 1
            return
        out["paired"] += 1
        out["paired_terminal"][self.terminal] += 1
        if self.reason:
            out["paired_noise_reason"][self.reason] += 1
        if self.terminal in ("observed", "filtered_noise"):
            durations[self.terminal] += 1


def _counts():
    return dict(
        identities=0,
        ambiguous=0,
        room_conflict=0,
        duplicate_segments=0,
        duplicate_terminals=0,
        publication_failed=0,
        published=0,
        paired=0,
        missing_segment=0,
        missing_terminal=0,
        terminal=dict.fromkeys(TERMINALS, 0),
        paired_terminal=dict.fromkeys(TERMINALS, 0),
        noise_reason=dict.fromkeys((*REASONS, "unknown"), 0),
        paired_noise_reason=dict.fromkeys((*REASONS, "unknown"), 0),
        duration_ms={k: dict(published=0, observed=0, filtered_noise=0) for k in BANDS},
    )


def _scan(source):
    by_id = {}
    size = events = lines = 0
    while raw := source.readline(MAX_LINE + 1):
        size += len(raw)
        lines += 1
        _need(len(raw) <= MAX_LINE and lines <= MAX_LINES and size <= MAX_BYTES)
        event = _event(raw)
        del raw
        if event is None:
            continue
        events += 1
        _need(events <= MAX_EVENTS)
        uid, room, status, band, reason = event
        by_id.setdefault(uid, {}).setdefault(room, _Pair()).add(status, band, reason)
    if not events:
        return None
    rooms = {room: _counts() for room in ROOMS}
    total = _counts()
    for group in by_id.values():
        for room, pair in group.items():
            pair.count(rooms[room], len(group) > 1)
            pair.count(total, len(group) > 1)
    return {"global": total, "rooms": rooms}


class NoCandidates(ValueError):
    """Valid input contained no candidate records."""


def collect(source):
    """Raise NoCandidates for empty windows and ValueError for broken events."""
    try:
        result = _scan(source)
    except Exception:
        failure = ValueError
    else:
        if result is not None:
            return result
        failure = NoCandidates
    del source
    raise failure("no candidates" if failure is NoCandidates else "invalid") from None


def main():
    if len(sys.argv) != 1:
        return 2
    try:
        result = collect(sys.stdin.buffer)
        print(json.dumps(result, sort_keys=True, separators=(",", ":")))
        return 0
    except NoCandidates:
        return 3
    except (Exception, KeyboardInterrupt):
        return 2


if __name__ == "__main__":
    sys.exit(main())
