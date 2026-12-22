"""AC9 with optional PX3 and RW160. Count views via the authorized local panel.

The caller provides a live authenticated /ws/voices connection and the
loopback GET/POST adapter. No credentials, filenames, captures, or text
are accepted on a command line. The only result is a set of counts.
"""

from collections import Counter
import hashlib
import json
import math
import time
import uuid

ROOMS = ("escritorio", "living", "cocina", "hall")
KINDS = ("command", "conversation", "incomplete", "recovered", "follow_up")
ORIGINS = ("direct", "ambiguous", "cut", "secondary")
CONTRAST = ("missing", "unclassified", "zero", "equal", "live", "other")
PROFILES = ("neutral", "other_neutral", "peak", "hp100")
SIGNALS = ("none", "detector", "levels", "quiet", "brief", "sustained")
MARGINS = ("unknown", "rail", "below_two", "below_four", "four")
STATES = ("absent", "pending", "done", "unavailable")
FLAGS = (
    "ambient_signals",
    "signal_windows",
    "paired_windows",
    "rate_replay",
    "quality_reasons",
    "channel_timing",
    "trial_voice",
    "turn_signals",
    "voice_bounds",
    "signal_bands",
    "acoustic_only",
)
CHANNEL = "voices:captures"
MAX = 8192
PAGE = 24
UPPER = 2**53 - 1


class Changed(Exception):
    """Discard the entire comparison, never print a response or exception."""


def _need(ok):
    if not ok:
        raise Changed()


def _uuid(v):
    _need(type(v) is str and len(v) == 36)
    key = uuid.UUID(v)
    _need(str(key) == v and key.int != 0)
    return v


def _status(value):
    _need(
        value["enabled"] is True
        and value["private_mode"] is True
        and value["persistence_failed"] is False
        and value["voice_evaluation_only"] is False
        and type(value["max_hours"]) is int
        and value["max_hours"] == 24
        and type(value["revision"]) is str
        and 1 <= len(value["revision"]) <= 64
    )
    a, b = value["saved_requests"], value["saved_segments"]
    _need(type(a) is int and type(b) is int and min(a, b) >= 0 and a + b <= MAX)
    return value["revision"], a, b


def _profile(raw, name, counts):
    _need(
        type(raw) is dict
        and raw.keys() == {"trial_state", "trial_signal", "trial_margin"}
    )
    state, signal, margin = (
        raw[k] for k in ("trial_state", "trial_signal", "trial_margin")
    )
    _need(state in STATES and signal in SIGNALS and margin in MARGINS)
    _need(state not in STATES[:2] or signal == "none")
    _need((margin == "unknown") == (signal in SIGNALS[:2]))
    counts[name + "_state_" + state] += 1
    counts[name + "_signal_" + signal] += 1
    counts[name + "_margin_" + margin] += 1
    if state == "done" and signal == "none":
        counts[name + "_done_without_replay"] += 1
    return state != "absent", signal


def _group(row):
    # The requested projection fixes the exact field set for the entire scan.
    kind = row["kind"]
    if "command_origin" not in row:
        return kind
    origin = row["command_origin"]
    _need(type(origin) is str)
    if kind != "command":
        _need(origin == "not_command")
        return kind
    _need(origin in ORIGINS)
    return "command_" + origin


def _reads(raw, trials, paired, counts):
    # The archive stores the status of each attempt before a client opens
    # anything. Done is neither a successful decryption nor a correct word.
    _need(type(raw) is dict and raw.keys() == {"second", "third"})
    a, b = raw["second"], raw["third"]
    _need(all(type(v) is str and v in STATES[1:] for v in (a, b)))
    counts[f"reads_{a}_{b}"] += 1
    if a != "unavailable" or b != "unavailable":
        return
    counts["without_reads"] += 1
    if paired:
        counts["without_reads_paired"] += 1
    stored = []
    pending = absent = False
    for name, trial in zip(PROFILES, trials, strict=True):
        state = trial["trial_state"]
        counts[f"without_reads_{name}_{state}"] += 1
        if state == "done":
            stored.append(name)
            if trial["trial_signal"] == "sustained":
                counts[f"without_reads_{name}_sustained"] += 1
        pending |= state == "pending"
        absent |= state == "absent"
    # Restrict only/none/multiple to four terminal observations. An absent
    # channel never competed. Partition rows pending first, then absent.
    if pending:
        counts["without_reads_pending"] += 1
    elif absent:
        counts["without_reads_absent"] += 1
    elif not stored:
        counts["without_reads_none_done"] += 1
    elif len(stored) == 1:
        counts["without_reads_only_" + stored[0]] += 1
    else:
        counts["without_reads_multiple_done"] += 1


def _joint(a, b, paired, rounding, counts):
    # One sparse cell per eligible crop. A and B are the two neutral channels.
    # PW1 availability is independent of whether both replays supplied VAD.
    ma, mb = a["trial_margin"], b["trial_margin"]
    sa, sb = a["trial_signal"], b["trial_signal"]
    if "levels" in (sa, sb):
        vad = "incomplete"
    elif sa == "sustained":
        vad = "both" if sb == "sustained" else "a_only"
    else:
        vad = "b_only" if sb == "sustained" else "neither"
    pair = "paired" if paired else "unpaired"
    counts[f"joint_cell_{pair}_{rounding}_a_{ma}_b_{mb}_vad_{vad}"] += 1

    # These subsets overlap the cells. "four" means peak magnitude < 8192
    # S16 units throughout. Silence and safe gain cannot be inferred.
    if (ma == "rail") != (mb == "rail"):
        counts["joint_rail_a_only" if ma == "rail" else "joint_rail_b_only"] += 1
    if ma == "four" and vad == "b_only":
        counts["joint_weak_a_b_only"] += 1
        counts[f"joint_weak_a_{sa}_b_sustained"] += 1
    if mb == "four" and vad == "a_only":
        counts["joint_weak_b_a_only"] += 1
        counts[f"joint_weak_b_{sb}_a_sustained"] += 1


def _measure(row, counts, joint_channels=False):
    contrast = row["channel_contrast"]
    kind = row["kind"]
    pair = row["pair_available"]
    _need(contrast in CONTRAST and kind in KINDS and type(pair) is bool)
    bound = row["rounding_contrast"]
    if contrast in ("missing", "unclassified", "zero"):
        _need(bound == contrast)
    else:
        _need(
            bound in ("clipped", "indeterminate")
            or (contrast in ("live", "other") and bound == contrast)
        )
    views = row["trial_coverage"]
    _need(type(views) is list and len(views) == 4)
    values = [_profile(v, p, counts) for v, p in zip(views, PROFILES, strict=True)]
    (live, base), (other, peer), (peak, _), (hp, _) = values
    _need(live == peak == hp)
    _need(not other or (live and kind == "command" and contrast != "missing"))
    if row.get("command_origin") in ("cut", "secondary"):
        _need(not other and not pair)
    if kind == "incomplete":
        _need(live and contrast == "missing")
    elif contrast == "missing":
        _need(not live)
    measured = base in SIGNALS[2:] and peer in SIGNALS[2:]
    _need(not pair or measured)
    if "read_coverage" in row:
        _reads(row["read_coverage"], views, pair, counts)
    counts["clips"] += 1
    counts["contrast_" + contrast] += 1
    counts["rounding_" + bound] += 1
    if measured:
        counts["both_levels"] += 1
        counts["paired" if pair else "both_levels_without_pair"] += 1
        if joint_channels and kind == "command":
            _joint(views[0], views[1], pair, bound, counts)
    # Both VAD denominators must be observed. "No measurement" is never
    # treated as quiet. These counts overlap when three profiles are present.
    for name, (_, candidate) in zip(PROFILES[1:], values[1:], strict=True):
        if base in SIGNALS[3:] and candidate in SIGNALS[3:]:
            counts[name + "_compared"] += 1
            counts[name + "_gain_sustained"] += int(
                base != "sustained" and candidate == "sustained"
            )
            counts[name + "_loss_sustained"] += int(
                base == "sustained" and candidate != "sustained"
            )


def _send(ws, body):
    ws.send(json.dumps(body, allow_nan=False))


def _open(ws):
    _send(ws, dict(type="live_hello", version=3, client_id=str(uuid.uuid4())))
    hello = json.loads(ws.recv(3))
    _need(hello["type"] == "live_reset")
    payload = hello["payload"]
    _send(
        ws,
        dict(
            type="live_reset_ack",
            id=_uuid(payload["id"]),
            nonce=_uuid(payload["nonce"]),
        ),
    )
    ready = json.loads(ws.recv(3))
    _need(
        ready["type"] == "rest_ready"
        and type(ready["channels"]) is list
        and CHANNEL in ready["channels"]
    )
    return _uuid(ready["connection_id"])


def _check(ws):
    # An unexpected live frame (including a reset), a timeout on the
    # round trip or any closed socket invalidates the complete comparison.
    _need(ws.ping().wait(1))
    try:
        ws.recv(0.01)
    except TimeoutError:
        return
    raise Changed()


def _time(x):
    _need(type(x) in (int, float) and math.isfinite(x))
    return x


class _Scan:
    def __init__(
        self,
        window,
        live,
        deliveries,
        command_origin,
        read_coverage,
        joint_channels=False,
    ):
        self.joint_channels = joint_channels
        self.flags = FLAGS
        self.fields = {
            "index",
            "kind",
            "expires_at",
            "older",
            "channel_contrast",
            "rounding_contrast",
            "trial_coverage",
            "pair_available",
        }
        if command_origin:
            self.flags = (*FLAGS, "command_origin")
            self.fields.add("command_origin")
        if read_coverage:
            self.flags = (*self.flags, "read_coverage")
            self.fields.add("read_coverage")
        self.window = window
        self.live = live
        self.deliveries = deliveries
        self.expires = math.inf
        self.seen = set()
        self.sessions = 0
        self.tape = hashlib.sha256()
        self.counts = {room: {} for room in ROOMS}

    def _page(self, reply, room, cursor, now):
        _need(
            reply.keys() == {"connection_id", "snapshot", "channel", "next_cursor"}
            and reply["connection_id"] == self.live
            and reply["channel"] == CHANNEL
            and reply["next_cursor"] is None
        )
        snap = reply["snapshot"]
        if snap is None:
            _need(cursor == 0)
            return None, 0
        _need(
            snap.keys()
            == {
                "channel",
                "observed_at",
                "expires_at",
                "receipt",
                "rows",
                "event_id",
                "next_cursor",
            }
            and snap["channel"] == CHANNEL
            and snap["next_cursor"] is None
        )
        event = _uuid(snap["event_id"])
        start, stop = _time(snap["observed_at"]), _time(snap["expires_at"])
        _need(start <= now < stop <= start + 300)
        self.expires = min(self.expires, stop)
        ack = snap["receipt"]
        _need(ack.keys() == {"ticket", "nonce"})
        result = dict(ticket=_uuid(ack["ticket"]), nonce=_uuid(ack["nonce"]))
        # Receipt::new issues all three UUIDs afresh for every nonempty
        # page. Identical row contents count twice only with fresh delivery.
        for key in (event, result["ticket"], result["nonce"]):
            _need(key not in self.deliveries)
            self.deliveries.add(key)
        rows = snap["rows"]
        _need(type(rows) is list and 1 <= len(rows) <= PAGE)
        previous = cursor or UPPER
        for pos, row in enumerate(rows, 1):
            _need(row.keys() == self.fields)
            k, exp, kind, more = (
                row["index"],
                row["expires_at"],
                row["kind"],
                row["older"],
            )
            _need(
                type(k) is int
                and 0 < k < previous
                and k not in self.seen
                and len(self.seen) < MAX
            )
            _need(type(exp) is int and now < exp <= now + 86400)
            _need(type(more) is bool and (not more or pos == PAGE))
            _need(kind in KINDS)
            self.expires = min(self.expires, exp)
            self.seen.add(k)
            previous = k
            self.sessions += int(kind == "conversation")
            counts = self.counts[room].setdefault(_group(row), Counter())
            _measure(row, counts, self.joint_channels)
            # Expiry projected from the minimum of two clocks can round
            # down by a second on the second read. Check both, hash neither.
            signed = {key: v for key, v in row.items() if key != "expires_at"}
            self.tape.update(json.dumps([room, signed], sort_keys=True).encode())
        return result, previous if more else 0

    def read(self, api, ws, clock):
        revision, requests, segments = self.window
        for room in ROOMS:
            cursor = 0
            for _ in range((MAX + PAGE - 1) // PAGE):
                q = dict(
                    view="private_review",
                    room_id=room,
                    before=cursor,
                    revision=revision,
                    **dict.fromkeys(self.flags, True),
                )
                receipt, cursor = self._page(api(q, self.live), room, cursor, clock())
                _need(clock() < self.expires)
                if receipt:
                    _send(ws, dict(type="live_ack", receipts=[receipt]))
                if not cursor:
                    break
            else:
                raise Changed()
        _need(len(self.seen) == requests + segments and self.sessions == segments)
        _need(_status(api()) == self.window)
        _check(ws)
        _need(clock() < self.expires)
        return self.tape.digest(), self.expires, self.counts


def collect(
    api,
    ws,
    *,
    command_origin=False,
    read_coverage=False,
    joint_channels=False,
    clock=time.time,
    monotonic=time.monotonic,
):
    """Two matching inventory scans over the same permission and connection.

    With command_origin=True, require PX3 on every row and split only
    commands into the observed origin groups. Never retry a weaker projection.
    Adding read_coverage=True requires PX3 and counts the intersection of
    two unavailable rereads with stored trial states, even without pair data.
    Only rows with four terminal trials contribute to exclusive outcomes.
    Individual trial counts apply regardless of the other trials' states.

    joint_channels=True adds only local counts for commands with both levels.
    Only joint_cell_* keys partition both_levels. A is neutral and B is
    other_neutral. An exclusive sustained run needs VAD on both sides.
    No wire flag or additional observation is requested.
    """
    try:
        _need(
            type(command_origin) is type(read_coverage) is type(joint_channels) is bool
        )
        _need(not read_coverage or command_origin)
        begin, started = clock(), monotonic()
        window = _status(api())
        live = _open(ws)
        deliveries = set()

        def scan():
            return _Scan(
                window, live, deliveries, command_origin, read_coverage, joint_channels
            ).read(api, ws, clock)

        first, end, _ = scan()
        second, deadline, counts = scan()
        now = clock()
        elapsed = monotonic() - started
        _need(
            first == second
            and 0 <= elapsed < 30
            and begin <= now < min(end, deadline)
            and abs(now - begin - elapsed) < 1
        )
        return counts
    except Exception:
        raise Changed() from None
