"""WN5-S. Pure scoring of complete synthetic phrases. No dispatch or file access."""

from collections import Counter, defaultdict
from itertools import product
import re

from experiment import require
from hybrid_run import encode, sha
import measure
import wake_address_score as prior
import wake_complete_window as window
from wake_sequence_report import TARGETS, wn1

ARMS = ("alone", *prior.ARMS)
BENCHES = prior.BENCHES
FRAME = window.FRAME
CUT = 0.99
_COMMON = {
    "voice",
    "profile",
    "item",
    "category",
    "onset",
    "end",
    "pcm_sha256",
    "trace",
    "probs",
    "address",
}
_BA15 = {
    "history",
    "frames",
    "first_vad",
    "first_bank",
    "first_primary",
    "when",
    "heads",
    "first",
    "pulse",
    "fire",
    "result",
    "reasons",
}
_ONSET = (
    "no_left_margin",
    "short_history",
    "no_prior_vad",
    "short_lead",
    "loud_head",
    "no_recent_vad",
    "sparse_vad",
    "no_strong_pair",
)
_TRACE = {
    "first",
    "start",
    "last",
    "close",
    "decision",
    "end",
    "voiced",
    "consumed",
    "samples",
    "pad",
    "extra",
    "result",
    "reason",
}


def _order(bench):
    # The inventories are already authenticated. Recover their public order
    # without loading scripts, PCM or identifiers from either bank.
    if bench == "ba15":
        return [
            (v, p, i, wn1.CATEGORIES[i // 12])
            for v, i, p in product(range(4), range(72), wn1.ai.bank.PROFILES)
        ]
    source = prior.held.acoustic
    keyed = {
        sha(f"WN4-V/{v}/{f}/{r}/{p}".encode("ascii")): (
            v,
            source.PROFILES[p],
            family,
            prior.ROLES[role],
        )
        for v, (f, family), (r, role), p in product(
            range(4), enumerate(source.FAMILIES), enumerate(source.ROLES), range(2)
        )
    }
    require(sha(encode(sorted(keyed))) == prior.held.ORDER, "wn5s_grid")
    return [keyed[k] for k in sorted(keyed)]


def _trace(t):
    require(
        type(t) is dict
        and t.keys() == _TRACE
        and all(
            type(t[k]) is int for k in ("samples", "consumed", "voiced", "pad", "extra")
        )
        and all(
            t[k] is None or type(t[k]) is int
            for k in ("first", "start", "last", "close", "decision", "end")
        )
        and t["pad"] == t["extra"] == 0
        and t["samples"] % FRAME == 0
        and 1 <= t["consumed"] <= t["samples"] // FRAME <= window.front.MAX_FRAMES
        and type(t["reason"]) is type(t["result"]) is str
        and t["reason"] in window.REASONS
        and t["result"] == ("closed" if t["reason"] == "ok" else "abstain"),
        "wn5s_trace",
    )
    frames = t["samples"] // FRAME
    f, last, close, d = t["first"], t["last"], t["close"], t["decision"]
    reason, voiced = t["reason"], t["voiced"]
    if f is None:
        require(
            reason == "no_vad"
            and t["consumed"] == frames
            and voiced == 0
            and all(v is None for v in (last, close, d, t["start"], t["end"])),
            "wn5s_no_vad",
        )
        return frames
    require(
        last is not None
        and d == t["consumed"] - 1
        and 0 <= f <= last <= d < f + window.BUDGET
        and t["start"] == max(0, f - window.front.BEFORE)
        and 1 <= voiced <= last - f + 1 + int(reason == "continued")
        and t["end"] == (last + 1 + window.KEEP if reason == "ok" else None),
        "wn5s_bounds",
    )
    if close is not None:
        require(
            close == last + window.QUIET
            and last - f + 1 >= window.MIN_VOICE
            and voiced >= window.MIN_VOICE
            and close <= d <= close + window.GUARD,
            "wn5s_closure",
        )
        if reason == "continued":
            require(d > close, "wn5s_continued")
            return frames
        if d == close + window.GUARD:
            require(reason == "ok", "wn5s_guard")
            return frames
        expected = "short_guard"
    elif voiced < window.MIN_VOICE:
        expected = "sparse"
    else:
        require(d - last < window.QUIET, "wn5s_unclosed")
        expected = "no_close"
    if d == f + window.BUDGET - 1:
        expected = "deadline"
    else:
        require(d == frames - 1, "wn5s_eof")
    require(reason == expected, "wn5s_reason")
    return frames


def _history(r, frames):
    f = r["trace"]["first"]
    left, right = r["first_primary"], r["first_bank"]
    require(
        type(r["frames"]) is int
        and r["frames"] == frames
        and all(
            v is None or (type(v) is int and 0 <= v < frames)
            for v in (left, right, r["first_vad"])
        )
        and r["first_vad"] == f
        and all(
            type(r[k]) is str for k in ("first", "heads", "when", "result", "history")
        )
        and r["history"] in wn1.HISTORY
        and type(r["reasons"]) is list
        and all(type(s) is str for s in r["reasons"])
        and r["reasons"] == [s for s in _ONSET if s in r["reasons"]],
        "wn5s_history",
    )
    cross = min((v for v in (left, right) if v is not None), default=None)
    pulse = None if f is None else f + 15
    fire = None if f is None else f + 18
    heads = ("none", "primary", "bank", "both")[
        int(left is not None) + 2 * int(right is not None)
    ]
    when = wn1._timing(cross, pulse, fire)
    if when not in ("none", "after"):
        result = "ordinary"
    elif pulse is None:
        result = "no_vad"
    elif pulse >= frames:
        result = "short_pulse"
    elif fire >= frames:
        result = "short_wait"
    else:
        result = "onset_veto" if r["reasons"] else "opportunity"
    require(
        all(v is None or type(v) is int for v in (r["pulse"], r["fire"]))
        and r["pulse"] == pulse
        and r["fire"] == fire
        and r["heads"] == heads
        and r["first"]
        == (heads if left == right else "primary" if left == cross else "bank")
        and r["when"] == when
        and r["result"] == result
        and (r["result"] == "onset_veto") == bool(r["reasons"]),
        "wn5s_ordinary",
    )


def _prob(p):
    return type(p) is float and 0 <= p <= 1


def _validate(grouped):
    require(type(grouped) is dict and grouped.keys() == set(BENCHES), "wn5s_benches")
    seen = set()
    for bench in BENCHES:
        order = _order(bench)
        rows = grouped[bench]
        require(type(rows) is list and len(rows) == len(order), "wn5s_inventory")
        keys = _COMMON | (_BA15 if bench == "ba15" else {"longer"})
        for r, expected in zip(rows, order, strict=True):
            require(
                type(r) is dict
                and r.keys() == keys
                and type(r["profile"]) is type(r["category"]) is str
                and type(r["voice"]) is int
                and type(r["item"]) is type(expected[2])
                and (r["voice"], r["profile"], r["item"], r["category"]) == expected,
                "wn5s_order",
            )
            pin = r["pcm_sha256"]
            require(
                type(pin) is str
                and re.fullmatch("[0-9a-f]{64}", pin)
                and pin not in seen,
                "wn5s_pcm",
            )
            seen.add(pin)
            t = r["trace"]
            frames = _trace(t)
            require(
                type(r["onset"]) is int
                and type(r["end"]) is int
                and 0 <= r["onset"] < r["end"] <= t["samples"],
                "wn5s_reference",
            )
            if bench == "ba15":
                _history(r, frames)
            else:
                require(
                    t["samples"] == prior.held.acoustic.SAMPLES
                    and type(r["longer"]) is bool,
                    "wn5s_held",
                )
            p = r["probs"]
            require(
                (
                    type(p) is tuple
                    and len(p) == 3
                    and all(map(_prob, p))
                    and abs(sum(p) - 1) <= 1e-6
                )
                if t["result"] == "closed"
                else p is None,
                "wn5s_probs",
            )
            a = r["address"]
            ready = t["first"] is not None and t["first"] + window.front.AFTER < frames
            require(
                type(a) is dict
                and a.keys() == set(prior.ARMS)
                and all(_prob(v) if ready else v is None for v in a.values()),
                "wn5s_address",
            )
    # The original WN1 checker also fixes the historical missing counts.
    wn1.summarize(grouped["ba15"])


def _choice(probs, gate):
    admitted = probs is not None and gate is not None and gate >= CUT
    if admitted and probs[0] >= CUT:
        return True, "on"
    if admitted and probs[1] >= CUT:
        return True, "off"
    return admitted, None


def _target(r):
    if r["category"] == "request":
        if type(r["item"]) is int and r["item"] < 8:
            return TARGETS[r["item"]]
        if r["item"] in ("on", "off", "room_on", "room_off"):
            return r["item"].removeprefix("room_")
    return "control"


def _observe(r, arm):
    admitted, prediction = _choice(
        r["probs"], 1.0 if arm == "alone" else r["address"][arm]
    )
    t = r["trace"]
    closed = t["result"] == "closed"
    left = closed and t["start"] * FRAME > r["onset"]
    right = closed and t["end"] * FRAME < r["end"]
    return dict(
        voice=r["voice"],
        profile=r["profile"],
        item=r["item"],
        category=r["category"],
        history=r.get("history"),
        when=r.get("when"),
        target=_target(r),
        reason=t["reason"],
        closed=closed,
        cut_start=left,
        cut_end=right,
        covered=closed and not left and not right,
        admitted=admitted,
        prediction=prediction,
        latency=(t["consumed"] * FRAME - r["end"]) / 16 if closed else None,
    )


def _latency(rows):
    times = [r["latency"] for r in rows if r["closed"]]
    return measure.percentiles(times, signed=True) | dict(
        early=sum(v < 0 for v in times)
    )


def _counts(rows):
    reasons = Counter(r["reason"] for r in rows)
    eligible = [r for r in rows if r["target"] != "control"]
    correct = [r for r in eligible if r["prediction"] == r["target"]]
    positive = [r for r in rows if r["prediction"] is not None]
    exposed = [r for r in positive if r["target"] == "control"]
    return dict(
        n=len(rows),
        eligible=len(eligible),
        controls=len(rows) - len(eligible),
        closed=reasons["ok"],
        reasons={k: reasons[k] for k in window.REASONS},
        covered=sum(r["covered"] for r in rows),
        cut_start=sum(r["cut_start"] for r in rows),
        cut_end=sum(r["cut_end"] for r in rows),
        admitted=sum(r["admitted"] for r in rows),
        positive=len(positive),
        incomplete_positive=sum(not r["covered"] for r in positive),
        correct=len(correct),
        correct_complete=sum(r["covered"] for r in correct),
        wrong_direction=sum(
            r["prediction"] not in (None, r["target"]) for r in eligible
        ),
        absent=sum(r["prediction"] is None for r in eligible),
        exposed=len(exposed),
        exposed_cut=sum(not r["covered"] for r in exposed),
        latency_ms=_latency(rows),
        positive_latency_ms=_latency(positive),
    )


def _summary(rows, bench):
    def groups(parts, key):
        table = defaultdict(list)
        for r in parts:
            table[str(r[key])].append(r)
        return {k: _counts(v) for k, v in table.items()}

    requests = [r for r in rows if r["category"] == "request"]
    out = dict(
        total=_counts(rows),
        requests=_counts(requests),
        eligible_requests=_counts([r for r in requests if r["target"] != "control"]),
        controls=_counts([r for r in rows if r["target"] == "control"]),
        other_requests=_counts([r for r in requests if r["target"] == "control"]),
        by_request_item=groups(requests, "item"),
        **{
            "by_" + k: groups(rows, k)
            for k in ("voice", "profile", "category", "item", "target")
        },
    )
    if bench == "ba15":
        out["literal"] = _counts([r for r in requests if r["item"] == 0])
        for suffix, group in (
            ("requests", requests),
            ("literal", [r for r in requests if r["item"] == 0]),
        ):
            missing = [r for r in group if r["history"] != "published"]
            out["published_" + suffix] = _counts(
                [r for r in group if r["history"] == "published"]
            )
            out["missing_" + suffix] = _counts(missing)
            out["missing_clear_" + suffix] = _counts(
                [r for r in missing if r["when"] == "none"]
            )
    return out


def summarize(grouped) -> dict:
    """Score all waves. Coverage and original history never enter a prediction."""
    _validate(grouped)
    arms = {}
    choices = {}
    for arm in ARMS:
        details = {}
        choices[arm] = {}
        blockers = []
        for bench in BENCHES:
            rows = [_observe(r, arm) for r in grouped[bench]]
            choices[arm][bench] = [r["prediction"] for r in rows]
            details[bench] = _summary(rows, bench)
            total = details[bench]["total"]
            for key in ("wrong_direction", "exposed", "incomplete_positive"):
                if total[key]:
                    blockers.append(bench + "_" + key)
            if not total["correct_complete"]:
                blockers.append(bench + "_no_complete")
        if not details["ba15"]["missing_clear_requests"]["correct_complete"]:
            blockers.append("no_clear_missing_request")
        arms[arm] = dict(**details, discard=bool(blockers), blockers=blockers)
    return dict(
        wave_results_sha256=sha(encode(grouped)),
        decisions_sha256=sha(encode(choices)),
        arms=arms,
    )
