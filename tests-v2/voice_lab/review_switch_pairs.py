"""RV600. Count paired private off hypotheses using only closed projections.

Run only inside the authorized private reader. The caller keeps the source
grant live, rechecks expiry and the revision, discards incomplete scans and
suppresses small groups. No I/O, model, PCM, utterance text, identifiers or
effect client here. Three transforms of one wave share an ASR and are never
independent votes. A predicted target is not a permission or a reference.
"""

ROOMS = ("escritorio", "living", "cocina", "hall")
PROFILES = ("neutral", "peak", "hp100")
_INTENTS = {
    "room_on",
    "room_off",
    "light_on",
    "light_off",
    "yellow",
    "brightness",
    "light_setting",
    "climate",
    "scene",
    "clarify",
    "light_state",
    "climate_state",
    "temperature",
    "time",
    "compound",
    "blocked",
    "unknown",
}
_PAIRS = (("np", 0, 1), ("nh", 0, 2), ("ph", 1, 2))
_FLAGS = (
    "available",
    "name_gain",
    "name_loss",
    "off_gain",
    "off_loss",
    "both_off",
    "both_named_off",
    "same_off_gain_name",
    "same_off_loss_name",
    "opposite",
)
FIELDS = (
    "rows",
    "unmeasured",
    "brief",
    "early",
    "prefix",
    "complete",
    "any_off",
    "all_off",
    "all_named_off",
    "incompatible",
    "early_off",
    "prefix_off",
    *(pair + "_" + flag for pair, _, _ in _PAIRS for flag in _FLAGS),
)


def _check(ok):
    if not ok:
        raise ValueError("rv600_projection")


def _keys(x, keys):
    _check(type(x) is dict and all(type(k) is str for k in x) and x.keys() == set(keys))


def _label(room, entry):
    _check(type(entry) is tuple and len(entry) == 2)
    status, guess = entry
    _check(
        type(status) is str and status in ("missing", "pending", "unavailable", "done")
    )
    if status != "done":
        _check(guess is None)
        return None
    _keys(guess, ("named", "intent", "target", "percent"))
    name, intent, target, pct = (
        guess[k] for k in ("named", "intent", "target", "percent")
    )
    _check(type(name) is bool and type(intent) is str and intent in _INTENTS)
    _check(target is None or type(target) is str and target in (*ROOMS, "other"))
    if intent == "brightness":
        _check(type(pct) is int and 0 <= pct <= 100)
    else:
        _check(pct is None)
    return (
        name,
        intent == "light_off" and target == room,
        intent == "light_on" and target == room,
    )


def _span(voice):
    if voice is None:
        return "unmeasured"
    _check(type(voice) is dict)
    has_bounds = "bounds" in voice
    fields = ("frames", "voiced", "strong", "longest")
    _keys(voice, (*fields, "bounds") if has_bounds else fields)
    n, v, s, k = (voice[x] for x in fields)
    _check(all(type(x) is int for x in (n, v, s, k)))
    _check(1 <= n <= 87 and 0 <= k <= s <= v <= n and s <= k * (n - s + 1))
    if not has_bounds:
        return "unmeasured"
    keys = ("first", "last", "first_strong", "last_strong")
    b = voice["bounds"]
    _keys(b, keys)
    x, y, i, j = (b[f] for f in keys)
    _check(all(type(a) is int for a in (x, y, i, j)))
    for a, z, count in ((x, y, v), (i, j, s)):
        if count:
            _check(1 <= a <= z <= n and (a == z) == (count == 1) and z - a + 1 >= count)
        else:
            _check(a == z == 0)
    if s:
        _check(x <= i <= j <= y and (x < i) + (j < y) <= v - s)
        width = j - i + 1
        _check(s <= k * (width - s + 1) and (s == k) == (s == width))
    if k < 3:
        return "brief"
    # One-based first voice. Three preceding 80 ms frames are needed
    # to measure a prefix. The lack of one is not proof of clipping.
    return "early" if x <= 3 else "prefix"


def compare_views(room, views, neutral_voice):
    """Return bounded 0/1 contributions for one observed interval."""
    _check(type(room) is str and room in ROOMS)
    _keys(views, PROFILES)
    rows = [_label(room, views[k]) for k in PROFILES]
    span = _span(neutral_voice)
    out = dict.fromkeys(FIELDS, 0)
    out["rows"] = out[span] = 1
    ready = [v for v in rows if v is not None]
    off = sum(b for _, b, _ in ready)
    out["complete"] = int(len(ready) == 3)
    out["any_off"] = int(off > 0)
    out["all_off"] = int(off == 3)
    out["all_named_off"] = int(sum(a and b for a, b, _ in ready) == 3)
    out["incompatible"] = int(off > 0 and any(c for _, _, c in ready))
    if span in ("early", "prefix"):
        out[span + "_off"] = out["any_off"]
    for pair, i, j in _PAIRS:
        left, right = rows[i], rows[j]
        if left is None or right is None:
            continue
        a, b, c = left
        x, y, z = right
        flags = (
            True,
            not a and x,
            a and not x,
            not b and y,
            b and not y,
            b and y,
            a and b and x and y,
            b and y and not a and x,
            b and y and a and not x,
            (b and z) or (c and y),
        )
        for key, value in zip(_FLAGS, flags, strict=True):
            out[pair + "_" + key] = int(value)
    return out
