"""AC994. Count observed GP789 publications on synthetic BA1 waves.

The caller checks the inventory, event traces, PCM identity and VAD alignment,
including the binding of each observation to its publication in delivery order.
Lengths alone cannot distinguish two observations of equal duration.
Coverage uses the recorded start (first match), even when location is uncertain.
Only measured intervals contribute frame counts or hypothetical exclusions.
Digital silence is independent of both the VAD and interval uniqueness.
"""

from corpus import FRAME, HZ
from experiment import Invalid, require
import function_journey as fj

_FIELDS = ("voice", "middle", "background")
_FLAGS = ("partial", "ambiguous", "silent")
_ROUTES = {"all": None, "primary": 1, "multirate": 5}
_RULES = ("no_voice", "all_background")
_FOCUS = ("f02", "f04")
_GROUPS = ("all", "requests", *_FOCUS, "controls")


def _groups(key, case):
    require(
        type(key) is str
        and type(case) is dict
        and case.get("id") == key
        and all(type(case.get(k)) is bool for k in ("named", "request"))
        and all(type(case.get(k)) is int for k in ("onset", "end", "samples"))
        and 0 <= case["onset"] < case["end"] <= case["samples"]
        and case["samples"] % FRAME == 0,
        "ac994_case",
    )
    try:
        tags = fj._annotation(case)
    except (KeyError, TypeError, ValueError):
        raise Invalid("ac994_case") from None
    require(
        all(k in case and case[k] == v for k, v in tags.items())
        and case["request"] == (tags["cohort"] != "control")
        and (not case["request"] or case["named"]),
        "ac994_annotation",
    )
    if not case["request"]:
        return ("all", "controls")
    # F02 and F04 are subsets. Every other FJ1 request still enters the veto.
    goal = tags["goal"]
    return ("all", "requests", goal) if goal in _FOCUS else ("all", "requests")


def _clip(case, clip, obs):
    require(
        type(clip) is dict
        and all(type(clip.get(k)) is int for k in ("start", "end", "kind"))
        and 0 <= clip["start"] < clip["end"] <= case["samples"]
        and clip["start"] % FRAME == 0
        and clip["kind"] in (1, 5)
        and type(clip.get("leading_speech_cut")) is bool,
        "ac994_clip",
    )
    frames, rest = divmod(clip["end"] - clip["start"], FRAME)
    require(
        type(obs) is dict
        and obs.keys() == {*_FLAGS, *_FIELDS}
        and all(type(obs[k]) is bool for k in _FLAGS)
        and obs["partial"] == bool(rest),
        "ac994_observation",
    )
    counts = tuple(obs[k] for k in _FIELDS)
    unknown = obs["partial"] or obs["ambiguous"]
    if unknown:
        require(all(x is None for x in counts), "ac994_unknown")
    else:
        require(
            all(type(x) is int and x >= 0 for x in counts) and sum(counts) == frames,
            "ac994_frames",
        )
    overlaps = clip["start"] < case["end"] and case["onset"] < clip["end"]
    onset = overlaps and clip["start"] <= case["onset"] + HZ // 10
    end = overlaps and clip["end"] >= case["end"]
    cut = clip["leading_speech_cut"]
    return dict(
        obs,
        kind=clip["kind"],
        unknown=unknown,
        onset=onset,
        end=end,
        cut=cut,
        full=onset and end and not cut,
        no_voice=obs["voice"] == 0,
        all_background=obs["background"] == frames,
    )


def _counts(clips):
    measured = [c for c in clips if not c["unknown"]]
    frames = {k: sum(c[k] for c in measured) for k in _FIELDS}
    flags = (*_FLAGS, "unknown", "onset", "end", "cut", "full", *_RULES)
    return dict(
        n=len(clips),
        measured=len(measured),
        frames=sum(frames.values()),
        **frames,
        **{k: sum(c[k] for c in clips) for k in flags},
        **{
            "full_" + k: sum(c["full"] and c[k] for c in clips)
            for k in ("unknown", "silent", *_RULES)
        },
    )


def _routes(clips):
    return {
        role: _counts([c for c in clips if kind is None or c["kind"] == kind])
        for role, kind in _ROUTES.items()
    }


def _panel(rows):
    first = [cs[0] for cs in rows if cs]
    later = [clip for cs in rows for clip in cs[1:]]
    return dict(
        n=len(rows),
        absent=len(rows) - len(first),
        published=len(first),
        multiple=sum(len(cs) > 1 for cs in rows),
        publications=_routes(first + later),
        first=_routes(first),
        later=_routes(later),
    )


def _summary(rows):
    return {g: _panel([cs for groups, cs in rows if g in groups]) for g in _GROUPS}


def report(cases: dict, events: dict, observations: dict) -> dict:
    """Count waves per split and overall for one arm, with clips by ordinal and route.

    The first publication alone tests each exclusion. A partial or ambiguous
    first clip stays unknown even if a later one is measurable. Losing a fully
    covered request blocks that rule. Removing no controls is reported separately.
    removed_controls counts excluded first clips, regardless of later deliveries.
    blocked is only the observed loss veto. It gives no approval, including when
    no fully covered requests were measurable. Prior vetoes remain with the caller.
    """
    require(
        type(cases) is type(events) is type(observations) is dict
        and cases
        and list(cases) == list(events) == list(observations),
        "ac994_inventory",
    )
    splits = {s: [] for s in fj.SPLITS}
    for key, case in cases.items():
        groups = _groups(key, case)
        event, obs = events[key], observations[key]
        require(
            type(event) is dict
            and event.get("id") == key
            and type(event.get("clips")) is list
            and type(obs) is tuple
            and len(obs) == len(event["clips"]),
            "ac994_binding",
        )
        clips = [_clip(case, c, o) for c, o in zip(event["clips"], obs, strict=True)]
        splits[case["split"]].append((groups, clips))
    total = _summary([row for part in splits.values() for row in part])
    first = total["requests"]["first"]["all"]
    measured = first["full"] - first["full_unknown"]
    veto = {}
    for rule in _RULES:
        lost = first["full_" + rule]
        removed = total["controls"]["first"]["all"][rule]
        veto[rule] = dict(
            lost_full_requests=lost,
            measured_full_requests=measured,
            unknown_full_requests=first["full_unknown"],
            no_measured_full_requests=measured == 0,
            removed_controls=removed,
            blocked=lost > 0,
            no_observed_gain=removed == 0,
        )
    return dict(
        by_split={s: _summary(rows) for s, rows in splits.items()},
        total=total,
        veto=veto,
    )
