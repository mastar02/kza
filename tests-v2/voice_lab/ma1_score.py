"""MA1. Score the same 640 synthetic waves per TR1 condition, never pool repeats.

cases[id].true and .extra list the true TR1 and MA1 indicators respectively.
Missing indicators are false. Word errors are null only for no publication.
All speech metrics concern reading zero of publication zero. A full observation
requires that same publication to cover the reference, never a later substitute.
first_destination matches a nonempty ordered sequence of POST targets, including
its length. wrong_destination flags any publication whose nonempty sequence
differs. Repeating the same target can violate cardinality without involving
a second device. TR1 counts duplicates separately.
"""

import re
from collections import Counter

import endpoint_reserve_score as ea
import measure
import speaker_score as ks2
import transition_diff as diff
import transition_score as tr
from experiment import Invalid, require
from hybrid_run import encode, sha

PROFILES = ("normal", "far", "brisk", "pause")
FIRST = (
    "secondary",
    "initial_nexa",
    "name_added",
    "exact",
    "destination",
    "expected_state",
    "reply_text",
    "audible",
)
ANY = ("reply_text", "audible", "wrong_destination")
EXTRA = {"detected", *ANY, *("first_" + f for f in FIRST)}
ERRORS = (
    Invalid,
    ValueError,
    KeyError,
    IndexError,
    TypeError,
    AttributeError,
    OverflowError,
    RecursionError,
    OSError,
)


def _groups(grid):
    """Include the matched control with every request, even for query pairs."""
    require(len(grid) == 640, "ma1_size")
    groups = {}
    for key, row in grid.items():
        pair, voice = row["pair"], row["voice_index"]
        section = (
            "off_literal"
            if pair == 0
            else "pairs_1_15"
            if pair <= 15
            else "plural_16_19"
        )
        for name in (
            "all",
            section,
            f"voice_{voice}",
            "voices_0_1" if voice < 2 else "voices_2_3",
            "profile_" + row["profile"],
        ):
            groups.setdefault(name, set()).add(key)
        if pair in (11, 12):
            groups.setdefault("queries", set()).add(key)
    sizes = dict(
        all=320,
        off_literal=16,
        pairs_1_15=240,
        plural_16_19=64,
        queries=32,
        voices_0_1=160,
        voices_2_3=160,
    )
    sizes.update({f"voice_{v}": 80 for v in range(4)})
    sizes.update({"profile_" + p: 80 for p in PROFILES})
    diff._keys(groups, sizes)
    for name, n in sizes.items():
        keys = groups[name]
        require(
            len(keys) == 2 * n and sum(grid[k]["request"] for k in keys) == n,
            "ma1_balance",
        )
    return groups


def _pack(row, case, event, reads, receipts):
    diff._keys(row, diff.FIELDS | {"flags"})
    key = case["id"]
    errors = None
    extra = dict(detected=bool(event["detected"]))
    plan = measure.expected_posts(case["expected"])
    for i, clip in enumerate(event["clips"]):
        r = receipts[key, i]
        text = bool(r["reply"].strip())
        audible = text and r["playback"] == "completed"
        dest = bool(r["posts"]) and measure.matches_plan(
            plan, r["posts"], destination=True
        )
        if text:
            extra["reply_text"] = True
        if audible:
            extra["audible"] = True
        if r["posts"] and not dest:
            extra["wrong_destination"] = True
        if i == 0:
            hyp = measure.words(reads[key, i]["reads"][0]["text"])
            errors = measure.edits(measure.words(case["text"]), hyp)
            name = hyp[:1] == ["nexa"]
            changes = r["transition"]
            extra.update(
                first_secondary=clip["kind"] == 5,
                first_initial_nexa=name,
                first_name_added=name and not case["named"],
                first_exact=errors == 0,
                first_destination=dest,
                first_expected_state=changes["after"]
                == tr._target(changes["before"], case["expected"]),
                first_reply_text=text,
                first_audible=audible,
            )
    return dict(
        true=sorted(k for k in diff.FIELDS if row[k]),
        flags=row["flags"],
        extra=sorted(k for k in extra if extra[k]),
        word_errors=errors,
    )


def _unpack(row, case):
    diff._keys(row, ("true", "flags", "extra", "word_errors"))
    for name, known in (("true", diff.FIELDS), ("extra", EXTRA), ("flags", tr.RISKS)):
        cols = row[name]
        require(
            type(cols) is list
            and cols == sorted(set(cols))
            and set(cols) <= set(known),
            "ma1_indicators",
        )
    values, extra, errors = set(row["true"]), set(row["extra"]), row["word_errors"]
    if "published" not in values:
        require(
            errors is None
            and not row["flags"]
            and extra <= {"detected"}
            and values <= {"request", "action", "needs_change"},
            "ma1_omission",
        )
    else:
        require(
            "detected" in extra
            and type(errors) is int
            and errors >= 0
            and ("first_exact" in extra) == (errors == 0)
            and (errors != 0 or ("first_initial_nexa" in extra) == case["named"])
            and ("first_name_added" in extra)
            == ("first_initial_nexa" in extra and not case["named"]),
            "ma1_metrics",
        )
        _validate_extra(values, extra, row["flags"], case["action"])
    return dict({k: k in values for k in diff.FIELDS}, flags=row["flags"])


def _validate_extra(values, extra, flags, action):
    multiple = "multiple_publications" in values
    for field in ("reply_text", "audible"):
        first, any_clip = "first_" + field in extra, field in extra
        require(
            (not first or any_clip) and (multiple or first == any_clip), "ma1_replies"
        )
    require(
        ("first_audible" not in extra or "first_reply_text" in extra)
        and ("audible" not in extra or "reply_text" in extra),
        "ma1_audio",
    )

    matched = "first_destination" in extra
    wrong = "wrong_destination" in extra
    require(
        (not matched or action and "first_post" in values)
        and ("first_exact_posts" not in values or matched)
        and ("first_post" not in values or matched or wrong)
        and ("post" not in values or action or wrong)
        and (
            not wrong
            or "post" in values
            and "wrong_plan" in flags
            and (multiple or not matched)
        ),
        "ma1_destinations",
    )
    # If the desired state was already present, any change is a mismatch.
    expected = "first_expected_state" in extra
    changed = "first_changed" in values
    if "needs_change" in values:
        require(not expected or changed, "ma1_state")
    else:
        require(expected != changed, "ma1_state")
    require("first_hit" not in values or expected, "ma1_state")


def _metrics(keys, packed, words):
    # Include omissions in n and reference_words_all. A clipped first is
    # charged as a miss only in the first_full view.
    flags = Counter()
    any_counts = Counter()
    for k in keys:
        flags.update(packed[k]["flags"])
        any_counts.update(packed[k]["true"])
        any_counts.update(packed[k]["extra"])

    def first(filter_key):
        counts = Counter()
        rows = []
        for k in keys:
            row = packed[k]
            present = filter_key in row["true"]
            if present:
                counts.update(row["true"])
                counts.update(row["extra"])
            rows.append(
                dict(
                    reference_words=words[k],
                    clips=[dict(word_errors=row["word_errors"])] if present else [],
                )
            )
        return dict(
            asr=ea._asr(rows),
            **{k: counts["first_" + k] for k in (*FIRST, *tr.OBSERVED, *tr.OUTCOMES)},
        )

    return dict(
        n=len(keys),
        first=first("published"),
        first_full=first("first_full"),
        any={
            k: any_counts[k]
            for k in (
                "detected",
                "published",
                "multiple_publications",
                "duplicate",
                "needs_change",
                *tr.OBSERVED,
                *ANY,
            )
        },
        risks=dict(flags),
    )


def _strata(grid, packed, groups):
    words = {k: len(measure.words(c["text"])) for k, c in grid.items()}
    requests = {k for k, c in grid.items() if c["request"]}
    return {
        label: dict(
            requests=_metrics(keys & requests, packed, words),
            controls=_metrics(keys - requests, packed, words),
        )
        for label, keys in groups.items()
    }


def summarize(manifest, capture, reads, receipts, *, initial, profile):
    """Score one complete MA1 condition. The caller binds raw sealed receipts."""
    import ma1_reserve

    try:
        require(ma1_reserve.validate_grid(manifest) is None, "ma1_inventory")
        groups = _groups(manifest)
        before, projected = tr._project(receipts, initial, profile)
        canonical = ks2._validate_evidence(manifest, capture, reads, projected, profile)
        cases, details = tr._waves(
            manifest, capture, reads, receipts, (before, projected, canonical)
        )
        result = tr._report(manifest, cases, details, initial, profile)
        packed = {
            k: _pack(row, manifest[k], capture[k], reads, receipts)
            for k, row in cases.items()
        }
        # KS2 has already required capture order for both tables. Sorting
        # the actual (ID, numeric clip) keys here only canonicalizes the seal.
        ordered = sorted(reads)
        slots = [[k, i, reads[k, i]] for k, i in ordered]
        pin = receipts[ordered[0]]["input_sha256"] if ordered else None
        return dict(
            result,
            schema="ma1-score-v1",
            cases=packed,
            manifest_sha256=sha(encode(manifest)),
            evidence_sha256=sha(encode([capture, slots, pin])),
            groups=_strata(manifest, packed, groups),
        )
    except ERRORS:
        raise ValueError("invalid_ma1_evidence") from None


def _expand(report, grid, groups, seals, arm):
    result = report.copy()
    for name, index in (("manifest_sha256", "manifest"), ("evidence_sha256", arm)):
        digest = result.pop(name)
        require(
            re.fullmatch("[0-9a-f]{64}", digest)
            and seals.setdefault(index, digest) == digest,
            "ma1_drift",
        )
    packed = result["cases"]
    diff._keys(packed, grid)
    result["cases"] = {k: _unpack(row, grid[k]) for k, row in packed.items()}
    require(
        encode(result.pop("groups")) == encode(_strata(grid, packed, groups)),
        "ma1_groups",
    )
    return result


def _counts(changes, keys, names):
    return {
        field: {kind: len(keys.intersection(data[kind])) for kind in names}
        for field, data in changes.items()
    }


def _observations(keys, left, right):
    """Differences in coverage, words, destination or state are not successes."""
    result = {}
    for field in (
        "published",
        "first_full",
        "first_exact",
        "first_initial_nexa",
        "first_name_added",
        "first_destination",
        "first_expected_state",
        "first_reply_text",
        "first_audible",
    ):
        lookup = "true" if field in diff.FIELDS else "extra"
        a, b = (
            {k for k in keys if field in report["cases"][k][lookup]}
            for report in (left, right)
        )
        if a != b:
            result[field] = dict(gained=sorted(b - a), lost=sorted(a - b))
    return result


def _focus(cell, groups, requests, left, right):
    # TR1 retains sorted ID lists. Count the *same* IDs in each stratum.
    # A conversational response alone is observable, not an effect or a veto.
    for field in ANY:
        a, b = (
            {k for k, row in r["cases"].items() if field in row["extra"]}
            for r in (left, right)
        )
        if field == "wrong_destination":
            target = cell["risks"]  # Already vetoed by TR1 wrong_plan.
        else:
            target = cell["controls"]
            a, b = a - requests, b - requests
        if a or b:
            target[field] = dict(
                new=sorted(b - a), persistent=sorted(a & b), resolved=sorted(a - b)
            )
    cell["observations"] = {
        name: _observations(keys, left, right)
        for name, keys in (
            ("requests", requests),
            ("controls", groups["all"] - requests),
        )
    }
    status = ("new", "persistent", "resolved")
    for label, keys in groups.items():
        cell["focus"][label].update(
            requests=_counts(cell["requests"], keys & requests, ("gained", "lost")),
            controls=_counts(cell["controls"], keys - requests, status),
            risks=_counts(cell["risks"], keys, status),
            observations={
                role: _counts(events, keys, ("gained", "lost"))
                for role, events in cell["observations"].items()
            },
        )


def compare(reports):
    """Compare 24 candidate cells with their references and both capture arms."""
    import ma1_reserve

    try:
        rows = list(ma1_reserve.grid())
        grid = {row["id"]: row for row in rows}
        require(len(grid) == len(rows), "ma1_duplicate")
        groups = _groups(grid)
        requests = {k for k, c in grid.items() if c["request"]}
        design = diff._targets(
            grid, {n: g & requests for n, g in groups.items()}, requests
        )
        seals = {}
        expanded = {}
        diff._keys(reports, diff.VERSIONS)
        for version, arms in reports.items():
            expanded[version] = {}
            diff._keys(arms, diff.ARMS)
            for arm, states in arms.items():
                expanded[version][arm] = {
                    i: {
                        m: _expand(r, grid, groups, seals, arm)
                        for m, r in modes.items()
                    }
                    for i, modes in states.items()
                }
        result = diff._compare(expanded, design, "ma1")
        for axis in ("before_to_after", "cur_to_h90"):
            for fixed, contrast in result[axis].items():
                a, b = (
                    (reports[v][fixed] for v in diff.VERSIONS)
                    if axis == "before_to_after"
                    else (reports[fixed][arm] for arm in diff.ARMS)
                )
                for i, state in contrast["initials"].items():
                    for m, cell in state["modes"].items():
                        _focus(cell, groups, requests, a[i][m], b[i][m])
        result["candidate_rejected"] = any(
            c["rejected"] for c in result["before_to_after"].values()
        )
        return result
    except ERRORS:
        raise ValueError("invalid_ma1_comparison") from None
