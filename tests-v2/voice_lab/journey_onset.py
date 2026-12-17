"""FJ3. Retrospective geometry on authenticated FJ1 synthetic batches only.

Only score.analyze decides risk or success. A longer interval is arithmetic on
coordinates, without changing the waveform, rerunning ASR or crediting a rescue.
"""

from collections import Counter, defaultdict

from corpus import FRAME
from experiment import Invalid, require
import function_journey as fj
from hybrid_run import encode, sha
import journey_crops
import journey_delta
import journey_inputs
import journey_score
from journey_signal import COMMANDS

_KIND = {1: "primary", 4: "recovered", 5: "multi_rate"}
_BANDS = (
    (0, "zero"),
    (480, "to_30"),
    (1280, "to_80"),
    (2560, "to_160"),
    (3840, "to_240"),
)
_MISSING = "no_command"


def _band(samples):
    return next((name for upper, name in _BANDS if samples <= upper), "over_240")


def _geometry(case, cfg, pub, interval):
    status = interval["status"]
    require(status in ("unique", "ambiguous", "absent", "unaligned"), "fj_onset_status")
    if status != "unique":
        return dict(status=status, loss="unknown", onset="unknown", tail="unknown")
    begin, end = interval["begin"], interval["end"]
    delay = FRAME if cfg["scene"] == "delayed" and pub["room"] == "living" else 0
    left, right = case["onset"] + delay, case["end"] + delay
    head, tail = interval["leading_lost"], interval["trailing_lost"]
    require(
        0 <= begin < end <= case["samples"]
        and end - begin == pub["samples"]
        and head == min(right, begin) - min(left, begin)
        and tail == max(right, end) - max(left, end)
        and interval["complete"] == (head == tail == 0),
        "fj_onset_interval",
    )
    return dict(
        status=status,
        loss=("both" if tail else "onset") if head else ("tail" if tail else "none"),
        onset=_band(head),
        tail=_band(tail),
        begin=begin,
        end=end,
        left=left,
        right=right,
        leading_lost=head,
        trailing_lost=tail,
    )


def _delivery(root, case, row, signal):
    # Reopen against the same BA1 pin. Do not select a later, better match.
    events = row["events"]
    indices = [
        i
        for i, e in enumerate(events)
        if e["event"] == "publication" and e["body"]["kind"] in COMMANDS
    ]
    require(len(indices) == signal["command_n"], "fj_onset_count")
    if not indices:
        return dict.fromkeys(
            ("kind", "warning", "ambiguity", "status", "loss", "onset", "tail"),
            _MISSING,
        )
    i = indices[0]
    pub = events[i]["body"]
    interval = journey_crops.locate(root, case, row)[i]
    require(
        interval["complete"] == signal["coverage"]
        and bool(interval["leading_lost"]) == ("onset_lost" in signal["reasons"])
        and bool(interval["trailing_lost"]) == ("end_lost" in signal["reasons"])
        and pub["leading_speech_cut"] == ("leading_speech_cut" in signal["reasons"])
        and pub["ambiguous"] == signal["ambiguous"]
        and (pub["kind"] != 1) == signal["alternate"],
        "fj_onset_binding",
    )
    return dict(
        kind=_KIND[pub["kind"]],
        warning="true" if pub["leading_speech_cut"] else "false",
        ambiguity="true" if pub["ambiguous"] else "false",
        pcm_sha256=pub["pcm_sha256"],
        samples=pub["samples"],
        room=pub["room"],
        **_geometry(case, row["case"], pub, interval),
    )


def _wave(root, row, item):
    c, a, w = item["case"], item["signal"], item["effects"]
    read = a["primary_read"]
    return dict(
        id=c["id"],
        sha256=c["sha256"],
        condition=row["case"],
        goal=c["goal"],
        control=c["control"],
        profile=c["profile"],
        bits=item["bits"],
        first=item["first"],
        reads=read is not None,
        empty=bool(read and read["empty"]),
        initial_name=bool(read and read["initial_name"]),
        multiple=a["command_n"] > 1,
        noncommand_only="noncommand_only" in a["reasons"],
        unverified_attempt="unverified_attempt" in item["flags"],
        transition=w["transition"],
        alternate=a["alternate"],
        **_delivery(root, c, row, a),
    )


def _prior(unique, k):
    # A disjoint delivery may have started after the entire target. Merely
    # subtracting k frames from the *capped* leading_lost would overcredit it.
    extend = k * FRAME
    regained = [
        v
        for v in unique
        if v["leading_lost"] and max(0, v["begin"] - extend) <= v["left"]
    ]
    new = sum(v["trailing_lost"] == 0 for v in regained)
    return dict(
        within_track=sum(v["begin"] >= extend for v in unique),
        onset_regained=len(regained),
        still_onset_lost=sum(v["leading_lost"] > 0 for v in unique) - len(regained),
        coverage=sum(v["bits"]["coverage"] for v in unique) + new,
        new_coverage=new,
    )


def _cell(items):
    unique = [v for v in items if v["status"] == "unique"]
    bits = {b: sum(v["bits"][b] for v in items) for b in journey_delta.BITS}
    counts = {
        k: sum(v[k] for v in items)
        for k in (
            "reads",
            "empty",
            "initial_name",
            "multiple",
            "noncommand_only",
            "unverified_attempt",
            "transition",
            "alternate",
        )
    }
    return dict(
        n=len(items),
        bits=bits,
        **counts,
        unique=len(unique),
        controls=sum(v["control"] is not None for v in items),
        requests=sum(v["goal"] is not None for v in items),
        no_command=len(items) - bits["command"],
        no_attempt=len(items) - bits["attempted"],
        without_read=len(items) - counts["reads"],
        onset_lost=sum(v["leading_lost"] > 0 for v in unique),
        tail_lost=sum(v["trailing_lost"] > 0 for v in unique),
        primary=sum(v["kind"] == "primary" for v in items),
        leading_speech_cut=sum(v["warning"] == "true" for v in items),
        ambiguous=bits["ambiguous"],
        risky_effect=sum(v["bits"]["risky"] and v["bits"]["effect"] for v in items),
        risky_attempt=sum(v["bits"]["risky"] and v["bits"]["attempted"] for v in items),
        first=dict(Counter(v["first"] for v in items)),
        kind=dict(Counter(v["kind"] for v in items)),
        prior={str(k): _prior(unique, k) for k in range(1, 5)},
    )


def _report(cases, records):
    bits = {key: v["bits"] for key, v in records.items()}
    original = journey_delta.compare(cases, bits, bits)
    waves = [records[k] for k in cases if k in records]
    groups = defaultdict(list)
    onset = []
    for v in waves:
        for key in (
            "loss",
            "status",
            "onset",
            "tail",
            "kind",
            "warning",
            "ambiguity",
            "goal",
            "control",
            "profile",
        ):
            if v[key] is not None:
                groups["by_" + key, v[key]].append(v)
        if v["loss"] in ("onset", "both"):
            onset.append(v)
            for key in ("kind", "warning", "ambiguity", "goal", "control", "profile"):
                if v[key] is not None:
                    groups["onset_by_" + key, v[key]].append(v)
    result = dict(
        total=_cell(waves),
        onset=_cell(onset),
        self_pair_sha256=original["digest"],
        digest=sha(encode(waves)),
    )
    for (group, label), items in groups.items():
        result.setdefault(group, {})[label] = _cell(items)
    return result


def series(root, cases, batches) -> dict:
    """Aggregate disjoint (rows, asr) batches, each authenticated by the caller.

    Binary, acquisition seals, order and population completeness remain the
    publisher's checks. Neither compare repetitions nor merge cohorts here.
    """
    try:
        require(type(cases) is dict and len(cases) == 1204, "fj_onset_cases")
        matrix, info = fj._matrix(list(cases.values()))
        require(
            matrix == cases and info["matrix_sha256"] == journey_inputs.MATRIX,
            "fj_onset_matrix",
        )
        require(
            type(batches) in (list, tuple) and 0 < len(batches) <= 13,
            "fj_onset_batches",
        )
        records = {}
        conditions, initials = set(), set()
        primary = True
        for rows, asr in batches:
            require(type(rows) is list and 0 < len(rows) <= 80, "fj_onset_rows")
            for row in rows:
                cfg = row["case"]
                case = cases[cfg["id"]]
                conditions.add(
                    (case["cohort"], cfg["scene"], cfg["model"], cfg["fault"])
                )
                initials.add(cfg["initial"])
                primary &= cfg["initial"] == case["initial"]
            require(
                len(conditions) == 1 and (primary or len(initials) == 1),
                "fj_onset_condition",
            )
            items = journey_score.analyze(root, cases, rows, asr)
            for row, item in zip(rows, items, strict=True):
                key = row["case"]["id"]
                require(
                    key not in records and item["case"] == cases[key], "fj_onset_key"
                )
                records[key] = _wave(root, row, item)
        # A valid acquisition can represent only a fraction of this cohort.
        # Neither a tally nor a matching digest alone establishes coverage.
        cohort = next(iter(conditions))[0]
        population = {key for key, c in cases.items() if c["cohort"] == cohort}
        require(records.keys() <= population, "fj_onset_cohort")
        result = _report(cases, records)
        result["population"] = dict(
            cohort=cohort,
            expected=len(population),
            observed=len(records),
            missing=len(population) - len(records),
            complete=records.keys() == population,
        )
        return result
    except (
        Invalid,
        LookupError,
        ValueError,
        TypeError,
        AttributeError,
        ArithmeticError,
        OSError,
        RuntimeError,
    ):
        raise Invalid("fj_onset_invalid") from None


def analyze(root, cases, rows, asr) -> dict:
    """Report one already verified batch, including all abstentions."""
    return series(root, cases, [(rows, asr)])
