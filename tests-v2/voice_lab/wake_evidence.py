"""FT96-X. Offline score ceilings for the FT85 and VD86 synthetic schedules.

Count one position per scheduled waveform/profile, including failed inputs.
The two orders must agree on native content and clip geometry within each
arm. FT85 allows only a start edit between arms. Use A for the common wake
evidence and compare first-clip coverage separately. A later clip cannot
repair the first. Eligibility here means an ordinary solo first clip.
Cut and tail remain independent observations, never permissions.

Crossings use inclusive binary32 thresholds on whole-wave trace maxima.
The two maxima need not be simultaneous. Each histogram starts with scores
at or above the current gate, then one band per descending lower gate, then
the remainder. The low bucket includes zero, which cannot distinguish an
unavailable secondary score from a measured zero. The secondary floor is a
recipe constant (runtime.rs SecondaryWake::update), not an observed field.

For each unpublished population, primary and secondary count a NEW crossing
on that channel only. either[i][j] is their union at primary i, secondary j.
An old hit on the other channel can coexist with this gain. The separate
neither grid restricts this to positions with no old crossing at all.
These frozen traces cannot predict feedback on future scores, VAD, history,
a publication, recognition or an effect. The secondary sweep is hypothetical.
"""

from collections import defaultdict
from pathlib import Path
import sys

from dual_phase_events import SECONDARY, native_score
import experiment as exp
from experiment import Invalid, require
import fresh_measure as fresh
from hybrid_run import encode, sha
import prefix_measure as prefix
import profile_stage as store
import voice_design_bank as bank
from voice_design_capture import BAD, THRESHOLD, TIMER_FIELDS
import voice_design_matrix as matrix

PRIMARY_GRID = (0.35, 0.30, 0.25, 0.20, 0.10, 0.05, 0.01)
SECONDARY_GRID = (0.50, 0.40, 0.30, 0.20, 0.10, 0.05)
GATES = (THRESHOLD, SECONDARY)
GRIDS = tuple(tuple(map(native_score, g)) for g in (PRIMARY_GRID, SECONDARY_GRID))
SIZES = {"ba1": 1204, "vd54": 240, "vd86": 1536}
CROSSINGS = ("neither", "primary_only", "secondary_only", "both")
COUNTERS = ("detected", "selected", "incomplete", "no_speech", "dropped", "guard")


def _ceilings(scores):
    changes = [
        [{i for i, pair in enumerate(scores) if t <= pair[k] < current} for t in grid]
        for k, (current, grid) in enumerate(zip(GATES, GRIDS, strict=True))
    ]
    primary, secondary = changes
    return dict(
        n=len(scores),
        primary=list(map(len, primary)),
        secondary=list(map(len, secondary)),
        either=[[len(a | b) for b in secondary] for a in primary],
    )


def _distribution(scores):
    def bins(k):
        edges = (GATES[k], *GRIDS[k])
        counts = [0] * (len(edges) + 1)
        for pair in scores:
            counts[sum(pair[k] < t for t in edges)] += 1
        return counts

    return dict(
        n=len(scores),
        primary=bins(0),
        secondary=bins(1),
        zero_primary=sum(p == 0 for p, _ in scores),
        zero_secondary=sum(s == 0 for _, s in scores),
    )


def _positions(events):
    # Indicators overlap. In particular guard counts blocked frames in Rust.
    return {k: sum(bool(e[k]) for e in events) for k in COUNTERS}


def _coverage(marks, event):
    c = event["clips"][0]
    return dict(
        full=c["start"] <= marks["onset"] and c["end"] >= marks["end"],
        late=c["start"] > marks["onset"],
        early_end=c["end"] < marks["end"],
        disjoint=c["end"] <= marks["onset"] or c["start"] >= marks["end"],
    )


def _cell(rows, paired):
    # None is an unavailable waveform. Empty clips on a valid waveform
    # belong to the unpublished denominator, including detector vetoes.
    valid = [row for row in rows if row is not None]
    events = [a for _, a, _ in valid]
    missed = [e for e in events if not e["clips"]]
    published = [e for e in events if e["clips"]]
    first = [e["clips"][0] for e in published]
    eligible = [c for c in first if c["kind"] == 1 and c["solo"]]
    buckets = {
        key: dict(no_detection=0, detected_no_clip=0, published=0) for key in CROSSINGS
    }
    scores, absent, neither, undetected = [], [], [], []
    for e in events:
        pair = native_score(e["peak"]), native_score(e["secondary"])
        crossing = int(pair[0] >= THRESHOLD) + 2 * int(pair[1] >= SECONDARY)
        scores.append(pair)
        if e["clips"]:
            phase = "published"
        else:
            phase = "detected_no_clip" if e["detected"] else "no_detection"
            absent.append(pair)
            if not crossing:
                neither.append(pair)
                if not e["detected"]:
                    undetected.append(pair)
        buckets[CROSSINGS[crossing]][phase] += 1

    def geometry(arm):
        spans = [_coverage(row[0], row[arm]) for row in valid if row[1]["clips"]]
        return {
            k: sum(s[k] for s in spans)
            for k in ("full", "late", "early_end", "disjoint")
        }

    return dict(
        scheduled=len(rows),
        unavailable=len(rows) - len(valid),
        readable=len(valid),
        published=len(first),
        unpublished=len(missed),
        detected_no_clip=sum(bool(e["detected"]) for e in missed),
        no_detection=sum(not e["detected"] for e in missed),
        crossings=buckets,
        positions=_positions(events),
        unpublished_positions=_positions(missed),
        totals={k: sum(e[k] for e in events) for k in COUNTERS},
        clips=sum(len(e["clips"]) for e in events),
        multiple=sum(len(e["clips"]) > 1 for e in events),
        first=dict(
            primary=sum(c["kind"] == 1 for c in first),
            secondary=sum(c["kind"] == 5 for c in first),
            primary_solo=len(eligible),
            ineligible=len(first) - len(eligible),
            cut=sum(c["leading_speech_cut"] for c in first),
            tail={
                k: sum(c["command_tail"] == k for c in first)
                for k in ("quiet", "continued", "unknown")
            },
            primary_solo_quiet_uncut=sum(
                not c["leading_speech_cut"] and c["command_tail"] == "quiet"
                for c in eligible
            ),
        ),
        coverage=dict(a=geometry(1), b=geometry(2))
        if paired
        else dict(original=geometry(1)),
        distribution=dict(
            readable=_distribution(scores), unpublished=_distribution(absent)
        ),
        ceilings=dict(
            unpublished=_ceilings(absent),
            neither=_ceilings(neither),
            neither_undetected=_ceilings(undetected),
        ),
    )


def _groups(case, profile):
    # Only metadata from a reconstructed grid. BA1 names its control classes
    # separately and shares VD54's F01-F12 request taxonomy.
    scope = "request" if case["request"] else "control"
    split, goal = case["split"], case["goal"]
    family = case.get("family") or (matrix._GOALS[goal][0] if goal else case["control"])
    yield "all"
    yield scope
    yield "cohort/" + case["cohort"]
    yield "family/" + family
    yield "split/" + split
    yield "profile/" + profile
    yield f"{split}/{scope}"
    yield f"{profile}/{scope}"
    yield f"{split}/{profile}/{scope}"
    if goal:
        yield "goal/" + goal
    if goal in ("f02", "f04"):
        target = "off" if goal == "f02" else "desk_off"
        kind = "literal" if case["cohort"] == "reference" else "variant"
        label = target + "_" + kind
        yield label
        yield f"{split}/{label}"
        yield f"{profile}/{label}"
        yield f"{split}/{profile}/{label}"


def _score(suite, slots, a, b=None):
    require(
        len(slots) == len(a) == SIZES[suite]
        and (b is None if suite == "vd86" else type(b) is list and len(b) == len(a)),
        "ft96x_size",
    )
    group = defaultdict(list)
    for i, (slot, left) in enumerate(zip(slots, a, strict=True)):
        case, pcm, marks = slot
        if suite == "ba1":
            profile = case["profile"]
        elif suite == "vd54":
            # FT85 drops even the marks for failed VD54 pairs. The sealed
            # VD54-D schedule still assigns near then far to every case.
            profile = bank.mixer.PROFILES[i % 2]
            require(marks is None or profile == marks["profile"], "ft96x_profile")
        else:
            profile = marks["profile"]
        right = b[i] if b is not None else None
        require(
            (left is None) == (pcm is None)
            and (b is None or (left is None) == (right is None)),
            "ft96x_missing",
        )
        row = None if left is None else (marks, left, right)
        for name in _groups(case, profile):
            group[name].append(row)
    return {name: _cell(values, b is not None) for name, values in group.items()}


def _orders(keys, pairs):
    result = {}
    for arm, (a, b) in pairs.items():
        require(
            all(
                keys[a][field] == keys[b][field]
                for field in ("capture_content_sha256", "asr_input_sha256")
            ),
            "ft96x_repeat",
        )
        result[arm] = {
            field: keys[a][field]
            for field in ("capture_content_sha256", "asr_input_sha256")
        }
    return result


def _read(root, suite, raw):
    index = store.record(raw, "ft96x_index")
    if suite == "vd86":
        inputs = index["inputs"]
        pins = [inputs["native"][k] for k in fresh.ORDERS]
        pins.append(inputs["adapter"])
        pins.extend(inputs["captures"][k] for k in fresh.ORDERS)
        grid, rows, receipt = fresh._read(root, pins)
        require(encode(receipt) == raw, "ft96x_receipt")
        proof = _orders(receipt["result"]["captures"], {"original": fresh.ORDERS})
        groups = _score(suite, [(c, x, m) for c, m, x in grid], rows)
    else:
        pins = [index["streams"][k] for k in prefix._paths(suite)]
        slots, runs, receipt = prefix._read(root, suite, pins)
        require(encode(receipt) == raw, "ft96x_receipt")
        proof = _orders(receipt["keys"], {"a": ("af", "ar"), "b": ("bf", "br")})
        groups = _score(suite, slots, runs["af"], runs["bf"])
    return groups, proof


def _run(root, suite, seal, verify):
    require(type(suite) is str and suite in SIZES, "ft96x_suite")
    bank._pin(seal)
    store.private(root, folder=True)
    origin = root / (fresh.OUT if suite == "vd86" else "ft85r-" + suite)
    streams = root / (fresh.FOLDER if suite == "vd86" else prefix.FOLDERS[suite])
    out = root / ("ft96-" + suite)
    if verify is not None:
        bank._pin(verify)
        output = bank._snapshot(out)
    else:
        require(not out.exists() and not out.is_symlink(), "ft96x_exists")

    def snapshot():
        return (
            bank._snapshot(origin),
            bank._snapshot(streams),
            {
                key: exp.digest(exp.LAB / (key + ".py"))
                for key in (
                    "wake_evidence",
                    "name_cover",
                    "rebind_reads",
                    "voice_design_matrix",
                    "voice_design_mix",
                )
            },
        )

    before = snapshot()
    require(before[0][1].keys() == {"summary.json"}, "ft96x_inventory")
    raw = store.locked(origin / "summary.json", seal)
    groups, proof = _read(root, suite, raw)
    body = encode(
        dict(
            schema="nexa-synthetic-ft96x-v1",
            suite=suite,
            seal=seal,
            source=before[2],
            score_precision="binary32",
            secondary_floor_from_recipe=True,
            synthetic_only=True,
            production_authorized_by_report=False,
            independent_validation=False,
            physical_actions_measured=False,
            functional_success_measured=False,
            threshold_changes_executed=False,
            binary_identity_verified=False,
            repeats_match=True if groups["all"]["readable"] else None,
            orders=proof,
            ignored_for_content=list(TIMER_FIELDS),
            primary_threshold=THRESHOLD,
            secondary_threshold=SECONDARY,
            lower_primary=PRIMARY_GRID,
            lower_secondary=SECONDARY_GRID,
            groups=groups,
        )
    )
    require(0 < len(body) <= store.LIMIT and before == snapshot(), "ft96x_drift")
    pin = sha(body)
    if verify is None:
        store.store_new(root, out, {"summary.json": body})
        output = bank._snapshot(out)
    require(
        (verify is None or pin == verify)
        and output[1].keys() == {"summary.json"}
        and store.locked(out / "summary.json", pin) == body
        and output == bank._snapshot(out)
        and before == snapshot(),
        "ft96x_verify",
    )
    return pin


def evaluate(root: Path, suite: str, seal: str, verify=None):
    try:
        return _run(root, suite, seal, verify)
    except (*BAD, RuntimeError):
        raise Invalid("ft96x_input") from None


def main(argv=None):
    p = exp.Parser(description=__doc__, allow_abbrev=False)
    p.add_argument("root", type=Path)
    p.add_argument("suite", choices=tuple(SIZES))
    p.add_argument("--seal", required=True, action="append")
    p.add_argument("--verify", action="append", default=[])
    a = p.parse_args(argv)
    try:
        require(len(a.seal) == 1 and len(a.verify) <= 1, "ft96x_args")
        print(evaluate(a.root, a.suite, a.seal[0], *a.verify))
    except (Invalid, OSError) as e:
        drift = (
            "ft85m_aa_",
            "ft85m_bb_",
            "ft85r_duplicate",
            "vd86m_drift",
            "ft96x_repeat",
        )
        message = (
            "order divergence"
            if isinstance(e, Invalid) and str(e).startswith(drift)
            else "invalid"
        )
        print("FT96-X " + message, file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
