"""EA4. Isolate transcription errors in the sealed synthetic EA3 recordings."""

from collections import Counter, defaultdict
from pathlib import Path
import re

import boundary_proof as proof
import endpoint_report as ep
import experiment as exp
from boundary_audit import read
from bridge_admission_score import REASONS as ADMISSION_REASONS
from experiment import require
from fresh_bank import publish
from hybrid_run import encode, sha

# This is retrospective analysis of one reserve, not a generic speech adapter.
SOURCE = "fc8b81c510d6035610fe6ad437116df9f82a70f7"
READER = (
    "ea13-rc38ea13r3-ea3",
    "e196c28ccb7e20b531ea1202ba7c981b0ebb99e2954cd749e1d7d1565cd70593",
    SOURCE,
)
HOUSE = (
    "rc38ea13n3a",
    "fa7d3eb60f336bbcf62fb536638ca8fb13a96e3ad88d5de0a6f4da6e7e897a09",
    SOURCE,
)
NATIVE = ("cur", "h90")
COLUMNS = ("o", "t", "v", "tv")
ARMS = tuple(f"{d}-{c}" for d in NATIVE for c in COLUMNS)
REPORT_MAX = 2**20

# Closed TURN codes from BA1 plus the current local and household routes.
# Never emit an unchecked reason, even when the mock transcript is synthetic.
REASONS = ADMISSION_REASONS | set(
    """
    ambiguous_wake local_light_courtesy recovered_room unparsed_part
    intercom_part routine_control_part too_many_parts compound_disabled
    deferred_part conflicting_parts compound_security_refusal
    duplicate_effect_collapsed overlapping_device_effects unverified_device_effects
    home_unavailable new_routine ring_stop clock_alarm other_person second_clause
    clock_time duration no_time
    """.split()
)


def render(case, clip, row, column):
    """Keep both interval boundaries. Never fill in absent audio or a missing vote."""
    require(column in COLUMNS and row["id"] == case["id"], "text_column")
    whole = clip["start"] <= case["onset"] and clip["end"] >= case["end"]
    vote = (
        whole and clip["kind"] == 5 and bool(clip["shadow"].strip()) and "v" in column
    )
    words = whole and "t" in column
    shadow = case["text"] if vote else clip["shadow"]
    readings = row["reads"]
    if words:
        readings = [dict(r, text=case["text"]) for r in readings]
    return (
        dict(clip, shadow=shadow),
        dict(row, shadow=shadow, reads=readings),
        (whole, words, vote),
    )


def column_data(cases, events, rows, column):
    capture, lines, counts = {}, [], Counter()
    for (key, case), event in zip(cases.items(), events, strict=True):
        require(key == event["id"] == case["id"], "text_order")
        clips = []
        for i, clip in enumerate(event["clips"]):
            row = rows[key, i]
            ep.inputs._read(event, i, row)
            bound, adapted, (whole, words, vote) = render(case, clip, row, column)
            clips.append(bound)
            lines.append(encode(adapted))
            counts.update(
                publications=1, whole=int(whole), turbo=int(words), verifier=int(vote)
            )
        capture[key] = dict(event, clips=clips)
    require(len(lines) == len(rows) > 0, "text_bindings")
    return capture, b"".join(lines), dict(counts)


def matrix(cases, events, originals):
    for detector in NATIVE:
        group = "b-" + detector
        keys = [
            (event["id"], i)
            for event in events[group]
            for i in range(len(event["clips"]))
        ]
        rows = ep._slots(originals[group], keys)
        for col in COLUMNS:
            mapped, data, costs = column_data(cases, events[group], rows, col)
            require(col != "o" or data == originals[group], "text_original")
            yield f"{detector}-{col}", mapped, keys, data, costs


def inventory(out, *, sealed=True):
    expected = {arm + ".jsonl" for arm in ARMS}
    if sealed:
        expected.add("report.json")
    require(
        out.is_dir()
        and not out.is_symlink()
        and {p.name for p in out.iterdir()} == expected,
        "text_inventory",
    )


def check_columns(out, columns):
    for arm, (_, _, data) in columns.items():
        require(read(out / (arm + ".jsonl"), proof.MAX) == data, "text_modified")


def checked_file(path, data, create):
    require(0 < len(data) <= proof.MAX, "text_size")
    if create:
        publish(path, data)
    require(read(path, proof.MAX) == data, "text_modified")
    return sha(data)


def source():
    src = ep._source()
    src["bridge"]["bridge_admission_score.py"] = exp.digest(
        exp.LAB / "bridge_admission_score.py"
    )
    return dict(
        src,
        text_module=exp.digest(Path(__file__)),
        protocol=exp.digest(exp.LAB / "ENDPOINT_TEXT.md"),
    )


def select(root, out, seal=None):
    require(
        root == exp.outside(root)
        and root.is_dir()
        and out.parent == root
        and out == exp.outside(out)
        and not out.is_symlink()
        and re.fullmatch(r"ea4-[a-z0-9-]{1,48}", out.name),
        "text_path",
    )
    new = seal is None
    if not new:
        inventory(out)
        require(sha(read(out / "report.json", REPORT_MAX)) == seal, "text_digest")
    else:
        require(not out.exists(), "text_exists")
    src = source()
    cases, events, raw, _, meta = ep._inputs(root, "ea3", READER, HOUSE)
    # Bind all eight columns in memory before creating any output.
    files, counts, columns = {}, {}, {}
    for key, mapped, slots, data, totals in matrix(cases, events, raw):
        require(0 < len(data) <= proof.MAX, "text_size")
        files[key] = sha(data)
        counts[key] = totals
        columns[key] = mapped, slots, data
    require(tuple(columns) == ARMS, "text_columns")
    report = dict(
        schema="nexa-ea4-words-v1",
        synthetic_only=True,
        production_authorized_by_report=False,
        counterfactual_only=True,
        source=src,
        files=files,
        substitutions=counts,
        ea3=meta["report"],
        original_receipts=HOUSE[1],
    )
    payload = encode(report)
    require(0 < len(payload) <= min(proof.MAX, REPORT_MAX), "text_size")
    if new:
        require(source() == src, "text_drift")
        out.mkdir(mode=0o700)
        # Preserve partial output on I/O failure. Publish the seal last.
        for arm, (_, _, data) in columns.items():
            publish(out / (arm + ".jsonl"), data)
    check_columns(out, columns)
    require(source() == src, "text_drift")
    inventory(out, sealed=not new)
    digest = checked_file(out / "report.json", payload, new)
    inventory(out)
    require(new or digest == seal, "text_check")
    return cases, columns, report, digest


def _decision_key(row, hit):
    # TURN.reason already reflects later vetoes. The earlier gate can match
    # even when the turn is rejected for continued speech or busy recovery.
    reason, gate, admitted = row["reason"], row["multi_rate_gate"], row["admitted"]
    require(
        (reason is None or type(reason) is str)
        and (gate is None or type(gate) is str and gate in ep.inputs.GATES)
        and type(admitted) is bool
        and (not hit or admitted),
        "text_decision",
    )
    if not reason or not reason.strip():
        reason = None
    elif reason not in REASONS:
        reason = "other"
    return reason, gate, admitted, hit


def tally(cases, result, receipts):
    """Each first publication contributes at most one cell, even after a retry."""
    groups, phrases = defaultdict(Counter), {}
    for k, case in cases.items():
        if not case["request"]:
            continue
        item = str(case["item"])
        counts = phrases.setdefault(item, Counter())
        flags = result["cases"][k]["flags"]
        counts.update(n=1, **{flag: 1 for flag in flags})
        hit = "first_full_hit" in flags
        require(not hit or "first_full" in flags, "text_decision")
        if "first_full" in flags:
            groups[_decision_key(receipts[k, 0], hit)][item] += 1

    cells = []
    for key in sorted(groups, key=encode):
        reason, gate, admitted, hit = key
        cells.append(
            dict(
                reason=reason,
                multi_rate_gate=gate,
                admitted=admitted,
                first_full_hit=hit,
                n=groups[key].total(),
                items=dict(groups[key]),
            )
        )
    n = sum(c["n"] for c in cells)
    hits = sum(c["n"] for c in cells if c["first_full_hit"])
    rejected = sum(c["n"] for c in cells if not c["admitted"])
    require(
        n == result["requests"]["first_full"]
        and hits == result["requests"]["first_full_hit"],
        "text_denominator",
    )
    return dict(
        first_full_decisions=dict(
            n=n,
            rejected=rejected,
            admitted_without_hit=n - rejected - hits,
            hits=hits,
            cells=cells,
        ),
        items={k: dict(v) for k, v in phrases.items()},
    )


def assess(cases, columns, bodies):
    outcomes = {}
    for mode, suggestion in proof.MODES.items():
        base, summary = {}, {}
        for arm, (mapped, slots, data) in columns.items():
            detector, variant = arm.split("-")
            bound = ep._slots(data, slots)
            receipts = ep._slots(bodies[f"{arm}-{mode}.jsonl"], slots)
            proof.bind_receipts(data, receipts.values(), suggestion)
            result = ep._decision("ea3", cases, mapped, bound, receipts, suggestion)
            if variant == "o":
                base[detector] = result["cases"]
            changes = ep._changes(cases, base[detector], result["cases"], True)
            for values in changes.values():
                for flag, breakdown in values.items():
                    if flag != "n":
                        breakdown.pop("gained_ids")
                        breakdown.pop("lost_ids")
            summary[arm] = dict(
                requests=result["requests"],
                controls=result["controls"],
                risks={k: len(v) for k, v in result["ea3_risks"].items()},
                vs_original=changes,
                **tally(cases, result, receipts),
            )
        outcomes[mode] = summary
    return outcomes


def score(root, out, seal, house, digest, verify):
    require(
        root == exp.outside(root)
        and root.is_dir()
        and isinstance(seal, str)
        and re.fullmatch(ep.ep.DIGEST, seal)
        and re.fullmatch(r"rc39eg[a-z0-9-]{1,40}", house)
        and re.fullmatch(ep.ep.DIGEST, digest)
        and (root / house).resolve() == root / house,
        "text_house",
    )
    target = root / (house + ".json")
    require(
        not target.is_symlink()
        and (
            (verify is None and not target.exists())
            or (verify is not None and sha(read(target, proof.MAX)) == verify)
        ),
        "text_target",
    )
    cases, columns, src, pin = select(root, out, seal)
    bodies = proof.receipt_files(
        root / house, columns, digest, src["source"]["git"], pin
    )
    results = assess(cases, columns, bodies)
    data = encode(
        dict(
            schema="nexa-ea4-decisions-v2",
            synthetic_only=True,
            production_authorized_by_report=False,
            counterfactual_only=True,
            source=src["source"],
            reads_sha256=pin,
            receipts_sha256=digest,
            decisions=results,
        )
    )
    require(
        source() == src["source"] and sha(read(out / "report.json", REPORT_MAX)) == pin,
        "text_drift",
    )
    check_columns(out, columns)
    inventory(out)
    return checked_file(target, data, verify is None)


def main(argv=None):
    p = exp.Parser(description=__doc__, allow_abbrev=False)
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--seal")
    p.add_argument("--house", nargs=2)
    p.add_argument("--verify")
    try:
        a = p.parse_args(argv)
        if a.house:
            require(a.seal and re.fullmatch(ep.ep.DIGEST, a.seal), "text_seal")
            pin = score(a.root, a.out, a.seal, *a.house, a.verify)
        else:
            require(a.verify is None, "text_verify")
            pin = select(a.root, a.out, a.seal)[-1]
        print(pin)
        return 0
    except Exception:
        print("EA4 rejected")
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
