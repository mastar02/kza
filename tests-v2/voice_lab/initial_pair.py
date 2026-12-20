"""FT56-M. Bind the two synthetic contrasts to the observed capture streams.

The launcher checks the same FT56-W binary before each run. The receipts
bind its declaration, not the execution itself. A is current, B enables
NEXA_LAB_FT56_W=1. The BA15 second pass reverses arm order only.
No scorer, recognizer, home adapter or real capture is invoked.
"""

from pathlib import Path
import re
import sys

import addressed_inputs as ba
import addressed_run as producer
import experiment as exp
from experiment import Invalid, require
from hybrid_run import encode, sha
import initial_coverage as coverage
import live_cache as cache
import profile_stage as stage
import voice_design_capture as capture
import voice_design_intervals as intervals

PINS = (
    "d52beaa4c0e23f8f4f2389533d00bfc47057679f4b888eaeeff5c1b0651f3073",
    "714f2ab090231ea252f535cc3f1b92b8910cf0ff8476516b0deb42fe4e98da47",
    "1d31e51d300a1840e5b11837e4bfbffd14e56c3894a4d183da544d876f96b583",
    "65ae579290f98187735b0b9b92a4e38b10c188dbbe33347d6998c19b73a90da9",
)
ORIGINAL = "10e76475442e81267274925fcc6d26cc2fafdca1a938c54a875555ae39122b2e"
REPLAY = (
    ba.REPLAY,
    "d34572bde6409f910d731030455588c00a03543d54c7c7b5aceeda2c82bb3bdb",
    *producer.PRODUCER,
)
SOURCE = "f6256d322fb82736944a8662e904a8e74d75b846"
BINARY = "b461210a3fd18131d9253f1d4b1e37e2292be4dfadf27497ce6b6c75f22a6524"
VD = ("a-forward", "b-forward", "b-reverse", "a-reverse")
BA = tuple(
    f"{order}-{ba.BANK}-{arm}"
    for order, arms in (
        ("forward", ("current", "extended")),
        ("reverse", ("extended", "current")),
    )
    for arm in arms
)


def _equal(a, b):
    require(
        [row["id"] for row in a if row] == [row["id"] for row in b if row]
        and len(a) == len(b)
        and all(
            x is y is None
            or x is not None
            and y is not None
            and coverage._key(x) == coverage._key(y)
            for x, y in zip(a, b, strict=True)
        ),
        "ft56_reference",
    )


def design(root, folder, seal):
    """seal is SHA256 of the four JSONL digests in order, one per line."""
    builds = f"a {SOURCE} {BINARY} -\nb {SOURCE} {BINARY} NEXA_LAB_FT56_W=1\n"
    stage.locked(folder / "builds", sha(builds.encode()))
    names = [name + ".jsonl" for name in VD]
    paths = [folder / name for name in names]
    args = root, *PINS
    # VD54-F identifies the historical revisions only. The new declaration is
    # bound separately. Reproduce the original, then compare canonical traces.
    original, (_, previous) = capture.acquire(
        *args, [root / "rc54vd54c1" / name for name in names]
    )
    require(
        sha(encode(original)) == ORIGINAL
        and original["repeats_match"] is original["variants_match"] is True,
        "ft56_baseline",
    )
    report, _ = capture.acquire(*args, paths)
    pins = [report["captures"][key]["sha256"] for key in capture.RUNS]
    require(sha("".join(pin + "\n" for pin in pins).encode()) == seal, "ft56_streams")
    pin = sha(encode(report))
    inv = intervals.inventory(*args, paths, pin)
    _equal(previous, inv.arms[0])
    data = coverage.report(inv)
    stage.locked(folder / "builds", sha(builds.encode()))
    return dict(
        manifest=list(PINS),
        reference=ORIGINAL,
        capture=pin,
        files=pins,
        inventory=sha(encode(inv.proof)),
        results=data,
    )


def _ba_rows(cases, previous, readings):
    rows = list(cases.values())
    a, b, br, ar = readings
    _equal(previous, a)
    _equal(a, ar)
    _equal(b, br)
    delta = []
    for i, (case, old, new) in enumerate(zip(rows, a, b, strict=True)):
        require(
            old["id"] == new["id"] == case["id"]
            and old["sha256"] == new["sha256"] == case["sha256"],
            "ft56_order",
        )
        if coverage._extension(old, new):
            delta.append(i)
    groups = {}
    for label in sorted({row["category"] for row in rows}):
        ids = [i for i, row in enumerate(rows) if row["category"] == label]
        edits = sorted(set(ids).intersection(delta))
        groups[label] = dict(
            scheduled=len(ids),
            published=sum(bool(a[i]["clips"]) for i in ids),
            changed=len(edits),
            positions=edits,
            changed_nonquiet=sum(
                a[i]["clips"][0]["command_tail"] != "quiet" for i in edits
            ),
        )
    return dict(changed_slots=delta, by_category=groups)


def addressed(root, folder, seal):
    """Reuse the BA15 native frame proof and the original unmodified A."""
    files = [label + ext for label in BA for ext in cache.RUN]
    pins = cache.inventory(folder, seal, files, SOURCE, BINARY)
    require(len({pins[s + ".jsonl"] for s in BA}) == 4, "ft56_copy")
    bound, _, _, inputs = ba._inputs(root, producer.NATIVE, REPLAY)
    previous, _, _ = ba._run(
        root / ba.REPLAY, inputs["replay_files"], BA[0], "current", **bound
    )
    runs = []
    for label in BA:
        # Neither arm changes the upstream cache or enables the secondary.
        events, _, _ = ba._run(folder, pins, label, "current", **bound)
        runs.append(list(events.values()))
    summary = _ba_rows(bound["cases"], list(previous.values()), runs)
    require(
        pins == cache.inventory(folder, seal, files, SOURCE, BINARY),
        "ft56_changed",
    )
    return dict(
        manifest=ba.MANIFEST,
        reference=REPLAY[1],
        cache=inputs["cache"],
        files=[pins[label + ".jsonl"] for label in BA],
        results=summary,
    )


def run(root, suite, campaign, seal):
    require(
        suite in ("vd54", "ba15")
        and re.fullmatch(r"rc56ft(?:wc|ba)[1-9][0-9]?", campaign)
        and campaign.startswith("rc56ftwc" if suite == "vd54" else "rc56ftba")
        and re.fullmatch("[0-9a-f]{64}", seal),
        "ft56_settings",
    )
    folder = root / campaign
    stage.private(root, folder=True)
    stage.private(folder, folder=True)
    result = (design if suite == "vd54" else addressed)(root, folder, seal)
    return dict(
        schema="nexa-synthetic-ft56-pair-v1",
        synthetic_only=True,
        suite=suite,
        seal=seal,
        declared_revision=SOURCE,
        declared_executable=BINARY,
        binary_identity_verified=False,
        independent_validation=False,
        physical_actions_measured=False,
        production_authorized_by_report=False,
        source=exp.digest(exp.LAB / "initial_pair.py"),
        metric=exp.digest(exp.LAB / "initial_coverage.py"),
        ignored_for_content=list(capture.TIMER_FIELDS),
        repeats_match=True,
        unchanged_reference=True,
        **result,
    )


def main(argv=None):
    p = exp.Parser(description=__doc__, allow_abbrev=False)
    p.add_argument("root", type=Path)
    p.add_argument("suite", choices=("vd54", "ba15"))
    p.add_argument("campaign")
    p.add_argument("seal")
    args = p.parse_args(argv)
    try:
        print(
            encode(run(args.root, args.suite, args.campaign, args.seal)).decode(),
            end="",
        )
    except (OSError, Invalid, *capture.BAD):
        print('{"error":"ft56_pair_invalid"}', file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
