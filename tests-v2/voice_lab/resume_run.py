"""Replay the CR192 synthetic VAD study without ASR, services or actions."""

import os
from pathlib import Path
import sys

import causal_voice as voice
import ct2_rescue_run as cs
import experiment as exp
from experiment import Invalid, require
from hybrid_run import encode, sha
from journey_inputs import git
import onset_evidence as ft97
import profile_stage as store
import resume_cut as rule
import resume_pairs as pairs
import resume_score as scoring

PLAN = "f8293284fc7155d0ba455f97e537ca3d2ae6455b85c308b5f6f8f031f4415322"
SUITES = ("vd54", "ba1", "vd86", "pairs")
FILE = "summary.json"


def _source(root):
    state = store.private(root, folder=True)
    here = Path(__file__).resolve(strict=True).parent
    runner = here.parents[1]
    require(
        runner != exp.ROOT
        and Path.cwd() == runner
        and here == runner / "tests-v2/voice_lab"
        and not any(root.is_relative_to(p) for p in (runner, exp.ROOT))
        and os.environ.get("CUDA_VISIBLE_DEVICES") == ""
        and os.environ.get("HF_HUB_OFFLINE") == "1"
        and os.environ.get("TRANSFORMERS_OFFLINE") == "1"
        and os.environ.get("PYTHONPATH", "").split(os.pathsep)
        == [str(exp.ROOT / "workers/nexa-ml/src"), str(exp.LAB), str(here)],
        "cr192_context",
    )
    document = here / "RESUME_CUT.md"
    require(
        document == document.resolve(strict=True)
        and exp.digest(document) == PLAN
        and cs.ft97 is ft97
        and cs.READER == "d11eea34dd5334bccfee16bcf56c516b2b338f49"
        and cs.store is store
        and cs.git is git
        and cs.encode is encode
        and cs.sha is sha
        and scoring.rule is rule
        and scoring.voice is voice
        and rule._scores is voice._scores
        and voice.FRAME == 1280
        and voice._LIMIT == 80
        and pairs.proof.CACHE[pairs.proof.PAIRS]
        == "5993dd541b13ab696db18cf366fa00f1ccc54da513bf1bc412b5fdf6af87217c",
        "cr192_source",
    )
    for directory, modules in (
        (here, (sys.modules[__name__], cs, rule, scoring, pairs)),
        (exp.LAB, (voice, ft97, exp, store)),
    ):
        for module in modules:
            path = Path(module.__file__)
            require(
                path.parent == directory and path == path.resolve(strict=True),
                "cr192_module",
            )
    for tree in (runner, exp.ROOT):
        require(
            Path(git(tree, "rev-parse", "--show-toplevel")) == tree
            and not git(tree, "status", "--porcelain", "--untracked-files=all"),
            "cr192_checkout",
        )
    revision = git(runner, "rev-parse", "HEAD")
    require(
        cs.journey_identity.revision(revision)
        and git(exp.ROOT, "rev-parse", "HEAD") == cs.READER,
        "cr192_revision",
    )
    return (state.st_dev, state.st_ino), dict(
        reader=cs.READER, runner=revision, plan=PLAN
    )


def _inventory(root, suite):
    pin = cs.BASELINES[suite]
    folder = root / ("ft97-" + suite)
    _, raw = ft97._sealed(folder, pin)
    index = store.record(raw, "cr192_input")
    files = [index["activity"][n + ".jsonl"] for n in ft97.SUITES[suite][1]]
    slots, events, activity, summary = ft97.verified(
        root, suite, index["seal"], files, verify=pin
    )
    require(
        len(slots) == len(events) == len(activity) == ft97.COUNTS[suite]
        and encode(summary) == raw,
        "cr192_replay",
    )
    return slots, events, activity


def _missing(suite, i, marks):
    # VD54 loses the whole entry. VD86 retains the failed mix and its
    # assigned profile even though no PCM or observation was produced.
    if suite == "vd54":
        return marks is None
    if suite != "vd86" or type(marks) is not dict:
        return False
    fields = (
        "samples",
        "onset",
        "end",
        "active_onset",
        "active_end",
        "sha256",
        "pcm_sha256",
    )
    return (
        type(marks.get("slot")) is int
        and marks["slot"] == i
        and marks.get("status")
        in (
            "native_unavailable",
            "background_unavailable",
            *ft97.fresh.audio.synth.mixer.MIX_FAILURES,
        )
        and all(k in marks and marks[k] is None for k in fields)
    )


def _case(suite, i, slot, event, activity):
    _, pcm, marks = slot
    if pcm is None:
        require(event is activity is None and _missing(suite, i, marks), "cr192_hole")
        return None
    voice._validate(pcm)
    scores = tuple(v for v, _ in activity["activity"])
    require(
        activity["id"] == event["id"]
        and activity["sha256"] == event["sha256"] == marks["sha256"]
        and event["frames"] == len(scores)
        and len(scores) * voice.FRAME == marks["samples"] == pcm.size,
        "cr192_link",
    )
    return scoring.observe(scores)


def single(suite, slots, events, activity):
    views = [
        _case(suite, i, *row)
        for i, row in enumerate(zip(slots, events, activity, strict=True))
    ]
    trials, holes = [], []
    for i, (slot, event, cuts) in enumerate(zip(slots, events, views, strict=True)):
        case, _, marks = slot
        groups = tuple(ft97._groups(suite, i, slot))
        if cuts is None:
            holes.append(groups)
            continue
        require(type(event["clips"]) is list, "cr192_event")
        if not event["clips"]:
            groups += tuple("absent/" + name for name in groups)
        zone = (marks["onset"], marks["end"], case["request"])
        trials.append((i, scoring.Trial(event["frames"], (zone,), cuts, groups)))
    result = scoring.summarize(trials, holes)
    require(len(trials) + len(holes) == ft97.COUNTS[suite], "cr192_total")
    return result


def _report(root, suite, source):
    if suite == "pairs":
        rows = pairs.inventory(root)
        baseline = sha(encode(rows))
        report = scoring.pairs(rows)
    else:
        baseline = cs.BASELINES[suite]
        report = single(suite, *_inventory(root, suite))
    return encode(
        dict(
            schema="nexa-synthetic-cr192-v1",
            synthetic_only=True,
            physical_actions_measured=False,
            functional_success_measured=False,
            independent_validation=False,
            production_authorized_by_report=False,
            suite=suite,
            source=source,
            baseline=baseline,
            geometry=report,
        )
    )


def run(root, suite, verify=None):
    require(type(suite) is str and suite in SUITES, "cr192_suite")
    before = _source(root)
    folder = root / ("cr192-" + suite)
    if verify is not None:
        previous = ft97._sealed(folder, verify)
    body = _report(root, suite, before[1])
    require(before == _source(root), "cr192_drift")
    pin = sha(body)
    if verify is not None:
        require(
            pin == verify
            and ft97._sealed(folder, verify) == previous
            and previous[1] == body,
            "cr192_changed",
        )
    else:
        store.store_new(root, folder, {FILE: body})
        require(ft97._sealed(folder, pin)[1] == body, "cr192_output")
    return pin


def main(argv=None):
    parser = exp.Parser(description=__doc__, allow_abbrev=False)
    parser.add_argument("root", type=Path)
    parser.add_argument("suite", choices=SUITES)
    parser.add_argument("--verify")
    args = parser.parse_args(argv)
    try:
        print(run(args.root, args.suite, args.verify))
    except Invalid as err:
        print(
            str(err) if str(err).startswith("cr192_") else "cr192_input",
            file=sys.stderr,
        )
        return 1
    except Exception:
        print("cr192_failure", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
