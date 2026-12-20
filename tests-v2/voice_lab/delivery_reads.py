"""FT59-R. Read first command publications from the simulated .52 house.

The 16 fixed sources include the waves without a command publication. The
reader never sees labels, detector scores, secondary audio or the other
readers. Replay in reverse is a stability check only. All files are private
and synthetic. No invocation of Home Assistant or a running speech service.
"""

from pathlib import Path
import subprocess
import sys

import addressed_words
import delivery_bank as bank
import experiment as exp
from experiment import Invalid, require
from hybrid_run import encode, sha
import profile_stage as stage
import transfer_score as scorer
from voice_design_capture import BAD
from voice_design_cross import CONTEXT
import voice_design_pass as vd

# 53 is the acquisition campaign. The native executable ran the .52 code.
SPECS = [
    ["ref53f=4b44ce86485eafafbb49c4ab61037d15f51b69720ae36027a135cbbc48263619"],
    [
        "var53f0=325c10da1e57cf5370c27bfc3baaa0195788c11cb53d1481ae7f5e921cff37a5",
        "var53f1=70791c2c314551700a44998a20b68e9e044ed4e70aa7ec7eaa0d7a0e868b9a1b",
    ],
    [
        "ctl53f0=dee94a8eaee9cc274e41fe2aa4ceea89fcbe8aa4a812813a409c4b7599949fbd",
        "ctl53f1=6c7e190cc93fd411eb293263ad0012e72f4f492748dcf9884ef1f77b6ef54582",
        "ctl53f2=6e4b0588e8572b99fc4a7ed828e771791cad9ed250137dccebf88652387af8b1",
        "ctl53f3=20465799f3ed3fb10ec46e7007824e0a50190117e28dc7615dc237d7a7a2a3e1",
        "ctl53f4=0f0df87b7715c2542fc641d63f8cf4d236fea532778890b26b2e717de2ec23c2",
        "ctl53f5=64f066796eb1bfacdca52d3c881bd21c12a3267577303b6091fe581c8f629df5",
        "ctl53f6=0038f3b08f2a513f84bdae752a49cbe4883593cac568d0bc2023c42191ddf2be",
        "ctl53f7=d001bc53133aa9b86341e6bf39b0b284902d733f770ef93d553b568f0fd0e017",
        "ctl53f8=ccc67a5f53f18e5c7044269a23b36c30afbd138624859880df3675f4793fd26a",
        "ctl53f9=3953ede880655d9749f06350c7046d42b95ea4f58dd4ef3a30177c8907e2ec62",
        "ctl53f10=56bd345efbf0d6b653b33d65ff5c32d05fb6623afb7320ceae410dd3b63cdced",
        "ctl53f11=b37ee87ff86133e6f631d813a1776a5df583b0f7a7b2fd574d00c6e7abf32b7c",
        "ctl53f12=968a36655f174ccce6fd5c71820b7d639697154f585d28424e3bc73d94a281a1",
    ],
]
BASELINE = bank.BASELINE
_MODULES = (
    "delivery_reads",
    "delivery_bank",
    "journey_pair",
    "journey_crops",
    "journey_inputs",
    "journey_run",
    "journey_reasons",
    "journey_score",
    "journey_identity",
    "journey_signal",
    "journey_onset",
    "transfer_score",
    "causal_words",
    "rate_views",
    "addressed_words",
    "measure",
    "voice_design_cross",
    "experiment",
)


def _source():
    return dict(
        reader=vd._code(),
        modules={x: exp.digest(exp.LAB / f"{x}.py") for x in _MODULES},
    )


def _inventory(root):
    cases, pcm, ledger, baseline = bank.load(root, SPECS)
    require(
        sha(encode(baseline)) == BASELINE
        and list(ledger) == list(cases)
        and set(baseline) == set(cases),
        "ft59r_baseline",
    )
    ordered = {}
    for k, c in cases.items():
        row = ledger[k]
        if row is None:
            continue
        key = row["key"]
        size = row["end"] - row["begin"]
        item = pcm[key]
        require(
            item.ndim == 1
            and item.dtype.str == "<f4"
            and not item.flags.writeable
            and item.flags.c_contiguous
            and item.size == size
            and size <= vd.CAPTURE_LIMIT
            and size > 0
            and size % 1280 == 0
            and sha(item) == key
            and 0 <= row["begin"] < row["end"] <= c["samples"],
            "ft59r_input",
        )
        ordered.setdefault(key, None)
    require(list(ordered) == list(pcm) and ordered, "ft59r_order")
    return cases, pcm, ledger


def _score(cases, ledger, readings):
    rows = scorer._cases(cases)
    formulas = scorer._formulas(rows)
    scores = {}
    submitted = set()
    measured = set()
    for k, c in cases.items():
        row = ledger[k]
        text = None
        if row:
            submitted.add(k)
            read = readings[row["key"]]
            if read["status"] != "truncated":
                # Empty reads count as deletions. Do not rescue an empty
                # first delivery using another segment of the same wave.
                text = read["text"]
                measured.add(k)
        scores[k] = scorer._score(c, text, formulas)

    def group(keys):
        return dict(
            scheduled=len(keys),
            published=len(keys & submitted),
            complete=sum(ledger[i]["complete"] for i in keys & submitted),
            truncated=len((keys & submitted) - measured),
            scheduled_score=addressed_words._summed(scores, keys),
            published_score=addressed_words._summed(scores, keys & submitted),
            measured_score=addressed_words._summed(scores, keys & measured),
        )

    request = {i for i, c in cases.items() if c["request"]}
    control = set(cases) - request
    reference = {i for i in request if cases[i]["cohort"] == "reference"}

    def goal(label, keys):
        return {i for i in keys if cases[i]["goal"] == label}

    return dict(
        request=group(request),
        reference=group(reference),
        variant=group(request - reference),
        control=group(control),
        unaddressed=group({i for i in control if not cases[i]["named"]}),
        by_goal={
            k: group(goal(k, request))
            for k in sorted({cases[i]["goal"] for i in request})
        },
        off_literal=group(goal("f02", reference)),
        desk_off_literal=group(goal("f04", reference)),
        by_control={
            k: group({i for i in control if cases[i]["control"] == k})
            for k in sorted({cases[i]["control"] for i in control})
        },
    )


def _outputs(source, name, engine, inputs, run):
    cases, pcm, ledger = inputs
    forward, summary = vd._check_inference(name, run, pcm)
    reverse = {r["key"]: r["read"] for r in reversed(run["passes"][1])}
    files = {"passes.json": encode(run)}
    for direction, observations in (("forward", forward), ("reverse", reverse)):
        files[direction + ".json"] = encode(_score(cases, ledger, observations))
    require(
        summary["divergent"] or files["forward.json"] == files["reverse.json"],
        "ft59r_repeat",
    )
    files["index.json"] = encode(
        dict(
            schema="nexa-synthetic-ft59r-v1",
            synthetic_only=True,
            production_authorized_by_report=False,
            physical_actions_measured=False,
            independent_validation=False,
            baseline=BASELINE,
            specifications=sha(encode(SPECS)),
            source=source,
            name=name,
            engine=engine,
            count=len(pcm),
            pcm_order=sha(encode(list(pcm))),
            delivered=sum(v is not None for v in ledger.values()),
            ledger=sha(encode(ledger)),
            summary=summary,
            files={k: sha(v) for k, v in files.items()},
        )
    )
    require(all(0 < len(v) <= stage.LIMIT for v in files.values()), "ft59r_size")
    return files


def _stored(folder, pin, name, source):
    require(type(pin) is str and vd.PINS.fullmatch(pin), "ft59r_pin")
    stage.private(folder, folder=True)
    index = stage.record(stage.locked(folder / "index.json", pin), "ft59r_index")
    passes = index["files"]["passes.json"]
    require(
        type(passes) is str
        and vd.PINS.fullmatch(passes)
        and index["name"] == name
        and index["baseline"] == BASELINE
        and encode(index["source"]) == encode(source),
        "ft59r_identity",
    )
    return index["engine"], stage.record(
        stage.locked(folder / "passes.json", passes), "ft59r_passes"
    )


def run(root: Path, name: str, verify=None):
    require(type(name) is str and name in CONTEXT and name in vd.MODELS, "ft59r_name")
    stage.private(root, folder=True)
    out = root / ("ft59r-" + name)
    source = _source()
    if verify is None:
        require(not out.exists() and not out.is_symlink(), "ft59r_exists")
        engine = vd._runtime(root, name)
    else:
        engine, result = _stored(out, verify, name, source)
    require(sha(encode(engine)) == CONTEXT[name], "ft59r_engine")
    inputs = _inventory(root)
    if verify is None:
        result = vd._infer(root, name, inputs[1])
        require(sha(encode(vd._runtime(root, name))) == CONTEXT[name], "ft59r_runtime")
    files = _outputs(source, name, engine, inputs, result)
    before = sha(encode([list(inputs[1]), inputs[2]]))
    del inputs
    _, pcm, ledger = _inventory(root)
    require(
        sha(encode([list(pcm), ledger])) == before and source == _source(),
        "ft59r_drift",
    )
    if verify is None:
        stage.store_new(root, out, files)
        verify = sha(files["index.json"])
    vd._verify(out, verify, files)
    return verify


def main(argv=None):
    parser = exp.Parser(description=__doc__, allow_abbrev=False)
    parser.add_argument("root", type=Path)
    parser.add_argument("--name", choices=tuple(CONTEXT), required=True)
    parser.add_argument("--verify")
    args = parser.parse_args(argv)
    try:
        print(run(args.root, args.name, args.verify))
    except (Invalid, OSError, subprocess.SubprocessError, *BAD):
        print('{"error":"ft59r_invalid"}', file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
