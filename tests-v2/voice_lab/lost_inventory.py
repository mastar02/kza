"""WK314. Seal only the synthetic P12 windows and historical matched scores.

Use the original WK300 checkout first on PYTHONPATH. The receipt is
aggregate. Its private companion contains fixed synthetic reference text
and uncompressed f32le slices, never data from a running service.
"""

from collections import Counter
from dataclasses import asdict
import os
from pathlib import Path
import re
import subprocess
import sys

import numpy as np

import experiment as exp
from experiment import require
from hybrid_run import encode, sha
import profile_stage as store

WK300 = "acdbf3a4a5a04c585f6159c4f238043774566823"
SEAL = "a373766be2ce68d3adc3eb9436414ab0a15e831143dfcaf8e71e038875ea9bad"
CEILING = "55e56d6485ab51fd961672b1f48ca85318e3cd2a9e5465bf49136c0fb1241933"
PLAN = "638b786e1f2e3b9729c929cc31665e932445fc4b98f9eda5e8acdd8104121892"
HISTORICAL = "536fb671f8f3c093cde1e9761286b95cdcd5f0cc73eabb5c08328070381a1368"
ENGINES = ("moon", "ctces", "rnnte", "canary", "omni", "nano", "cohere", "adapted")
ARCHIVE = "3e28c34210c1e4f5769902de9e3ff3d7c7bbf63818ff857b4ea020d2d2ff7b95"
PARTS = ("forward", "reverse")
FOLDER = "wk314-lost"
INDEX = "summary.json"
LIMIT = 112000
SCOPE = dict(
    synthetic_only=True,
    production_authorized_by_report=False,
    independent_validation=False,
    physical_actions_measured=False,
    live_eligibility_tested=False,
    original_veto_retained=True,
)
HERE = Path(__file__).parent


def digest(pin):
    require(type(pin) is str and re.fullmatch("[0-9a-f]{64}", pin), "wk314_pin")


def revision(directory):
    def cmd(*args):
        return subprocess.check_output(
            ["git", "-C", str(directory), *args], text=True, stderr=subprocess.DEVNULL
        ).strip()

    head = cmd("rev-parse", "HEAD")
    require(
        directory.resolve(strict=True) == directory
        and Path(cmd("rev-parse", "--show-toplevel")) == directory
        and re.fullmatch("[a-f0-9]{40}", head)
        and not cmd("status", "--porcelain"),
        "wk314_checkout",
    )
    return head


def origin():
    head = revision(HERE.parents[1])
    paths = sorted([HERE / "LOST_READINGS.md", *HERE.glob("lost_*.py")])

    def listed(p):
        return (
            subprocess.check_output(
                ["git", "-C", str(HERE), "ls-files", "--", p.name],
                text=True,
                stderr=subprocess.DEVNULL,
            ).strip()
            == p.name
        )

    require(
        HERE == HERE.resolve(strict=True)
        and all(
            p.is_file() and p == p.resolve(strict=True) and listed(p) for p in paths
        )
        and exp.digest(HERE / "LOST_READINGS.md") == PLAN,
        "wk314_plan",
    )
    return dict(driver=head, modules={p.name: exp.digest(p) for p in paths})


def _source(root):
    import closing_inputs as closing
    import lost_pulses
    import lost_archive
    import lost_words
    import shadow_inputs as witnesses
    import sherpa_inputs
    import live_choices
    import bridge_front

    require(
        exp.LAB != HERE
        and revision(exp.ROOT) == WK300
        and all(
            Path(m.__file__).parent == HERE
            for m in (lost_pulses, lost_archive, lost_words)
        )
        and all(
            Path(m.__file__).parent == exp.LAB
            for m in (
                closing,
                closing.ceiling,
                witnesses,
                live_choices,
                sherpa_inputs,
                bridge_front,
            )
        )
        and witnesses.OUTPUT == HISTORICAL
        and witnesses.ENGINES == ENGINES,
        "wk314_reader",
    )
    receipt = root / "wk300-ceiling1.json"
    store.locked(receipt, CEILING)
    return origin(), exp.stamps(dict(ceiling=receipt))


def _bind(samples, roof):
    require(
        sha(encode(roof)) == CEILING
        and roof["production_authorized_by_report"] is False
        and roof["synthetic_only"] is roof["training_permitted"] is True
        and roof["independent_validation"] is roof["physical_actions_measured"] is False
        and roof["source"] == WK300
        and roof["seal"] == SEAL
        and type(roof["drift"]) is int
        and roof["drift"] == 0
        and samples.keys() == set(PARTS)
        and samples["forward"] == samples["reverse"]
        and all(
            not roof["summaries"][order]["veto"]
            and sha(encode([asdict(x) for x in samples[order]])) == roof["rows"][order]
            for order in PARTS
        ),
        "wk314_ceiling",
    )


def _population(entries, pcm):
    require(
        type(entries) is list
        and len(entries) == 1204
        and len({e["key"] for e in entries}) == 1204
        and sum(e["eligible"] for e in entries) == 25
        and sum(e["eligible"] and e["goal"] == "f02" for e in entries) == 2
        and sum(e["missed"] for e in entries) == 36
        and Counter(e["origin"] for e in entries)
        == dict(ordinary=312, new=117, unpublished=775)
        and Counter(e["origin"] for e in entries if e["cohort"] == "control")
        == dict(ordinary=180, new=60, unpublished=742),
        "wk314_count",
    )
    keys = []
    for e in entries:
        key = e["clip"]
        if key is None:
            require(
                e["start"] is e["end"] is None
                and e["origin"] != "new"
                and not e["eligible"],
                "wk314_missing",
            )
            continue
        digest(key)
        x = pcm[key]
        require(
            type(x) is np.ndarray
            and x.ndim == 1
            and x.dtype.str == "<f4"
            and x.dtype.metadata is None
            and x.flags.c_contiguous
            and not x.flags.writeable
            and 0 < x.size == e["end"] - e["start"] <= LIMIT
            and type(e["start"]) is type(e["end"]) is int
            and e["start"] >= 0
            and e["start"] % 1280 == e["end"] % 1280 == 0
            and -1 <= x.min()
            and x.max() <= 1
            and sha(x.tobytes()) == key,
            "wk314_clip",
        )
        keys.append(key)
    require(list(dict.fromkeys(keys)) == list(pcm), "wk314_order")


def _counts(entries):
    return dict(
        observations=len(entries),
        closed=sum(e["clip"] is not None for e in entries),
        outcomes=dict(Counter(e["outcome"] for e in entries)),
        controls=dict(
            Counter(e["outcome"] for e in entries if e["cohort"] == "control")
        ),
        references=dict(Counter(e["origin"] for e in entries if e["goal"] is not None)),
        no_close=sum(e["clip"] is None for e in entries),
        additional=sum(e["origin"] == "new" for e in entries),
    )


def row(e, base, candidate):
    return dict(
        key=e["key"],
        cohort=e["cohort"],
        eligible=e["eligible"],
        goal=e["goal"],
        reference=e["reference"],
        base=base,
        candidate=candidate,
    )


def _panels(entries, archive):
    import lost_words as words

    extra = [e for e in entries if e["origin"] == "new"]
    require(
        len(extra) == 117
        and len(archive) == len(extra)
        and archive.keys() == {e["key"] for e in extra}
        and all(d.keys() == {"turbo", *ENGINES} for d in archive.values()),
        "wk314_archive",
    )
    reports = {}
    for engine in ENGINES:
        rows = [
            row(e, archive[e["key"]]["turbo"], archive[e["key"]][engine]) for e in extra
        ]
        reports[engine] = words.report(rows)
    baseline = reports[ENGINES[0]]
    for section, n in (
        ("all", 117),
        ("references", 25),
        ("variants", 32),
        ("controls", 60),
        ("f02", 2),
    ):
        require(
            all(
                d[section]["n"] == n and d[section]["base"] == baseline[section]["base"]
                for d in reports.values()
            ),
            "wk314_match",
        )
    return reports


def _bytes(root):
    import closing_inputs
    import lost_pulses as pulses
    import lost_archive as history

    identity = _source(root)
    samples, roof = closing_inputs.verify(root, SEAL)
    _bind(samples, roof)
    entries, pcm = pulses.inventory(root, samples["forward"])
    _population(entries, pcm)
    archive = history.load(root, entries, pcm)
    require(sha(encode(archive)) == ARCHIVE, "wk314_archive_drift")
    scores = _panels(entries, archive)
    require(identity == _source(root), "wk314_changed")
    index = encode(
        dict(
            schema="nexa-wk314-inventory-v1",
            **SCOPE,
            origin=identity[0],
            plan=PLAN,
            acquisition=SEAL,
            producer=WK300,
            ceiling=CEILING,
            sv1=HISTORICAL,
            archive_sha256=sha(encode(archive)),
            entries=entries,
            clips=list(pcm),
            summary=_counts(entries),
            historical=scores,
            counterfactuals_read=False,
            coverage_complete_for_filter=False,
        )
    )
    return {INDEX: index, **{k + ".f32": x.tobytes() for k, x in pcm.items()}}


def opened(root, pin):
    digest(pin)
    out = root / FOLDER
    store.private(root, folder=True)
    store.private(out, folder=True)
    raw = store.locked(out / INDEX, pin)
    doc = store.record(raw, "wk314_manifest")
    require(
        encode(doc) == raw
        and doc["schema"] == "nexa-wk314-inventory-v1"
        and all(doc[k] is v for k, v in SCOPE.items())
        and doc["origin"] == origin()
        and doc["plan"] == PLAN
        and doc["producer"] == WK300
        and doc["ceiling"] == CEILING
        and doc["acquisition"] == SEAL
        and doc["sv1"] == HISTORICAL
        and doc["counterfactuals_read"] is doc["coverage_complete_for_filter"] is False
        and doc["historical"].keys() == set(ENGINES),
        "wk314_binding",
    )
    digest(doc["archive_sha256"])
    require(doc["archive_sha256"] == ARCHIVE, "wk314_archive_pin")
    clips = doc["clips"]
    require(
        type(clips) is list
        and 1 <= len(clips) <= 1204
        and len(set(clips)) == len(clips),
        "wk314_keys",
    )
    for key in clips:
        digest(key)
    files = [out / INDEX] + [out / (k + ".f32") for k in clips]
    require(set(out.iterdir()) == set(files), "wk314_files")
    targets = {p.name: p for p in [out, *files]}
    stamp = exp.stamps(targets)
    pcm = {
        k: np.frombuffer(store.locked(p, k), dtype="<f4")
        for k, p in zip(clips, files[1:], strict=True)
    }
    _population(doc["entries"], pcm)
    require(
        _counts(doc["entries"]) == doc["summary"]
        and stamp == exp.stamps(targets)
        and store.locked(out / INDEX, pin) == raw,
        "wk314_changed",
    )
    return doc, pcm, stamp


def run(root, verify=None):
    out = root / FOLDER
    store.private(root, folder=True)
    if verify is None:
        require(not os.path.lexists(out), "wk314_exists")
    else:
        digest(verify)
        store.locked(out / INDEX, verify)
    material = _bytes(root)
    pin = sha(material[INDEX])
    if verify is None:
        store.store_new(root, out, material)
    else:
        require(verify == pin, "wk314_replay")
    doc, pcm, _ = opened(root, pin)
    require(
        {INDEX: encode(doc), **{k + ".f32": x.tobytes() for k, x in pcm.items()}}
        == material,
        "wk314_written",
    )
    return pin


def main(argv=None):
    parser = exp.Parser(description=__doc__, allow_abbrev=False)
    parser.add_argument("root", type=Path)
    parser.add_argument("--verify")
    args = parser.parse_args(argv)
    try:
        print(run(**vars(args)))
        return 0
    except (
        exp.Invalid,
        OSError,
        TypeError,
        ValueError,
        LookupError,
        ArithmeticError,
        RuntimeError,
        subprocess.SubprocessError,
    ):
        print("wk314_invalid", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
