"""Preserve the four-bank inventory and verify the archived neutral repeat."""

import hashlib
import platform
from pathlib import Path

import contrast_names as plain
import ctc_crops
import experiment as exp
import measure
import nbest
import phase_repeat as phase
import phase_repeat_inputs as inventory
import phase_repeat_score
import rate_views
from experiment import require
from nbest import fingerprint

REGISTRATION = "4c25615bbef24fe350fb75715e6d7521346a92e7"
PLAN = "0e15ebc3ad968c7678d549a38ea0134c5139a4f680dbc57e37a01dbaae2668f5"
BASE = "0d442a94f3316c288a1efc686d00f0a5c0241500"
PREVIOUS = "9d524029343c9251f93cb36ec1c5757c8121921af0b0976cf5c52a850a625304"


def source():
    src = inventory.source()
    for name in (
        "initial_ctc.py",
        "word_gap.py",
        "word_gap_signal.py",
        "word_gap_inputs.py",
        "word_gap_score.py",
        "word_gap_recheck.py",
        "WORD_GAP.md",
    ):
        src["runners"]["tests-v2/voice_lab/" + name] = exp.digest(exp.LAB / name)
    plan = (
        (exp.LAB / "WORD_GAP.md")
        .read_bytes()
        .partition("\n## Ejecución reproducible".encode())[0]
    )
    require(hashlib.sha256(plan).hexdigest() == PLAN, "registration_changed")
    return src


def prepare(args):
    repeat = args.repeat
    require(
        repeat.name == "run.json"
        and not repeat.is_symlink()
        and not repeat.parent.is_symlink(),
        "bad_repeat",
    )
    output, prior = exp.outside(args.output), exp.outside(repeat.parent)
    roots = [args.assets]
    for key in inventory.COUNTS:
        bank, run, _ = getattr(args, key)
        roots.extend((Path(bank), Path(run).parent))
    for other in (output, *(exp.outside(x) for x in roots)):
        require(
            not other.is_relative_to(prior) and not prior.is_relative_to(other),
            "repeat_overlap",
        )
    return inventory.prepare(args)


def check_repeat(path, source, options, references):
    previous = inventory.checked(path, PREVIOUS)
    protocol = previous["protocol"]
    pin = previous["protocol_sha256"]
    old = protocol["source"]
    require(
        previous["schema"] == phase.SCHEMA
        and previous["state"] == "complete"
        and previous["scope"] == "synthetic_recognition_only"
        and previous["production_authorized_by_report"] is False
        and previous["actions_measured"] is False
        and old["git"] == BASE
        and old["dirty"] is False
        and all(source["runners"][k] == v for k, v in old["runners"].items())
        and fingerprint(protocol) == pin
        and protocol["options"] == options
        and protocol["recipe"]["run_sha256"] == inventory.PINS
        and previous["splits"].keys() == references.keys() == inventory.COUNTS.keys()
        and fingerprint(protocol["references"])
        == fingerprint({k: v[2] for k, v in references.items()}),
        "wrong_repeat",
    )
    for split, (_, expected, _, _) in references.items():
        rows = path.with_name(split + ".jsonl")
        report = previous["splits"][split]
        require(
            report["rows"] == len(expected) == inventory.COUNTS[split]
            and not rows.is_symlink()
            and exp.outside(rows).is_file()
            and exp.digest(rows) == report["views_sha256"],
            "changed_repeat",
        )
        with rows.open(encoding="utf8") as handle:
            for i, (line, ref) in enumerate(zip(handle, expected, strict=True)):
                row = inventory.parse(line)
                require(row.pop("row_sha256") == fingerprint(row), "repeat_row")
                phase.verify(row, split, i, ref, pin)
                initial = row["archive"]["read"]
                for key in ("A", "B"):
                    read = row["views"][key]["read"]
                    require(
                        measure.words(read["text"]) == measure.words(initial["text"])
                        and all(
                            initial[q] == read[q] for q in phase_repeat_score.SCORES
                        ),
                        "unstable_archive",
                    )
        require(exp.digest(rows) == report["views_sha256"], "changed_repeat")
    require(exp.digest(path) == PREVIOUS, "changed_repeat")
    return pin


def catalog(args, run):
    run["stage"] = "reference"
    src = source()
    opts = plain.decoder_options(exp.outside(args.assets), "plain")
    options = {k: v for k, v in vars(opts).items() if k != "assets"}
    packages = {
        k: rate_views.version(k) for k in (*nbest.PINS, "numpy", "psutil", "soundfile")
    }
    require(all(packages[k] == v for k, v in nbest.PINS.items()), "package_mismatch")
    references = {}
    for split in inventory.COUNTS:
        run["stage"] = "reference_" + split
        references[split] = inventory.reference(
            split, getattr(args, split), src, options
        )
    run["stage"] = "repeat"
    old = check_repeat(args.repeat, src, options, references)
    run["stage"] = "weights"
    ipa = {name: opts.assets / "ipa" / name for name in ctc_crops.PINS}
    files = exp.artifact_files(opts, {})
    for path in files.values():
        require(exp.outside(path).is_file(), "invalid_weight_file")
    for path in ipa.values():
        require(path.is_file() and path == exp.outside(path), "invalid_weight_file")
    stamps = exp.stamps(files | ipa)
    weights = exp.fingerprint(files)
    require(
        {k: exp.digest(p) for k, p in ipa.items()} == ctc_crops.PINS
        and all(weights == {nbest.MODEL: r[2]["model"]} for r in references.values()),
        "weights_mismatch",
    )
    data = dict(
        registration=REGISTRATION,
        plan_sha256=PLAN,
        source=src,
        references={k: r[2] for k, r in references.items()},
        options=options,
        repeat_run_sha256=PREVIOUS,
        repeat_protocol_sha256=old,
        runtime=dict(
            python=platform.python_version(), arch=platform.machine(), packages=packages
        ),
        ipa_weights=ctc_crops.PINS,
    )
    return references, opts, ipa, data, stamps
