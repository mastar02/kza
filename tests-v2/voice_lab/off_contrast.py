"""Contrastes de apagado con IPA local y lectura Turbo neutral opcional."""

from __future__ import annotations

import json
import math
import os
import signal
from collections import Counter, defaultdict
from dataclasses import asdict
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path

import contrast_names
import ctc_crops as crops
import experiment as exp
import initial_ctc as ctc
import measure
import name_controls as controls
import off_contrast_bank as bank
import rate_views
from experiment import Invalid, require
from off_contrast_probe import CUTOFF, Evidence, Probe

SCHEMA = "nexa-off-contrast-v1"


def source():
    info = crops.source()
    for name in (
        "off_contrast.py",
        "off_contrast_probe.py",
        "off_contrast_bank.py",
        "OFF_CONTRAST.md",
        "verb_ctc_phonemes.py",
        "contrast_names.py",
        "wake_contrast.py",
        "nbest.py",
        "rate_views.py",
    ):
        info["runners"]["tests-v2/voice_lab/" + name] = exp.digest(exp.LAB / name)
    return info


def transcript(case, read):
    require(
        read["model_id"] == exp.WHISPER["turbo"]
        and isinstance(read["text"], str)
        and all(
            type(read[k]) in (float, int) and math.isfinite(read[k])
            for k in ("avg_logprob", "compression_ratio", "no_speech_prob")
        )
        and 0 <= read["no_speech_prob"] <= 1,
        "invalid_read",
    )
    words = measure.words(read["text"])
    named = words[:1] == ["nexa"]
    body = words[1:] if named else words
    first = body[0] if body else ""
    if body[:2] == ["a", "pagar"]:
        kind = "a_pagar"
    elif body[:2] in (["a", "parar"], ["a", "para"]):
        kind = "a_parar"
    elif first in ("apaga", "apagame", "apagar"):
        kind = first
    elif first in ("paga", "pagame", "pagar"):
        kind = "payment"
    elif first in rate_views.ON:
        kind = "on"
    else:
        kind = "other" if body else "empty"
    return {
        "named": named,
        "exact": words == measure.words(" ".join(case.words())),
        "form": kind,
        "no": "no" in words,
        "missing_off_form": not rate_views.OFF.intersection(words),
        "polarity": rate_views.polarity(words),
        "starts_off": named and kind in ("apaga", "apagame", "apagar"),
    }


def paired(rows):
    """Each cell compares the target and control from a single voice and condition."""
    cells = defaultdict(Counter)
    left, right, changes = Counter(), Counter(), Counter()

    def flags(row, totals):
        e = Evidence(**row["ipa"])
        choices = e.decisions()
        totals["n"] += 1
        totals["named"] += e.named
        for key in (
            "shared",
            "split",
            "dental",
            "rhotic",
            "terminal",
            "rival",
            "negative",
        ):
            totals[key] += row["ipa"][key] >= CUTOFF
        if "turbo" in row:
            t = row["turbo"]
            choices["turbo"] = t["starts_off"]
            for k in ("exact", "named", "no", "missing_off_form"):
                totals["turbo_" + k] += t[k]
            totals["turbo_form_" + t["form"]] += 1
            totals["turbo_polarity_" + t["polarity"]] += 1
            totals[
                f"turbo_{int(t['starts_off'])}_separated_{int(choices['separated'])}"
            ] += 1
        return choices

    for a, b in rows:
        x, y = flags(a, left), flags(b, right)
        changes["target_lost"] += x["previous"] and not x["separated"]
        changes["target_gained"] += x["separated"] and not x["previous"]
        changes["contrast_added"] += y["separated"] and not y["previous"]
        changes["contrast_removed"] += y["previous"] and not y["separated"]
        for method, yes in x.items():
            outcome = (
                ("both" if y[method] else "target_only")
                if yes
                else ("control_only" if y[method] else "neither")
            )
            cells[method][outcome] += 1
    return {
        "pairs": len(rows),
        "methods": cells,
        "target": left,
        "contrast": right,
        "changes": changes,
    }


def improved(primary):
    prior = primary["methods"]["previous"]
    now = primary["methods"]["separated"]
    return (
        now["target_only"] > prior["target_only"]
        and not primary["changes"]["target_lost"]
        and not primary["changes"]["contrast_added"]
    )


def summarize(rows):
    groups = defaultdict(lambda: defaultdict(list))
    cases = list(bank.grid())
    require([r["id"] for r in rows] == [c.key for c in cases], "unpaired_rows")
    for i in range(0, len(rows), 2):
        case = cases[i]
        a, b = rows[i : i + 2]
        if case.group == "removed_quote":
            require(a["wave"] == b["wave"] and a["ipa"] == b["ipa"], "changed_twin")
        tags = [
            "all",
            "form/" + case.form,
            "profile/" + case.profile,
            "contrast/" + case.group,
            "voice/" + str(case.voice),
        ]
        if case.primary:
            tags.append("primary")
        for label in tags:
            groups[case.split][label].append((a, b))
    reports = {
        s: {k: paired(pairs) for k, pairs in g.items()} for s, g in groups.items()
    }
    require(reports.keys() == bank.SPEAKERS.keys(), "missing_split")
    return reports, all(improved(g["primary"]) for g in reports.values())


def prior(args, waves, src):
    index, pin = args.ipa
    run = json.loads(ctc.checked_bytes(index, pin))
    require(
        index.name == "run.json"
        and run["schema"] == SCHEMA
        and run["stage"] == "score"
        and run["status"] == "complete"
        and run["synthetic_only"] is True
        and run["production_authorized_by_report"] is False
        and run["source"]["runners"] == src["runners"]
        and run["source"]["dirty"] is False
        and run["manifest_sha256"] == args.sha256
        and run["freeze_sha256"] == exp.digest(args.bank / "run.json")
        and run["model"] == crops.PINS,
        "unknown_score",
    )
    raw = ctc.checked_bytes(index.with_name("scores.jsonl"), run["rows_sha256"])
    rows = [json.loads(line) for line in raw.splitlines()]
    require(
        len(rows) == len(waves) == run["rows"]
        and all(
            set(r) == {"id", "wave", "ipa"} and r["wave"] == waves[r["id"]]
            for r in rows
        ),
        "changed_score_wave",
    )
    reports, supported = summarize(rows)
    require(
        reports == run["reports"] and supported is run["supported"], "changed_scores"
    )
    return rows, run["timing"]["pcm16_sequence_sha256"]


def ipa_engine(args, run):
    paths = {k: args.assets / "ipa" / k for k in crops.PINS}
    stamps = exp.stamps(paths)
    engine = crops.Engine(paths, args.threads, run)
    engine.model.prefix = Probe(
        json.loads(ctc.checked_bytes(paths["vocab.json"], crops.PINS["vocab.json"]))
    )
    run["model"] = crops.PINS
    return engine, lambda: stamps == exp.stamps(paths) and all(
        exp.digest(p) == crops.PINS[k] for k, p in paths.items()
    )


def turbo_engine(args, run):
    import numpy as np

    opts = contrast_names.decoder_options(args.assets, "plain")
    run["options"] = {k: v for k, v in vars(opts).items() if k != "assets"}
    run["versions"] = {
        k: version(k) for k in ("numpy", "faster-whisper", "ctranslate2")
    }
    files = exp.artifact_files(opts, {})
    require(all(p == exp.outside(p) for p in files.values()), "invalid_turbo_assets")
    stamps = exp.stamps(files)
    run["model"] = exp.fingerprint(files)
    decode = contrast_names.decoder(opts)

    def engine(pcm):
        return decode(np.frombuffer(pcm, dtype="<i2").astype(np.float32) / 32768.0)

    return engine, lambda: stamps == exp.stamps(exp.artifact_files(opts, {}))


def evaluate(args, run):
    run["manifest_sha256"] = args.sha256
    run["freeze_sha256"] = exp.digest(args.bank / "run.json")
    run["step"] = "checking_bank"
    waves = bank.load(args.bank, args.sha256)
    turbo = args.stage == "turbo"
    if turbo:
        run["ipa_sha256"] = args.ipa[1]
        run["step"] = "checking_ipa"
        original, sequence = prior(args, waves, run["source"])
        run["step"] = "loading_turbo"
        engine, valid = turbo_engine(args, run)
    else:
        run["step"] = "loading_ipa"
        engine, valid = ipa_engine(args, run)
    run["step"] = "inference"
    batch = crops.Batch(engine)
    rows = []
    for i, case in enumerate(bank.grid()):
        result = batch.score(bank.read(args.bank, case, waves))
        if turbo:
            row = {**original[i], "turbo": transcript(case, result)}
        else:
            row = {"id": case.key, "wave": waves[case.key], "ipa": asdict(result)}
        rows.append(row)
        bank.progress(args.stage, i + 1)
    run["step"] = "validation"
    timing = batch.report()
    require(
        valid()
        and run["freeze_sha256"] == exp.digest(args.bank / "run.json")
        and waves == bank.load(args.bank, args.sha256)
        and source() == run["source"],
        "changed_during_run",
    )
    if turbo:
        require(
            sequence == timing["pcm16_sequence_sha256"]
            and (original, sequence) == prior(args, waves, run["source"]),
            "changed_ipa",
        )
    reports, supported = summarize(rows)
    target = args.output / ("comparison.jsonl" if turbo else "scores.jsonl")
    with target.open("x") as f:
        for row in rows:
            f.write(json.dumps(row, sort_keys=True, allow_nan=False) + "\n")
    run.update(
        rows=len(rows),
        timing=timing,
        reports=reports,
        supported=supported,
        rows_sha256=exp.digest(target),
    )


def main(argv=None):
    parser = exp.Parser(description=__doc__, allow_abbrev=False)
    sub = parser.add_subparsers(dest="stage", required=True)
    for stage in ("freeze", "score", "turbo"):
        p = sub.add_parser(stage, allow_abbrev=False)
        p.add_argument("assets", type=Path)
        if stage != "freeze":
            p.add_argument("bank", type=Path)
            p.add_argument("--sha256", required=True, type=controls.sha)
        p.add_argument("output", type=Path)
        if stage == "score":
            p.add_argument("--threads", type=int, choices=(1, 2), default=2)
        if stage == "turbo":
            p.add_argument(
                "--ipa", nargs=2, required=True, metavar=("RUN_JSON", "SHA256")
            )
    a = parser.parse_args(argv)
    env = os.environ.copy()
    mask = os.umask(0o077)
    try:
        try:
            inputs = [exp.outside(a.assets)]
            a.assets = inputs[0]
            if a.stage != "freeze":
                a.bank = exp.outside(a.bank)
                inputs.append(a.bank)
            if a.stage == "turbo":
                a.ipa = (exp.outside(Path(a.ipa[0])), controls.sha(a.ipa[1]))
                inputs.append(a.ipa[0].parent)
            require(not a.output.is_symlink(), "invalid_output")
            a.output = exp.outside(a.output)
            require(
                not any(a.output.is_relative_to(path) for path in inputs),
                "nested_output",
            )
            a.output.mkdir(mode=0o700)
        except Exception:
            parser.error("invalid_options")
        run = dict(
            schema=SCHEMA,
            stage=a.stage,
            status="failed",
            synthetic_only=True,
            production_authorized_by_report=False,
            started_utc=datetime.now(UTC).isoformat(),
        )
        try:
            gpu = a.stage == "turbo"
            require(not gpu or env.get("CUDA_VISIBLE_DEVICES") == "0", "gpu_0_required")
            clean = exp.environment()
            os.environ.clear()
            os.environ.update(
                clean,
                CUDA_VISIBLE_DEVICES="0" if gpu else "",
                OMP_NUM_THREADS="1",
                OPENBLAS_NUM_THREADS="1",
                MKL_NUM_THREADS="1",
            )
            run["source"] = source()
            if a.stage == "freeze":
                bank.freeze(a, run)
            else:
                evaluate(a, run)
            require(source() == run["source"], "changed_checkout")
            run.update(status="complete", step="done")
        except (Exception, KeyboardInterrupt) as error:
            run["error"] = (
                str(error) if isinstance(error, Invalid) else "invalid_or_missing_input"
            )
            for key in ("reports", "supported", "rows_sha256", "manifest_sha256"):
                run.pop(key, None)
        run["ended_utc"] = datetime.now(UTC).isoformat()
        controls.dump(a.output / "run.json", run)
        print(a.stage, run["status"], run.get("error", run.get("rows")), flush=True)
        return 0 if run["status"] == "complete" else 2
    finally:
        os.environ.clear()
        os.environ.update(env)
        os.umask(mask)


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, exp.terminate)
    raise SystemExit(main())
