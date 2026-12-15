"""Diagnóstico CTC de verbos en las grillas sintéticas y recortes nativos fijados."""

from __future__ import annotations

import json
import os
import signal
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace

import ctc_crops as crops
import experiment as exp
import initial_ctc as ctc
import measure
import name_controls as controls
import nbest
import rate_views
from experiment import Invalid, require
from verb_ctc_phonemes import ABSTAIN, FAMILIES, VETO, Detector, Evidence, polarity

GRID = (0.001, 0.005, 0.025, 0.10, 0.25, 0.50, 0.75)
TARGETS = {"on": "on", "room_on": "on", "off": "off", "room_off": "off"}
COUNTS = {"tune": (348, 30, 24), "guard": (576, 0, 0), "holdout": (280, 32, 24)}


@dataclass(frozen=True)
class Label:
    target: str
    family: str
    group: str
    negative: str


@dataclass(frozen=True)
class Row:
    source: str
    ref: Label
    scores: Evidence
    turbo: tuple[str, bool] | None = None
    cut: bool = False


def family(words):
    forms = {
        "prender" if w.startswith("prend") else "encender"
        for w in rate_views.ON.intersection(words)
    }
    if rate_views.OFF.intersection(words):
        forms.add("apagar")
    return "mixed" if len(forms) > 1 else next(iter(forms), "none")


def label(case):
    text = case["text"]
    words = measure.words(text)
    target = TARGETS.get(case["expected"], "other")
    verb = family(words)
    if target != "other":
        require(verb in FAMILIES and polarity(verb) == target, "inconsistent_target")
        group = verb
    elif "no" in words:
        group = "negation"
    elif verb == "mixed" or {"si", "cancela", "perdon"}.intersection(words):
        group = "uncertain"
    elif "?" in text or case["expected"] in ("state", "time", "temperature"):
        group = "question"
    elif not case["named"]:
        group = ctc.group(text) if "nexa" in words else "no_initial_name"
    elif {"dije", "dijo", "frase", "palabra"}.intersection(words):
        group = "mention"
    else:
        group = "other_named"
    return Label(target, verb, group, "present" if "no" in words else "absent")


def outcome(truth, value):
    if truth == "probe":
        return "probe_abstained" if value == ABSTAIN else "probe_called"
    if truth == "other":
        return "outside_abstained" if value == ABSTAIN else "outside_called"
    if value == ABSTAIN:
        return "abstained"
    return "correct" if truth == value else "inverted"


def fit(rows):
    require(
        rows and all(r.source == "full_tune" and r.turbo is None for r in rows),
        "fit_leak",
    )
    totals = Counter(r.ref.target for r in rows)
    require(totals["on"] and totals["off"], "missing_polarity")
    trials = []
    best = None
    for cutoff in GRID:
        hits, counts = Counter(), Counter()
        for r in rows:
            answer = r.scores.choose(cutoff, conservative=True)
            result = outcome(r.ref.target, polarity(answer))
            counts[result] += 1
            if result == "correct":
                hits[r.ref.target] += 1
                if answer == r.ref.family:
                    hits[answer] += 1
        low = min(hits[d] / totals[d] for d in ("on", "off"))
        trials.append(dict(cutoff=cutoff, hits=hits, counts=counts, worst_recall=low))
        if all(hits[f] for f in FAMILIES) and not (
            counts["inverted"] or counts["outside_called"]
        ):
            best = max(best or (), (low, counts["correct"], cutoff))
    return {"selected": best[-1] if best else None, "trials": trials}


def summary(rows, cutoff):
    result = {"n": len(rows)}
    groups = defaultdict(Counter)
    negatives, no_pairs = Counter(), Counter()
    for r in rows:
        g = groups[r.ref.group]
        g["n"] += 1
        g["named"] += r.scores.named
        g["no"] += r.scores.no >= VETO
        g["rival"] += r.scores.rival >= VETO
        no = int(r.scores.no >= VETO)
        negatives[f"{r.ref.negative}->{no}"] += 1
        if r.turbo is not None:
            no_pairs[f"{r.ref.negative}/{int(r.turbo[1])}->{no}"] += 1
    if no_pairs:
        result["no_by_reference_turbo_to_ipa"] = no_pairs
    result.update(by_group=groups, no_evidence=negatives)
    for mode in ("lexical", "conservative"):
        matrix, directions, outcomes, pairs, both = (Counter() for _ in range(5))
        exact = Counter()
        for r in rows:
            verb = r.scores.choose(cutoff, conservative=mode == "conservative")
            direction = polarity(verb)
            matrix[r.ref.family + "->" + verb] += 1
            directions[r.ref.target + "->" + direction] += 1
            outcomes[outcome(r.ref.target, direction)] += 1
            groups[r.ref.group][mode + "_called"] += direction != ABSTAIN
            if r.ref.target in ("on", "off") and verb == r.ref.family:
                exact[verb] += 1
            if r.turbo is not None:
                turbo = r.turbo[0]
                pairs[turbo + "->" + direction] += 1
                both[r.ref.target + "/" + turbo + "->" + direction] += 1
        item = result[mode] = dict(
            outcomes=outcomes,
            family_matrix=matrix,
            polarity_matrix=directions,
            exact_target=exact,
        )
        if pairs:
            item.update(
                turbo_to_ipa=pairs,
                by_target_turbo_to_ipa=both,
            )
    return result


def turbo(path, pin, cases, ref):
    prior = json.loads(ctc.checked_bytes(path, pin))
    opts = prior["decoder"]
    threads = opts["cpu_threads"]
    require(
        ref["engine"] == "turbo"
        and type(threads) is int
        and threads in (1, 2, 4)
        and nbest.fingerprint(opts)
        == nbest.fingerprint(dict(nbest.DECODER, cpu_threads=threads)),
        "wrong_turbo_recipe",
    )
    reads = path.with_name("reads.jsonl")
    audit = {
        "bank": prior["bank"],
        "source": prior["source"],
        "dependencies": {},
        "capture": {"settle_ms": prior["capture"].get("settle_ms", 0)},
    }
    args = SimpleNamespace(
        mode="native", engine="turbo", threshold=prior["capture"]["threshold"]
    )
    exp.validate_reads(args, cases, path.with_name("capture.jsonl"), reads, opts, audit)
    values = {}
    for key, row in measure.rows_by_clip(reads).items():
        words = measure.words(row["reads"][0]["text"])
        values[key] = rate_views.polarity(words), "no" in words
    require(
        exp.digest(reads) == ref["reads_sha256"]
        and audit["dependencies"]["packages"] == prior["dependencies"]["packages"],
        "changed_turbo_reference",
    )
    return values, {"options": opts, "packages": audit["dependencies"]["packages"]}


def verified(args):
    sets, hashes, refs = crops.verified(args)
    readings = {}
    for split, (cases, events) in sets.items():
        refs_here = [label(case).target for case in cases.values()]
        require(
            (len(refs_here), refs_here.count("on"), refs_here.count("off"))
            == COUNTS[split],
            "changed_inventory",
        )
        path, pin = getattr(args, split)
        readings[split], recipe = turbo(Path(path).absolute(), pin, cases, refs[split])
        require(recipe == refs.setdefault("turbo", recipe), "mixed_decoders")
        require(
            readings[split].keys()
            == {(k, i) for k, e in events.items() for i in range(len(e["clips"]))},
            "unpaired_reads",
        )
    return sets, hashes, readings, refs


def native(engine, bank, dataset, readings, cutoff):
    batch = crops.Batch(engine)
    rows, first = [], []
    missing = Counter()
    for key, case, clips, cuts in crops.crop_rows(bank, *dataset):
        ref = label(case)
        if not clips:
            missing[ref.target] += 1
        for i, pcm in enumerate(clips):
            row = Row("native", ref, batch.score(pcm), readings[key, i], cuts[i])
            rows.append(row)
            if not i:
                first.append(row)
    return {
        **batch.report(),
        "unpublished_wav": missing,
        "all_clips": summary(rows, cutoff),
        "first_clip": summary(first, cutoff),
        "marked_cut": summary([r for r in rows if r.cut], cutoff),
    }


def control_rows(engine, path, hashes, cutoff):
    batch = crops.Batch(engine)
    rows = []
    for v, t, stem in controls.grid():
        data = controls.read_pack(path, hashes, v, t, stem)
        verb = family(measure.words(controls.ENDINGS[t]))
        twin = None
        for key, group, view in controls.layout():
            scores = batch.score(data[key])
            if key == controls.POSITIVE:
                twin = scores
            if view == "removed":
                require(scores == twin, "inconsistent_twins")
            no = "absent"
            if group == "negation":
                no = view if view in ("partial", "removed") else "present"
            ref = Label("probe", verb, group + "/" + view, no)
            rows.append(Row("controls", ref, scores))
    return {**batch.report(), **summary(rows, cutoff)}


def source():
    info = crops.source()
    for name in (
        "verb_ctc.py",
        "verb_ctc_phonemes.py",
        "VERB_CTC.md",
        "nbest.py",
        "rate_views.py",
    ):
        info["runners"]["tests-v2/voice_lab/" + name] = exp.digest(exp.LAB / name)
    return info


def run_check(args, run):
    run.update(source=source(), stage="evidence", artifacts=crops.PINS)
    datasets, hashes, readings, run["inputs"] = verified(args)
    paths = {k: args.assets / "ipa" / k for k in crops.PINS}
    stamps = exp.stamps(paths)
    run["stage"] = "model"
    engine = crops.Engine(paths, args.threads, run)
    engine.model.prefix = Detector(
        json.loads(ctc.checked_bytes(paths["vocab.json"], crops.PINS["vocab.json"]))
    )
    reports = {}
    for split in COUNTS:
        run["stage"] = split
        bank = args.banks / split
        batch = crops.Batch(engine)
        rows = [
            Row(
                "full_" + split,
                label(c),
                batch.score(ctc.read_pcm(bank / (key + ".wav"), c["sha256"])),
            )
            for key, c in datasets[split][0].items()
        ]
        if split == "tune":
            run["fit"] = fit(rows)
            run["cutoff"] = run["fit"]["selected"] or VETO
        cutoff = run["cutoff"]
        reports["full_" + split] = {**batch.report(), **summary(rows, cutoff)}
        reports["native_" + split] = native(
            engine, bank, datasets[split], readings[split], cutoff
        )
    run["stage"] = "controls"
    reports["controls"] = control_rows(engine, args.controls[0], hashes, cutoff)
    run["stage"] = "validation"
    require(
        verified(args)[3] == run["inputs"]
        and run["source"] == source()
        and exp.stamps(paths) == stamps
        and all(exp.digest(path) == crops.PINS[k] for k, path in paths.items()),
        "changed_during_run",
    )
    guard, hold = (reports["full_" + k]["conservative"] for k in ("guard", "holdout"))
    run["blocked"] = (
        run["fit"]["selected"] is None
        or not all(hold["exact_target"][f] for f in FAMILIES)
        or any(
            r["outcomes"][k] > 0
            for r in (guard, hold)
            for k in ("inverted", "outside_called")
        )
    )
    run["reports"] = reports


def main(argv=None):
    parser = exp.Parser(description=__doc__, allow_abbrev=False)
    for name in ("banks", "assets", "output"):
        parser.add_argument(name, type=Path)
    for split in COUNTS:
        parser.add_argument(
            "--" + split, nargs=2, metavar=("RUN_JSON", "SHA256"), required=True
        )
    parser.add_argument(
        "--controls", nargs=2, metavar=("DIR", "MANIFEST_SHA256"), required=True
    )
    parser.add_argument("--threads", type=int, choices=(1, 2, 4), default=2)
    args = parser.parse_args(argv)
    try:
        args.banks = exp.outside(args.banks)
        args.assets = exp.outside(args.assets)
        args.output = exp.outside(args.output)
        args.controls = (
            exp.outside(Path(args.controls[0])),
            controls.sha(args.controls[1]),
        )
        inputs = [args.assets / "ipa", args.controls[0]]
        for split in COUNTS:
            path, pin = getattr(args, split)
            inputs.extend([args.banks / split, exp.outside(Path(path)).parent])
            controls.sha(pin)
        require(not any(args.output.is_relative_to(p) for p in inputs), "nested_output")
        args.output.mkdir(mode=0o700)
    except Exception:
        parser.error("invalid_options")
    run = {
        "schema": "nexa-verb-ctc-v1",
        "started_utc": datetime.now(UTC).isoformat(),
        "stage": "setup",
        "status": "failed",
        "synthetic_only": True,
        "production_authorized_by_report": False,
    }
    try:
        run_check(args, run)
        run.update(status="completed", stage="done")
    except Invalid as error:
        run["reason"] = str(error)
    except KeyboardInterrupt:
        run["reason"] = "interrupted"
    except Exception:
        run["reason"] = "invalid_or_unavailable_input"
    if run["status"] != "completed":
        for field in ("fit", "cutoff", "reports"):
            run.pop(field, None)
    run["ended_utc"] = datetime.now(UTC).isoformat()
    controls.dump(args.output / "run.json", run)
    print(run["status"], run["stage"], run.get("reason", ""))
    return 0 if run["status"] == "completed" else 2


if __name__ == "__main__":
    os.umask(0o077)
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    signal.signal(signal.SIGTERM, exp.terminate)
    raise SystemExit(main())
