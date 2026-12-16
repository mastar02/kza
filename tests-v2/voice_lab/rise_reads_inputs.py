"""Bind a rise_compare report to its two original acquisitions, without new detections."""

from types import SimpleNamespace

import experiment as exp
import rise_compare as geometry
import rise_compare_clock as prior
import rise_compare_inputs as native
from ablate_transcript import fingerprint
from bridge_proof_inputs import check_pins
from experiment import require
from paired_brain_io import lines
from rebind_reads import same
from rise_compare_inputs import SPLITS

ARMS = tuple(native.REVISIONS)
DESIGN = "84e79a3a31619fde274b85ed8919577c37b8b3a3"
MODEL = {
    "config.json": "b0253ea6c0d3bea6b1e19e91a02acfd3b53f4467362efcb5a3e6b16c9b3a9b7e",
    "model.bin": "e76620f83d5f5b69efd3d87e3dc180c1bd21df9fbebacfd4335e5e1efcc018da",
    "preprocessor_config.json": "7ccc62c6f2765af1f3b46c00c9b5894426835a05021c8b9c01eecb6dfb542711",
    "tokenizer.json": "297b13372ac43916285644fb9687add3cc62ee2a1adb60da3dc25cc94c1871fd",
    "vocabulary.json": "c69260f2ab26d659b7c398f9a2b2b48ed0df16c3b47d7326782fd9cba71690c1",
}


def source():
    state = native.source()
    for name in (
        "RISE_READS.md",
        "rise_reads_inputs.py",
        "rise_reads.py",
        "rise_compare_clock.py",
        "direct_wishes_evidence.py",
    ):
        path = exp.LAB / name
        require(path.is_file() and not path.is_symlink(), "missing_reader")
        state["runners"][path.relative_to(exp.ROOT).as_posix()] = exp.digest(path)
    return state


def weights(root):
    path = root / "models" / exp.WHISPER["turbo"]
    require(
        not (root / "models").is_symlink()
        and not path.is_symlink()
        and {p.name for p in path.iterdir()} == set(MODEL),
        "different_model_bundle",
    )
    paths = {path / name: digest for name, digest in MODEL.items()}
    check_pins(paths)
    return exp.stamps({p.name: p for p in paths})


def _study(args, pins, src):
    signed = SimpleNamespace(primary=args.compare, report_sha256=args.sha256)
    prior._primary(signed, src, pins)
    require(
        native.audit.SHA.fullmatch(args.changes_sha256)
        and pins[args.compare / "changes.jsonl"] == args.changes_sha256,
        "wrong_changes_pin",
    )
    report = native.files.read_object(args.compare / "run.json")
    p = report["protocol"]
    declared = p["acquisition"]
    acquisition = SimpleNamespace(**vars(args), reference=None)
    for arm in ARMS:
        files = declared[arm]["files"]
        setattr(
            acquisition, arm + "_pins", [files[split + ".pins"] for split in SPLITS]
        )
    current = native.acquire(acquisition, pins)
    require(
        same(current, {k: declared[k] for k in ARMS})
        and set(declared) in (set(ARMS), set(ARMS) | {"reference"})
        and (
            "reference" not in declared
            or same(declared["reference"], dict(files=native.REFERENCE))
        )
        and same(p["models"], native.MODELS)
        and p["arch"] == native.ARCH
        and p["pins_order"] == list(SPLITS)
        and p["rate"] == 16000
        and p["frame_samples"] == geometry.score.FRAME
        and set(report["splits"]) == set(SPLITS),
        "wrong_acquisition",
    )
    return acquisition, report


def _verified(args, pins):
    # Reuse the full geometry reader. Historical comparisons were not inputs
    # to either arm. Remove just that optional section before exact comparison.
    src = native.source()
    acquisition, report = _study(args, pins, src)
    old = "reference" in report["protocol"]["acquisition"]
    signed = list(lines(args.compare / "cases.jsonl"))
    current = []
    for split in SPLITS:
        rows, info = geometry._compare(acquisition, split, pins, src)
        stored = report["splits"][split]
        if old and split == "pairs":
            stored.pop("reference_to_base")
            stored["arms"].pop("reference")
            for r in signed:
                if r["split"] == "pairs":
                    r.pop("prior_comparison")
                    r["arms"].pop("reference")
        require(same(stored, info), "different_geometry_summary")
        current.extend(rows)
    require(same(current, signed), "different_geometry")
    changed = list(geometry.score.changes(current))
    blocked = sum(bool(r["comparison"]["blockers"]) for r in current)
    require(
        same(changed, list(lines(args.compare / "changes.jsonl")))
        and same(len(changed), report["changes"])
        and same(blocked, report["waves_with_blockers"]),
        "different_selection",
    )
    check_pins(pins)
    return current, changed, blocked


def _labels(root, split):
    cases = {r["id"]: r for r in lines(root / "manifest.jsonl")}
    if split == "pairs":
        zones = {r["id"]: r["zones"] for r in lines(root / "zones.jsonl")}
    else:
        zones = {k: [v] for k, v in cases.items()}
    return cases, zones


def _truth(row, zones, index, corpus):
    labels = []
    names = ("first", "second") if len(zones) == 2 else ("only",)
    for name, z in zip(names, zones, strict=True):
        key = z["source"] if "source" in z else row["id"]
        case = corpus[key]
        if "source" in z:
            require(case["sha256"] == z["source_sha256"], "wrong_source")
        matches = {}
        for arm in ARMS:
            p = row["arms"][arm]["positions"][name]
            edges = [e for e in p["edges"] if e["ordinal"] == index]
            if edges:
                matches[arm] = dict(
                    contacts=p["contacts"], whole=p["whole"], edge=edges[0]
                )
        if matches:
            labels.append(
                dict(
                    position=name,
                    source=key,
                    sha256=case["sha256"],
                    request=z["request"],
                    action=z["action"],
                    expected=z["expected"],
                    matches=matches,
                )
            )
    return labels


def select(args, pins):
    current, changed, blocked = _verified(args, pins)
    selected, skipped, seen = [], [], set()
    corpus = {}
    for split in SPLITS:
        cases, zones = _labels(getattr(args, split), split)
        if split != "pairs":
            require(not corpus.keys() & cases.keys(), "duplicate_source")
            corpus.update(cases)
        rows = {r["id"]: r for r in current if r["split"] == split}
        events = {
            arm: {e["id"]: e for e in lines(getattr(args, arm) / (split + ".jsonl"))}
            for arm in ARMS
        }
        for change in (x for x in changed if x["split"] == split):
            key, i = change["id"], change["ordinal"]
            require((key, i) not in seen, "duplicate_publication")
            seen.add((key, i))
            row, case = rows[key], cases[key]
            item = dict(
                split=split,
                id=key,
                ordinal=i,
                sha256=case["sha256"],
                kind=row["kind"],
                change_sha256=fingerprint(change),
            )
            if split == "pairs":
                item.update(pair=row["pair"], gap_frames=row["gap_frames"])
            clock = "early" if split == "pairs" else "late"
            reasons = list(change["blockers"])
            if not reasons and change["base"][clock] != change["variant"][clock]:
                reasons.append("different_" + clock + "_tail")
            if reasons:
                skipped.append(item | dict(reasons=reasons))
                continue
            require(
                change["attributable"] is True
                and change["base"]["start"] - change["variant"]["start"]
                == geometry.score.FRAME
                and change["base"]["end"] == change["variant"]["end"],
                "not_extension",
            )
            clips = {}
            for arm in ARMS:
                native_clip = events[arm][key]["clips"][i]
                c = row["arms"][arm]["clips"][i]
                require(
                    c["kind"] == 1
                    and c["unique"]
                    and not c["conflict"]
                    and c["publication_sha256"]
                    == geometry.score.publication_signature(native_clip)
                    and all(same(c[k], native_clip[k]) for k in geometry.score.CROP)
                    and native_clip["command_tail"] == c["late"]
                    and c[clock] in ("quiet", "continued", "unknown"),
                    "unbound_clip",
                )
                clips[arm] = native_clip | dict(command_tail=c[clock])
            item.update(
                clock=clock,
                labels=_truth(row, zones[key], i, corpus),
                arms={a: row["arms"][a]["clips"][i] for a in ARMS},
            )
            selected.append((item, case, clips))
    require(len(selected) + len(skipped) == len(changed), "lost_change")
    check_pins(pins)
    return selected, skipped, blocked, corpus
