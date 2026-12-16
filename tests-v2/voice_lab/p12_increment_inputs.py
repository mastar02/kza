"""BA3-R inputs. Reconstruct only the 117 previously certified synthetic intervals."""

import json
from dataclasses import dataclass
from pathlib import Path

import bridge_admission as ba
import bridge_front as front
import ctc_crops as ipa
import experiment as exp
from experiment import require
from guard_pressure import unique
from hybrid_run import sha
from measure import words

FIT = "79da16b59a3b955c62f8e2972f5ad78a6061a6a98fa136ece19b0a2039bb7e6a"
FRONT = "b2c618944aebe6f08cb38b2b29d7e8e35ec74a2a71a5770998ff7997dd7b1e08"
BRAIN = "79ec300a04517c19872ccee475714b6b4d0c21df"
CURRENT = (
    "rc41repair1",
    "348bd1a9d77be276283a86e35f9b109b51f92d0babb056c19d2cf97b675ae4ac",
)
EXTRA = ("rc41sub1", "209525b955ef99130199a769f531bacce23e12b4c7d56d475c6910c78aa505a1")
RULE = ipa.Rule(0.025, 8, 0.25)


@dataclass(frozen=True, slots=True)
class Sample:
    key: str
    pcm: bytes


def read(root, name, pin):
    path = root / name
    require(
        path == path.resolve() and path.is_relative_to(root) and path.is_file(),
        "regular",
    )
    data = path.read_bytes()
    require(sha(data) == pin, "identity")
    return data


def mapping(data, clips=False):
    rows = {}
    for raw in data.splitlines():
        r = json.loads(raw, object_pairs_hook=unique)
        k = (r["id"], r["clip"]) if clips else r["id"]
        require(k not in rows, "duplicate")
        rows[k] = r
    return rows


def inventory(root, campaign, digest):
    folder = root / campaign
    pins = {}
    for row in read(folder, "output.pins", digest).decode("ascii").splitlines():
        pin, name = row.split("  ", 1)
        require(name not in pins, "repeated_path")
        read(folder, name, pin)
        pins[name] = pin
    require(read(folder, "commit", pins["commit"]) == (BRAIN + "\n").encode(), "brain")
    return pins


def _paths(root):
    return {k: root / "assets/ipa" / k for k in ipa.PINS}


def checked_models(root):
    fit = json.loads(read(root, "rc24c-ipa/run.json", FIT))
    require(
        fit["fit"]["selected"] == vars(RULE) and fit["artifacts"] == ipa.PINS,
        "frozen_rule",
    )
    paths = _paths(root)
    for k, p in paths.items():
        require(
            p == p.resolve() and p.is_file() and exp.digest(p) == ipa.PINS[k], "model"
        )
    return paths


def _bundle(root, split, old, current, extra):
    def frozen(name, clips=False):
        return mapping(read(root, name, old["inputs"][name]), clips)

    manifest, _ = front.source.bank(root / split)
    bundle = dict(
        manifest=manifest,
        cases=frozen(f"rc26proof1-{split}/cases.jsonl"),
        h90=frozen(f"rc25pre2-h90-{split}/capture.jsonl"),
    )
    for arm, name, data, campaign, readings, captures in (
        (
            "current",
            "cur",
            current,
            CURRENT[0],
            f"rc26rb1/cur-{split}",
            f"rc25pre2-cur-{split}",
        ),
        (
            "subordinate",
            "sub",
            extra,
            EXTRA[0],
            f"rc26asr2-{split}",
            f"rc26br2-{split}",
        ),
    ):
        receipts = {}
        for mode in ba.PROFILES:
            rel = f"{name}-{split}/{mode}.receipts.jsonl"
            receipts[mode] = mapping(read(root / campaign, rel, data[rel]), True)
        filename = readings + "/reads.jsonl"
        bundle[arm] = dict(
            capture=frozen(captures + "/capture.jsonl"),
            reads=frozen(filename, True),
            reads_sha256=old["inputs"][filename],
            receipts=receipts,
        )
    return bundle


def add_crops(folder, group, records, fresh):
    chosen = {r["id"]: r for r in records if r["origin"] == "new"}
    samples = []
    for key, _, clips, cut in ipa.crop_rows(
        folder, group["manifest"], group["subordinate"]["capture"]
    ):
        if key in chosen:
            require(key in fresh and len(clips) == 1 and cut == (False,), "new_cut")
            samples.append(Sample(key, clips[0]))
    require(
        list(chosen) == [s.key for s in samples] and chosen.keys() == fresh.keys(),
        "order",
    )
    return samples


def verify_static(root):
    require(root == exp.outside(root) and root.is_dir(), "root")
    current, extra = (inventory(root, *info) for info in (CURRENT, EXTRA))
    old = front._frozen(root)
    acoustic = json.loads(read(root, "ba2-report-rc41ba2b1.json", FRONT))
    require(
        acoustic["baseline"] == front.SUMMARY
        and acoustic["caches"] == front.ARCHIVES
        and acoustic["synthetic_only"] is True
        and acoustic["production_authorized_by_report"] is False,
        "projection",
    )
    return current, extra, old, acoustic["evidence"], checked_models(root)


def load(root: Path):
    current, extra, old, proof, paths = verify_static(root)
    bundles = {}
    for split in ba.GRID:
        require(front._load(root, old, split) == proof[split], "acoustic_inputs")
        bundles[split] = _bundle(root, split, old, current, extra)
    rows = ba.report(bundles)["rows"]
    samples = []
    for split, bank in bundles.items():
        reference = old["result"]["rows"][split]
        for prior, r in zip(reference, rows[split], strict=True):
            require(
                all(
                    prior[k] == r[k]
                    for k in ("id", "cohort", "origin", "sha256", "clip_sha256")
                )
                and all(not p["drift"] for p in r["profiles"].values()),
                "ordinary_drift",
            )
            ref = bank["manifest"][r["id"]]
            r["local_off"] = (
                ref["request"]
                and ref["expected"] == "off"
                and "escritorio" not in words(ref["text"])
            )
        samples.extend(add_crops(root / split, bank, rows[split], proof[split]))
    require(len(samples) == len({s.key for s in samples}) == 117, "grid")
    return paths, rows, proof, samples


def provenance():
    return dict(
        front.source_pins(),
        specification=exp.digest(exp.LAB / "P12_INCREMENT.md"),
        current=CURRENT[1],
        subordinate=EXTRA[1],
        brain=BRAIN,
        fit=FIT,
        rule=vars(RULE),
        models=ipa.PINS,
        front=FRONT,
    )
