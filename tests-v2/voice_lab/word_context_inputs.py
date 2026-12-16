"""Offline reader for the 23 pinned synthetic runs. Paths never come from reports."""

from __future__ import annotations

import hashlib
import re

import contrast_names as controls
import ctc_crops
import experiment as exp
import measure
import phase_repeat_inputs as prior
import rate_views as rate
import recognize
from experiment import require

BANKS = {"tune": 348, "guard": 576, "holdout": 280}
PROFILES = ("plain", "rooms", "name", "contrast", "hints")
ARMS = (*PROFILES, "park")
DIRECTORIES = (
    "h90-native-{}",
    "rc24-lex-rooms-{}",
    "rc24-lex-name-{}",
    "rc24-lex-contrast-{}",
    "rc24f-h90-hinted-{}",
    "rc24f-h90-park-{}",
)
SEAL = "20c273bb2195adb0026e7b7ad4a18bab50b1a437022cbb2d1c0ce6de7619898b"
RUNS = (
    "01929f9cedbfa9c95574c4aeed6dd0ab7cd1fa4e1a3a3533911997ef3df9d84c",
    "b4a328fd53c84d44681e88fc3c6b4304582857481df4d56e20dc6fed08beca7a",
    "9e27083a7aa3d0336b6f418f3cf458dba96ee1df7aa3b611a94f13ac9aa50ee4",
    "fe7190a4fe417a59f0903f84c9418c6531b7a91addf49bbdb19444dd12f04637",
    "df0f2a3b765d96f38ebdb88021cc0cefe974305bc101faedbc53874f42d0f2d6",
    "a16758b0a4fcf62ffe4b3307c598e6daae225e63c58a7bcfd0644e86e49c7056",
    "6b5e44be361a52c330707f33fcb55324a970bd8f8eec889715f8d4626a537bf7",
    "4f48fb3d27b36d8a2620bc304a1ec0d35e6db2e1affac3530b93ba38ce4e785b",
    "323c028b2c0c65d339480d10074196250b0730f7876be0a9b62858aea0681fcc",
    "89708f7cedbaa5dd8a99e948dbfd8da68683005e8e0821e308dd1ed5311093fd",
    "45084053d04b8ad7234b7f62f637e39e4017e72dee4cd24a86b4bfaceba6c357",
    "825767abefd49278409ef555fed96de7587664b8e19a34b8846d5d3449b5ed35",
    "f513f5973a49a53df23c7b532a327d426ce553ed8db82ef7074dd68b43a519dc",
    "4e76abeb734e73b4f38135998603c108c29631fd06242cfc72f1cc7fe98f9af4",
    "0d51268d3fc9eabc99b21ff43eae1203a4c3798cb5ed5b875858e5b98d390fa5",
    "767b14b87d1ae29b6864d4e2c677a71b90aef4bc300bd1b600b02c9ffe5c523b",
    "5b9da9f5e708b9c701afad71d6f1e37c97234584d73655289b5e8771e7afdfd8",
    "62e18507a7c964d459048b9aec871fdabad92f7f399e8d778ff220cd54cd1ce6",
    "86322556d02f3aa3192a16180c94d884c42e3c66dd51be52ad6f528c837c3a62",
    "931d76b6ee633a04d56499aadfb0f895a68460528d01fa5a14ffa8db50d7b8c7",
    "85f3a27dd7e0965c4f43b039c657e4e40547e0fdff46a7bf94982b6a28b8a46f",
    "c1225b0ae407f2f12a33dc4866e8e645349e39a6b821873dadd83814e0e46751",
    "c79108ac8f870eb6b79ed6a93b24b5e597128755bba2d7e20191c85e66250fb6",
)
META = "reads.meta.json"
TURBO = exp.WHISPER["turbo"]


def inventory():
    slots = {
        (split, arm): template.format(split)
        for split in BANKS
        for arm, template in zip(ARMS, DIRECTORIES, strict=True)
    }
    slots.update({("controls", arm): f"rc24cn-{arm}" for arm in PROFILES})
    items = dict(zip(slots.values(), RUNS, strict=True))
    encoded = "".join(f"{pin}  {name}/run.json\n" for name, pin in items.items())
    require(
        len(items) == len(set(RUNS)) == 23
        and hashlib.sha256(encoded.encode()).hexdigest() == SEAL
        and all(items[slots[s, "plain"]] == pin for s, pin in prior.PINS.items()),
        "inventory_changed",
    )
    return {key: (name, items[name]) for key, name in slots.items()}


def decoder(arm):
    if arm == "park":
        return dict(engine="parakeet", pad=0, frozen=True)
    opts = dict(
        beam=5,
        cpu_threads=2,
        device="cuda",
        engine="turbo",
        hints=arm == "hints",
        pad=0,
        precision="float16",
        vad=False,
    )
    if arm in exp.LEXICONS:
        opts["vocabulary"] = exp.LEXICONS[arm]
    return opts | ({"reread": 320} if arm == "plain" else {"frozen": True})


def verify_run(run, arm, bank, reference, turbo, parakeet):
    native = arm == "plain"
    opts = decoder(arm)
    model = exp.PARAKEET if arm == "park" else TURBO
    require(
        run["schema"] == "nexa-experiment-v2"
        and run["scope"] == ("synthetic_pipeline" if native else "recognition_only")
        and run["stage"] == "finished"
        and (run["state"] == "complete" or native and run["state"] == "blocked")
        and run["bank"] == bank
        and run["decoder"] == opts
        and run["engine"] == opts["engine"]
        and run["mode"] == ("native" if native else "frozen")
        and run["read_clips"] == prior.COUNTS[bank["split"]]
        and run["models"][model] == (parakeet if arm == "park" else turbo),
        "wrong_h90_recipe",
    )
    if native:
        require(
            run["capture"] == rate.H90
            and run["source"]["git"] == rate.H90_GIT
            and all(
                run["models"][k] == {"files": 3, "sha256": v}
                for k, v in rate.H90_MODELS.items()
            ),
            "not_h90",
        )
        ctc_crops.runner_pin(run)
    else:
        require(
            run["frozen_reference"] == reference
            and run["artifacts"]["capture.jsonl"] == reference["capture_sha256"],
            "different_capture",
        )


def transcript(arm, row):
    readings = row["reads"]
    require(
        row["schema"] == "nexa-synthetic-v1"
        and type(readings) is list
        and len(readings) == (2 if arm == "plain" else 1)
        and (arm != "plain" or row["reread_padding_ms"] == 320),
        "wrong_read_count",
    )
    if arm == "park":
        require(
            readings[0].keys() == {"text"} and type(readings[0]["text"]) is str,
            "wrong_park_read",
        )
    else:
        for read in readings:
            rate.check_read(dict(row, read=read))
    return readings[0]["text"]


def paired_rows(cases, events, streams):
    """Native rows lack crop digests. Bind them by capture and ordered identities."""
    keys = [(k, i) for k in cases for i in range(len(events[k]["clips"]))]
    require(
        tuple(streams) == ARMS and all(list(rows) == keys for rows in streams.values()),
        "wrong_publication_order",
    )
    for k, i in keys:
        clip = events[k]["clips"][i]
        original = streams["plain"][k, i]
        anchor = streams["rooms"][k, i]["pcm_f32le_sha256"]
        texts = {}
        for arm, rows in streams.items():
            row = rows[k, i]
            require(
                row["id"] == k
                and type(row["clip"]) is int
                and row["clip"] == i
                and row["sha256"] == cases[k]["sha256"] == events[k]["sha256"]
                and type(row["samples"]) is int
                and row["samples"] == clip["end"] - clip["start"],
                "wrong_publication",
            )
            if arm != "plain":
                require(
                    row["start"] == clip["start"]
                    and row["end"] == clip["end"]
                    and row["pcm_f32le_sha256"] == anchor,
                    "different_pcm",
                )
            texts[arm] = transcript(arm, row)
        for field in ("leading_speech_cut", "solo"):
            require(
                type(clip[field]) is bool and clip[field] is original[field], "bad_flag"
            )
        yield (
            k,
            dict(
                clip=i,
                start=clip["start"],
                end=clip["end"],
                pcm_f32le_sha256=anchor,
                solo=clip["solo"],
                leading_speech_cut=clip["leading_speech_cut"],
            ),
            texts,
        )


class Evidence:
    """Keep immutable receipts for the final recheck, including every WAV."""

    def __init__(self, root):
        require(root.absolute() == root.resolve() and root.is_dir(), "invalid_lab_root")
        self.root = exp.outside(root)
        self.files = {}
        self.slots = inventory()
        self.models = {}
        self.runs = {}

    def paths(self):
        return [
            *(self.root / name for name, _ in self.slots.values()),
            *(self.root / key for key in (*BANKS, "ctc-controls")),
        ]

    def checked(self, path, pin):
        require(
            path.parent.parent == self.root
            and not path.parent.is_symlink()
            and path not in self.files,
            "invalid_path",
        )
        self.files[path] = pin
        return prior.checked(path, pin)

    def recheck(self):
        for path, pin in self.files.items():
            require(
                path.is_file() and path.resolve() == path and exp.digest(path) == pin,
                "evidence_changed",
            )

    def open_run(self, split, arm):
        name, pin = self.slots[split, arm]
        directory = self.root / name
        run = self.checked(directory / "run.json", pin)
        require(
            run["production_authorized_by_report"] is False
            and run["source"]["dirty"] is False
            and re.fullmatch("[a-f0-9]{40}", run["source"]["git"]),
            "unverified_run",
        )
        self.runs[name] = dict(sha256=pin, git=run["source"]["git"], state=run["state"])
        return directory, run

    def h90(self, split):
        bank = self.root / split
        self.checked(bank / "manifest.jsonl", ctc_crops.BANKS[split])
        cases, info = exp.validate_bank(bank)
        require(
            info
            == dict(
                split=split, manifest_sha256=ctc_crops.BANKS[split], cases=BANKS[split]
            ),
            "wrong_inventory",
        )
        for k, case in cases.items():
            self.files[bank / (k + ".wav")] = case["sha256"]
        reference = None
        streams = {}
        for arm in ARMS:
            directory, run = self.open_run(split, arm)
            if arm == "plain":
                for key in (TURBO, exp.PARAKEET):
                    self.models.setdefault(key, run["models"][key])
            verify_run(
                run, arm, info, reference, self.models[TURBO], self.models[exp.PARAKEET]
            )
            files = {"capture.jsonl", "report.json", "reads.jsonl"}
            if arm != "park":
                files.add(META)
            if arm == "plain":
                files.add("receipts.jsonl")
            require(files == run["artifacts"].keys(), "wrong_artifacts")
            for filename in sorted(files):
                document = self.checked(
                    directory / filename, run["artifacts"][filename]
                )
                if filename == META:
                    require(
                        document["git"] == run["source"]["git"]
                        and document["runner"]
                        == run["source"]["runners"]["tests-v2/voice_lab/recognize.py"]
                        and document["manifest"] == info["manifest_sha256"]
                        and document["capture"] == run["artifacts"]["capture.jsonl"]
                        and document["rows"] == run["read_clips"]
                        and document["options"] == run["decoder"]
                        and document["mode"] == run["mode"],
                        "wrong_metadata",
                    )
            rows = measure.rows_by_clip(directory / "reads.jsonl")
            require(len(rows) == run["read_clips"], "wrong_h90_count")
            if arm == "plain":
                reference = exp.frozen_reference(directory / "report.json", cases, info)
                events = recognize.indexed(directory / "capture.jsonl")
            else:
                exp.verify_crops(bank, cases, events, rows)
            streams[arm] = rows
        return cases, paired_rows(cases, events, streams)

    def controls(self):
        bank = self.root / "ctc-controls"
        pin = prior.CONTROL_MANIFEST
        self.checked(bank / "manifest.json", pin)
        identities = [row for row, _ in controls.inventory(bank, pin)]
        require(len(identities) == prior.COUNTS["controls"], "wrong_control_count")
        for row in identities:
            self.files[bank / (row["id"] + ".wav")] = row["sha256"]
        streams = {}
        for arm in PROFILES:
            directory, run = self.open_run("controls", arm)
            options = vars(controls.decoder_options(None, arm))
            options.pop("assets")
            require(
                run["schema"] == "nexa-context-controls-v1"
                and run["profile"] == arm
                and run["scope"] == "synthetic_recognition_only"
                and run["stage"] == "done"
                and run["state"] == "complete"
                and run["manifest_sha256"] == pin
                and run["models"] == {TURBO: self.models[TURBO]}
                and run["options"] == options
                and run["rows"] == len(identities),
                "wrong_control_recipe",
            )
            path = directory / "reads.jsonl"
            self.checked(path, run["reads_sha256"])
            with path.open(encoding="utf8") as source:
                rows = [prior.parse(line) for line in source]
            require(len(rows) == len(identities), "wrong_controls_count")
            for expected, row in zip(identities, rows, strict=True):
                require(
                    row == expected | rate.check_read(row)
                    and type(row["ending"]) is int,
                    "different_control_pcm",
                )
            streams[arm] = rows
        for i, row in enumerate(identities):
            if row["view"] in ("whole", "pause"):
                yield (
                    row,
                    {arm: rows[i]["read"]["text"] for arm, rows in streams.items()},
                )
