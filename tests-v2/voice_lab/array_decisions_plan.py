"""Bind held-out array observations to deduplicated counterfactual Brain inputs."""

from __future__ import annotations

import hashlib
import io
import subprocess
from dataclasses import dataclass, field
from pathlib import Path

import array_lab as lab
import array_onnx_p12 as probe
import array_persistence as tune
import array_persistence_score as score
import array_validation as original
import array_validation_plan as grid
import experiment as exp
import nbest
from experiment import require
from rebind_reads import same

PROTOCOL = "41e6104b3e7012e093110eb5fa72093adf0ab825"
BASE = "b7bc0713c992f78eaafd690ebd4f152cc06e4eb0"
RUNNERS = "3abbafe0f98c316aaf1cd8c5af171c137e1558aa54d38c5f59c39425ad648e0a"
DOCUMENT = "tests-v2/voice_lab/ARRAY_DECISIONS.md"
SCENARIOS = ("off", "on", "explicit", "negated", "continued", "unknown")
VERSIONS = ("original", "persistence")
POSITIVE = ("off", "on", "explicit")
KINDS = ("source", "fallback", "tie", "quiet")
MAX_INPUTS = 4 * 5 * (5 + 4)
READERS = (
    "ablate_transcript array_lab array_onnx array_onnx_p12 array_onnx_score "
    "array_persistence array_persistence_score array_validation array_validation_plan "
    "array_witness contrast_names corpus ctc_crops experiment initial_ctc measure "
    "name_controls nbest rate_views rebind_reads recognize"
).split()


def verify_acquisition(runners: dict) -> None:
    """Verify original Git blobs and compare the active readers to their originals."""
    require(nbest.fingerprint(runners) == RUNNERS, "different_acquisition")
    # No checkout. The acquisition used another version of the Rust drivers.
    # Keep its whole source contract and extend it with transitive readers.
    current = {
        "tests-v2/voice_lab/" + module + ".py": exp.digest(exp.LAB / (module + ".py"))
        for module in READERS
    }
    require(all(runners.get(k, v) == v for k, v in current.items()), "different_reader")
    signed = sorted((runners | current).items())
    queries = "".join(f"{BASE}:{name}\n" for name, _ in signed).encode()
    batch = subprocess.run(
        ["git", "cat-file", "--batch"],
        cwd=exp.ROOT,
        env=exp.environment(),
        input=queries,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        timeout=60,
        check=True,
    )
    with io.BytesIO(batch.stdout) as blobs:
        for _, expected in signed:
            header = blobs.readline().split()
            require(
                len(header) == 3 and header[1] == b"blob", "missing_acquisition_source"
            )
            payload = blobs.read(int(header[2]))
            require(
                hashlib.sha256(payload).hexdigest() == expected
                and blobs.read(1) == b"\n",
                "different_acquisition_source",
            )
        require(not blobs.read(1), "extra_acquisition_source")


def source() -> dict:
    """Bind both implementations and require the original registration."""
    current = exp.source()
    current["acquisition_runners_sha256"] = RUNNERS
    current["acquisition_tree"] = exp.version(["git", "rev-parse", BASE + "^{tree}"])
    current["decision_tree"] = exp.version(["git", "rev-parse", "HEAD^{tree}"])
    registration = exp.version(["git", "show", f"{PROTOCOL}:{DOCUMENT}"])
    require(
        exp.version(["git", "rev-parse", PROTOCOL + "^"]) == BASE
        and (exp.ROOT / DOCUMENT)
        .read_text(encoding="utf8")
        .startswith(registration + "\n"),
        "changed_registration",
    )
    suite = exp.ROOT / "crates/nexa-brain/tests"
    files = [
        exp.ROOT / DOCUMENT,
        exp.LAB / "ARRAY_BRAIN_NATIVE.md",
        *(exp.LAB / (module + ".py") for module in READERS),
        suite / "array_brain.rs",
        *(suite / "array_brain").rglob("*.rs"),
        *(suite / "support").rglob("*.rs"),
        *(suite.parent / "src").rglob("*.rs"),
        *exp.LAB.glob("array_decisions*.py"),
    ]
    for path in files:
        require(path.is_file() and not path.is_symlink(), "missing_runner")
        current["runners"][path.relative_to(exp.ROOT).as_posix()] = exp.digest(path)
    return current


def request(event: dict, scenario: str, target: str) -> dict:
    """Build one synthetic challenge without any ASR or model substitution."""
    require(
        scenario in SCENARIOS
        and target in lab.ROOMS
        and event["room"] in lab.ROOMS
        and not (event["solo"] and (event["recovered"] or event["ambiguous"])),
        "invalid_signal",
    )
    phrase = "Nexa, apagá la luz"
    if scenario == "explicit":
        phrase += " de la cocina" if target == "cocina" else " del " + target
    elif scenario == "on":
        phrase = "Nexa, prendé la luz"
    elif scenario == "negated":
        phrase = "Nexa, no apagues la luz"
    read = dict(
        text=phrase, avg_logprob=-0.2, no_speech_prob=0.01, compression_ratio=1.0
    )
    return dict(
        schema="nexa-array-brain-v1",
        room=event["room"],
        kind=4 if event["recovered"] else 1,
        solo=event["solo"],
        ambiguous=event["ambiguous"],
        score=0.85,
        rms=0.04,
        samples=32000,
        shadow="",
        leading_speech_cut=False,
        initial_on=scenario != "on",
        command_tail=scenario if scenario in ("continued", "unknown") else "quiet",
        reads=[read, read.copy()],
    )


@dataclass
class Ledger:
    """Every occurrence references one exact entry per publication and reading."""

    inputs: dict[str, dict] = field(default_factory=dict)
    rows: list[dict] = field(default_factory=list)
    _by_input: dict[str, str] = field(default_factory=dict)

    def register(self, event: dict, scenario: str, target: str) -> str:
        """Deduplicate the full payload, including recovery, state, script and tail."""
        payload = request(event, scenario, target)
        key = score.key(payload)
        if key not in self._by_input:
            require(len(self.inputs) < MAX_INPUTS, "too_many_unique_inputs")
            uid = f"array-{len(self.inputs)+1:03}"
            self._by_input[key] = uid
            self.inputs[uid] = payload | dict(id=uid)
        return self._by_input[key]

    def add(
        self, variant: str, index: int, trial: dict, arm: str, row: dict, info: dict
    ) -> None:
        """Revoke clarity only for a single, previously clear candidate."""
        kind = lab.TARGETS[trial["profile"]][0]
        events = row["observed"]["publications"]
        target = lab.ROOMS[trial["rotation"]]
        require(
            kind == row["kind"]
            and (kind != "source" or row["origin"] == target)
            and sorted(event["room"] for event in events) == row["winners"],
            "changed_origin",
        )
        changed = info["before"] != info["after"]
        if changed:
            require(
                len(events) == 1
                and not events[0]["ambiguous"]
                and info["before"] == row["result"] + "_clear"
                and info["after"] == row["result"] + "_vetoed",
                "not_a_veto",
            )
        versions = {}
        for version in VERSIONS:
            current = events
            if changed and version == "persistence":
                current = [events[0] | dict(ambiguous=True, solo=False)]
            versions[version] = {
                case: [self.register(e, case, target) for e in current]
                for case in SCENARIOS
            }
        self.rows.append(
            dict(
                variant=variant,
                index=index,
                arm=arm,
                sample=trial["sample"],
                profile=trial["profile"],
                rotation=trial["rotation"],
                order=trial["order"],
                kind=kind,
                origin=target if kind == "source" else None,
                explicit_room=target,
                winners=row["winners"],
                veto=changed,
                evidence=info,
                versions=versions,
            )
        )


def _receipts(root: Path, matrix: dict, plan: dict) -> None:
    native = grid.transport(plan)
    require(
        root.is_dir()
        and not root.is_symlink()
        and all(
            original._pins(root / stage, native) == matrix["pins"][stage]
            for stage in original.STAGES
        ),
        "changed_array_receipts",
    )


def _append(ledger: Ledger, variant: str, root: Path, plan: dict, matrix: dict) -> None:
    _receipts(root, matrix, plan)
    require(
        matrix["plan_sha256"] == nbest.fingerprint(plan)
        and matrix["aliases"]
        == {s["id"]: slot for s, slot in zip(plan["samples"], grid.SLOTS, strict=True)},
        "different_transport",
    )
    collect = original.Collector()
    reference = original._reopen(root / "primary", plan, None, collect)
    paired = original._reopen(root / "paired", plan, reference, collect)
    require(
        same(original.grade(plan, paired, collect), matrix["summary"]),
        "changed_array_grade",
    )
    for index, (trial, result) in enumerate(
        zip(plan["trials"], paired["results"], strict=True)
    ):
        for arm in probe.ARMS:
            row = result["arms"][arm]
            info, _ = score.assess(
                row, collect.clips[index][arm], collect.series[index][arm]
            )
            ledger.add(variant, index, trial, arm, row, info)


def recover(bank: Path, tuning: Path, directory: Path, pin: str) -> tuple[Ledger, dict]:
    """Recompute the original four grades, including a valid negative result."""
    require(
        not directory.is_symlink()
        and directory.is_dir()
        and original.engine.SHA.fullmatch(pin),
        "unregistered_validation",
    )
    archive = tune.checked(directory / "run.json", pin)
    grid.verify_tuning(tuning)
    prior = archive["source"]
    verify_acquisition(prior["runners"])
    require(
        prior["git"] == BASE
        and prior["dirty"] is False
        and nbest.fingerprint(prior["runners"]) == RUNNERS
        and archive["schema"] == original.SCHEMA
        and archive["preregistration"] == grid.PROTOCOL
        and archive["tuning_sha256"] == grid.TUNING
        and archive["reuse_sha256"] is None
        and archive["recovery"] == "pair"
        and all(
            archive[k] is False
            for k in (
                "actions_measured",
                "asr_measured",
                "service_latency_measured",
                "production_authorized_by_report",
                "rollout_eligible",
            )
        )
        and same(grid.model_pins(), archive["models"])
        and same(grid.plans(bank), archive["inputs"])
        and same(original.decision(archive["matrices"]), archive["decision"]),
        "different_array_context",
    )
    ledger = Ledger()
    for variant in grid.VARIANTS:
        _append(
            ledger,
            variant,
            directory / variant,
            archive["inputs"]["plans"][variant],
            archive["matrices"][variant],
        )
    require(
        len(ledger.rows) == len(probe.ARMS) * len(grid.VARIANTS) * grid.TRIALS,
        "incomplete_elections",
    )
    return ledger, archive


def check_after(
    bank: Path, tuning: Path, directory: Path, pin: str, archive: dict
) -> None:
    """Detect changes to raw receipts, source banks or reports during simulation."""
    verify_acquisition(archive["source"]["runners"])
    require(
        exp.digest(directory / "run.json") == pin
        and exp.digest(tuning) == grid.TUNING
        and same(grid.plans(bank), archive["inputs"]),
        "changed_array_inputs",
    )
    for variant in grid.VARIANTS:
        _receipts(
            directory / variant,
            archive["matrices"][variant],
            archive["inputs"]["plans"][variant],
        )
