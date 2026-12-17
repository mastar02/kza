"""GR5. Restore the exact published BA15 intervals, never arbitrary audio."""

from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import addressed_inputs as inputs
import addressed_reads as reads
import addressed_run as acquisition
import endpoint_reads as ep
import experiment as exp
import granite_cpu as cpu
import granite_score as score
import profile_stage as stage
from experiment import require
from hybrid_run import encode, sha

PLAN = "4d2968af8dc75acc01f4e76b2274d2fc3558e3f507224a68705d022f3d18ca7d"
PRODUCER = "a70ef0dbfab586548968802f1de43fabfc4a1bb3"
READS = dict(
    forward="e4c52d3ee1361694a5c4f0ab57bed8202d8361eec029399a50b70106663a2bc3",
    reverse="19e6c44c66b420fd20497fbd28ae72f43bb812905a3b7a5f4e12f3a9cbd90370",
    replay="d34572bde6409f910d731030455588c00a03543d54c7c7b5aceeda2c82bb3bdb",
    identity="f467c4a1755bfc765b48f2bfe6fb3ba044ace52c85070b786b0e1cc5595aa1e4",
)
SUMMARY = "b99c1836dbeea472d63755b33ed1ba6ebead1c785bf759cfaff2f59d06bafe53"
INTERVALS = "9eddf90504f562f790904820b0d8c4725bbe046922337fe4f4082a9f0fc253cb"
COUNT = 521


def source(*, seq=None, vx=None):
    require(seq is None or vx is None, "granite_modes")
    lab = Path(__file__).resolve().parent
    root = lab.parents[1]
    require(
        lab != exp.LAB
        and all(
            Path(m.__file__).resolve().parent == exp.LAB
            for m in (inputs, reads, acquisition, ep, stage)
        )
        and all(Path(m.__file__).resolve().parent == lab for m in (cpu, score))
        and exp.source()["git"] == PRODUCER,
        "gr5_paths",
    )

    def git(*args):
        return exp.version(["git", "-C", str(root), *args])

    ref = git("rev-parse", "--verify", "HEAD")
    require(
        len(ref) == 40 and not git("status", "--porcelain", "--untracked-files=all"),
        "gr5_checkout",
    )
    files = {}
    extra = ()
    if seq is not None:
        require(Path(seq.__file__).resolve() == lab / "granite_seq.py", "gb52_location")
        extra = ("granite_seq.py", "GRANITE_SEQ.md")
    elif vx is not None:
        require(
            Path(vx.__file__).resolve() == lab / "voxtral_realtime.py", "vx52_location"
        )
        extra = ("voxtral_realtime.py", "VOXTRAL_REALTIME.md")
    for name in (
        "GRANITE_CTC.md",
        "granite_inputs.py",
        "granite_cpu.py",
        "granite_score.py",
        "granite_run.py",
        "granite_cli.py",
        *extra,
    ):
        path = lab / name
        rel = path.relative_to(root).as_posix()
        require(
            path.is_file()
            and not path.is_symlink()
            and git("hash-object", "--", rel) == git("rev-parse", ref + ":" + rel),
            "gr5_source",
        )
        files[name] = exp.digest(path)
    require(files["GRANITE_CTC.md"] == PLAN, "gr5_protocol")
    if seq is not None:
        require(files["GRANITE_SEQ.md"] == seq.PLAN, "gb52_protocol")
    elif vx is not None:
        require(files["VOXTRAL_REALTIME.md"] == vx.PLAN, "vx52_protocol")
    return dict(acquisition=PRODUCER, analysis=ref, files=files)


@dataclass
class Bank:
    batch: tuple
    pcm: list
    keys: list
    slots: dict
    prior: list

    def identity(self):
        return dict(
            reads=READS,
            summary=SUMMARY,
            frames_sha256=INTERVALS,
            intervals=len(self.keys),
            frames=sum(len(samples) // cpu.STEP for samples in self.pcm),
            publications={arm: len(ids) for arm, ids in self.slots.items()},
            blockers=self.prior,
        )


def inventory(root):
    stage.private(root, folder=True)
    # Reuse the acquisition's full symmetric check, not a guessed mapping
    # from order, duration or file names to the text in a different arm.
    batch, body, prior = acquisition._score(SimpleNamespace(root=root, **READS))
    require(sha(body) == SUMMARY, "gr5_summary")
    acquisition._bound(root, body, SUMMARY)
    cases, runs, _ = batch
    pcm, keys, catalog = [], [], {}
    slots = {a: {} for a in runs}
    for k, case in cases.items():
        signal = None
        for arm, events in runs.items():
            clips = events[k]["clips"]
            if not clips:
                continue
            (clip,) = clips
            if signal is None:
                raw = stage.locked(root / inputs.BANK / (k + ".wav"), case["sha256"])
                signal = ep.pcm(raw, case)
            a, b = clip["start"], clip["end"]
            require(0 <= a < b <= len(signal) and (b - a) % cpu.STEP == 0, "gr5_bounds")
            key = (k, a, b)
            if key not in catalog:
                catalog[key] = len(pcm)
                view = signal[a:b].copy()
                keys.append(sha(view))
                pcm.append(view)
            slots[arm][k] = catalog[key]
    require(
        len(keys) == len(set(keys)) == COUNT
        and sha(encode([[*key, keys[i]] for key, i in catalog.items()])) == INTERVALS,
        "gr5_inventory",
    )
    return Bank(batch, pcm, keys, slots, prior)
