"""Fixed synthetic acquisitions, administrative SHA manifests and source clocks."""

import re
from pathlib import Path

import bridge_proof_inputs as native
import experiment as exp
import flow_pairs_inputs as pairs
import island_reads_inputs as files
import paced_tail as tail
import pair_failure_inputs as audit
import rebind_reads as binder
import session_inputs
from ablate_transcript import fingerprint
from experiment import require
from paired_brain_io import lines

SPLITS = ("tune", "guard", "holdout", "pairs")
REVISIONS = {
    "base": "7810e9b24e9b790b1ad163e628e3e95975b4a3a1",
    "variant": "afca028888e6546826956d73cc2944ced3f2d280",
}
DESIGN = "8139cfa4e0491fb70bae7116ed40937b4baeaed5c7baef38b17add0d07443369"
CACHE = {
    "tune": "bf04c1b58835283fb2e5898f8bc898c0ccdd9272b1a77201f1fec11ed5126246",
    "guard": "dc7d95751a90c2ec4ee28b3bcbff9c751c9d19cb7e176b9dd4019f89a15d5dde",
    "holdout": "567af3f06d781237a154c8f6a3d89c8718750ca1711eb3655fa6dffa7cff55ae",
    "pairs": tail.CACHE,
}
REFERENCE = {
    "cur.jsonl": "7e27d0ff09dac7bcfece50fa1badb20c29ff63f5d79c03f456e746102b5c81aa",
    "cur.jsonl.cache.json": "e8539683cfd6972cb2d8107a6a6c4373612044b966a4dc6809b129f985811c7e",
}
MODELS = {
    "vad": {
        "sha256": "1a153a22f4509e292a94e67d6f9b85e8deb25b4988682b7e174c65279d8788e3"
    },
    "onnxruntime": {
        "sha256": "12e097b0705253189cd2cde73a091febefb7348edcfe606cd54aec010a4bab2b"
    },
}
ARCH = "x86_64"
COLUMNS = set(
    "schema mode cases frames capture_sha256 cache_sha256 requested stored policy trace_wake_timing recorded_wake_sum_ms replay_lookup_sum_ms pipeline_wall_sum_ms parakeet".split()
)


def source():
    state = audit.source()
    for name in ("rise_compare.py", "rise_compare_inputs.py", "rise_compare_score.py"):
        path = exp.LAB / name
        require(path.is_file() and not path.is_symlink(), "missing_reader")
        state["runners"][path.relative_to(exp.ROOT).as_posix()] = exp.digest(path)
    require(state["dirty"] is False, "dirty_source")
    return state


def _manifest(root, split, pin):
    """The supplied digest binds the bytes. Only locally constructed paths are read."""
    path = root / (split + ".pins")
    require(audit.SHA.fullmatch(pin), "bad_manifest_pin")
    native.check_pins({path: pin})
    names = [split + ".jsonl", split + ".jsonl.cache.json"]
    if split == "pairs":
        names.append("pairs.jsonl.tails.jsonl")
    raw = path.read_bytes()
    require(raw.endswith(b"\n") and b"\r" not in raw, "invalid_pin_file")
    result = {path: pin}
    for name, line in zip(names, raw[:-1].split(b"\n"), strict=True):
        match = re.fullmatch(r"([a-f0-9]{64})  (/[^\s\\]+)", line.decode("utf8"))
        expected = root / name
        require(
            match
            and match[2] in (str(expected.absolute()), str(root.resolve() / name)),
            "different_pin_path",
        )
        result[expected] = match[1]
    native.check_pins(result)
    return result


def acquire(args, pins):
    declared = {}
    for arm, revision in REVISIONS.items():
        root = getattr(args, arm)
        path = root / "commit"
        require(not path.is_symlink() and exp.outside(path).is_file(), "no_commit")
        stamp = exp.digest(path)
        require(
            path.read_bytes() in (revision.encode(), (revision + "\n").encode()),
            "wrong_revision",
        )
        entries = {path: stamp}
        for split, pin in zip(SPLITS, getattr(args, arm + "_pins"), strict=True):
            entries.update(_manifest(root, split, pin))
        files.merge_pins(pins, entries.items())
        declared[arm] = dict(
            git=revision, files={p.name: sha for p, sha in entries.items()}
        )
    if args.reference:
        bound = {args.reference / k: v for k, v in REFERENCE.items()}
        native.check_pins(bound)
        files.merge_pins(pins, bound.items())
        declared["reference"] = dict(files=REFERENCE)
    return declared


def bank(root, split, pins):
    if split == "pairs":
        bound = {
            root / "run.json": tail.BANK,
            root / "manifest.jsonl": pairs.MANIFEST,
            root / "zones.jsonl": pairs.ZONES,
        }
        native.check_pins(bound)
        manifest, zones = session_inputs.grid(root, bound)
    else:
        bound = {root / "manifest.jsonl": binder.BANKS[split]}
        native.check_pins(bound)
        manifest, info = exp.validate_bank(root)
        require(
            info["split"] == split and info["manifest_sha256"] == binder.BANKS[split],
            "bank_identity",
        )
        bound.update({root / (k + ".wav"): c["sha256"] for k, c in manifest.items()})
        zones = {
            k: dict(kind="request" if c["request"] else "control", zones=[c])
            for k, c in manifest.items()
        }
    files.merge_pins(pins, bound.items())
    return manifest, zones


def stream(path, split, manifest, pins, src, *, reference=False):
    paired = split == "pairs"
    side = pairs.read_side(path, pins)
    require(
        set(side) == COLUMNS | ({"source_clock"} if paired else set())
        and side["cache_sha256"] == CACHE[split],
        "wrong_policy_or_archive",
    )
    events = dict(zip(manifest, lines(path), strict=True))
    require(all(k == e["id"] for k, e in events.items()), "changed_id")
    native.validate_events(events, manifest)
    recipe = dict(
        capture=dict(
            threshold=0.4, primary_only=False, custom_wake=False, probe_min=None
        ),
        bank=dict(manifest_sha256=pairs.MANIFEST if paired else binder.BANKS[split]),
        dependencies=dict(arch=ARCH),
        models=MODELS,
    )
    binder.check_cache(side, recipe, src, events, pins[path])
    clock = pairs.source_clock(side, events)
    require(paired is (clock is not None), "wrong_clock")
    observations = {}
    info = dict(
        policy=side["policy"],
        cache_sha256=side["cache_sha256"],
        key_sha256=fingerprint(side["stored"]),
        cases=side["cases"],
        frames=side["frames"],
        clock=clock,
    )
    if paired and not reference:
        observations = {
            key: tail.observations(observation, event)
            for (key, event), observation in zip(
                events.items(), lines(Path(str(path) + ".tails.jsonl")), strict=True
            )
        }
        info["minimum_wall_us"] = tail.window_bound(path, pins, observations)
        info["tail"] = tail.score.moments(
            [s for group in observations.values() for s in group]
        )
    return events, observations, info
