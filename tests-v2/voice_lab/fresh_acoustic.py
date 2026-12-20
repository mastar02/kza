"""VD86-A. Sealed, blind synthetic inputs. No ASR labels or real recordings."""

from collections import Counter
import os
from pathlib import Path
import sys

import experiment as exp
from experiment import Invalid, require
import fresh_synthesis as native
import fresh_waves as synth
from hybrid_run import encode, sha
import profile_stage as store
import voice_design_adapter as blind
import voice_design_bank as bank

FOLDER = "vd86-adapter"
ORDERS = ("forward", "reverse")
SLOTS = 1536
INDEX = "index.json"
MANIFEST = "manifest.jsonl"


def label(i):
    require(type(i) is int and 0 <= i < SLOTS, "vd86a_alias")
    return f"blind-vd86-{i:04d}"


def _sources(root, location, pins):
    require(
        os.path.samestat(location, store.private(root, folder=True))
        and (ORDERS, INDEX, MANIFEST) == (blind.ORDERS, blind.INDEX, blind.MANIFEST),
        "vd86a_root",
    )
    paths = [
        "tests-v2/voice_lab/" + f + ".py"
        for f in (
            "fresh_matrix",
            "fresh_synthesis",
            "fresh_mix",
            "fresh_waves",
            "fresh_acoustic",
            "voice_design_run",
            "voice_design_mix",
            "voice_design_bank",
            "voice_design_adapter",
        )
    ]
    paths.append("crates/nexa-audiod/tests/voice_lab.rs")
    recipe = dict(
        schema="nexa-synthetic-vd86-adapter-v1",
        synthetic_only=True,
        production_authorized_by_report=False,
        physical_actions_measured=False,
        matrix=native.MATRIX,
        native_indices=pins,
        source={path: exp.digest(exp.ROOT / path) for path in paths},
    )
    return recipe, [bank._snapshot(native._path(root, k)) for k in ORDERS]


def _exact(path, body, create):
    if create:
        store.publish(path, body)
    if body:
        require(store.locked(path) == body, "vd86a_bytes")
    else:
        # Both manifests must be empty if no signal survived. No Rust run then.
        require(store.private(path).st_size == 0, "vd86a_empty")


def _materialize(folder, recipe, rows, signature, create, collect):
    """Stream two separate files per readable slot. Never retry a failed mix."""
    if create:
        for k in ORDERS:
            (folder / k).mkdir(mode=0o700)
    entries, lines, slots = [], [], []
    files = {}
    for i, (case, marks, wav) in enumerate(synth.waves(rows)):
        name = label(i)
        require(
            marks["slot"] == i and (marks["status"] == "ok") == (wav is not None),
            "vd86a_slot",
        )
        entries.append(dict(id=name, source=case["id"], marks=marks))
        if collect:
            pcm = None if wav is None else bank._decode(wav[44:])
            if pcm is not None:
                pcm.setflags(write=False)
            slots.append((case, marks, pcm))
        if wav is None:
            continue
        require(sha(wav) == marks["sha256"], "vd86a_digest")
        filename = name + ".wav"
        files[filename] = marks["sha256"]
        for k in ORDERS:
            _exact(folder / k / filename, wav, create)
        # Rust receives only the five canonical fields. A repeated signal from
        # another slot still has its own index, manifest row and physical file.
        lines.append(
            encode(
                dict(
                    schema="nexa-synthetic-v1",
                    split="blind",
                    id=name,
                    sha256=marks["sha256"],
                    samples=marks["samples"],
                )
            )
        )
    require(len(entries) == SLOTS and len(files) == len(lines), "vd86a_grid")
    hashes = {}
    for k, ordering in zip(ORDERS, (lines, reversed(lines)), strict=True):
        body = b"".join(ordering)
        hashes[k] = sha(body)
        _exact(folder / k / MANIFEST, body, create)
    index = encode(
        dict(
            **recipe,
            paired=signature,
            counts=dict(
                slots=SLOTS,
                readable=len(lines),
                skipped=SLOTS - len(lines),
                status=Counter(r["marks"]["status"] for r in entries),
            ),
            manifests=hashes,
            rows=entries,
        )
    )
    _exact(folder / INDEX, index, create)
    return sha(index), slots, files, hashes


def _inventory(snapshot, names):
    require(all(snapshot[2][k][1].keys() == names for k in ORDERS), "vd86a_files")


def _bank(root, forward, reverse, verify, collect):
    location = store.private(root, folder=True)
    pins = dict(forward=bank._pin(forward), reverse=bank._pin(reverse))
    out = root / FOLDER
    if verify is None:
        require(not os.path.lexists(out), "vd86a_exists")
    else:
        bank._pin(verify)
        before = blind._snapshot(out)
        store.locked(out / INDEX, verify)

    sources = _sources(root, location, pins)
    rows, signature = native.paired(root, forward, reverse)
    require(sources == _sources(root, location, pins), "vd86a_moved")
    if verify is not None:
        pin, slots, files, _ = _materialize(
            out, sources[0], rows, signature, False, collect
        )
        require(pin == verify and before == blind._snapshot(out), "vd86a_rebuild")
        _inventory(before, {MANIFEST, *files})
    else:
        with store.pending(root, out) as tmp:
            pin, slots, files, manifests = _materialize(
                tmp, sources[0], rows, signature, True, False
            )
            before = blind._snapshot(tmp)
            _inventory(before, {MANIFEST, *files})
            # The early WAVs may have been written minutes before the last
            # one. Recheck all bytes under a single inventory before rename.
            store.locked(tmp / INDEX, pin)
            for k in ORDERS:
                if files:
                    store.locked(tmp / k / MANIFEST, manifests[k])
                else:
                    _exact(tmp / k / MANIFEST, b"", False)
                for name, digest in files.items():
                    store.locked(tmp / k / name, digest)
            require(before == blind._snapshot(tmp), "vd86a_changed")
            require(sources == _sources(root, location, pins), "vd86a_moved")
        # Renaming changes ctime of the top folder, never the index or children.
        after = blind._snapshot(out)
        require(
            before[0][:2] == after[0][:2] and before[1:] == after[1:], "vd86a_publish"
        )
    require(sources == _sources(root, location, pins), "vd86a_moved")
    return pin, slots


def prepare(root: Path, forward: str, reverse: str, verify=None) -> str:
    """Install once, or reproduce every byte against an external seal."""
    return _bank(root, forward, reverse, verify, False)[0]


def load(root: Path, forward: str, reverse: str, pin: str) -> list:
    """Authenticate both schedules. Return every slot, even missing ones."""
    return _bank(root, forward, reverse, bank._pin(pin), True)[1]


def main(argv=None):
    p = exp.Parser(description=__doc__, allow_abbrev=False)
    p.add_argument("root", type=Path)
    p.add_argument("--forward", required=True)
    p.add_argument("--reverse", required=True)
    p.add_argument("--verify")
    a = p.parse_args(argv)
    try:
        pin = prepare(a.root, a.forward, a.reverse, a.verify)
    except (
        Invalid,
        OSError,
        KeyError,
        TypeError,
        ValueError,
        OverflowError,
        RecursionError,
    ):
        print("VD86-A invalid", file=sys.stderr)
        return 2
    print(pin)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
