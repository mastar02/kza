"""VD54-E. Materialize the same blind synthetic WAVs in two exact read orders."""

from collections import Counter
import os
from pathlib import Path
import sys

import numpy as np

import experiment as exp
from experiment import Invalid, require
from hybrid_run import encode, sha
import profile_stage as stage
import voice_design_bank as bank

FOLDER = "vd54-adapter"
INDEX = "index.json"
MANIFEST = "manifest.jsonl"
ORDERS = ("forward", "reverse")
SLOTS = 480


def label(i: int) -> str:
    """The alias belongs to the canonical VD54-D slot, including failed slots."""
    require(type(i) is int and 0 <= i < SLOTS, "vd54e_slot")
    return f"blind-vd54-{i:03d}"


def _recipe(pins, bank_pin):
    return dict(
        schema="nexa-synthetic-vd54-adapter-v1",
        synthetic_only=True,
        production_authorized_by_report=False,
        physical_actions_measured=False,
        native_indices=pins,
        bank=bank_pin,
        bank_recipe=sha(encode(bank._recipe(pins))),
        source={
            path: exp.digest(exp.ROOT / path)
            for path in (
                "tests-v2/voice_lab/voice_design_adapter.py",
                "tests-v2/voice_lab/VOICE_DESIGN_ADAPTER.md",
                "crates/nexa-audiod/tests/voice_lab.rs",
            )
        },
    )


def _plan(root, rows, recipe):
    folder = root / bank.FOLDER
    data = stage.record(stage.locked(folder / bank.INDEX, recipe["bank"]), "vd54e_bank")
    require(len(rows) == len(data["rows"]) == SLOTS, "vd54e_population")
    entries, lines, waves = [], [], {}
    for i, (case, native_order, profile, samples, marks) in enumerate(rows):
        name = label(i)
        require(
            encode(dict(id=case["id"], order=native_order, marks=marks))
            == encode(data["rows"][i])
            and profile == marks["profile"]
            and (samples is not None) == (marks["status"] == "ok"),
            "vd54e_binding",
        )
        entries.append(
            dict(
                slot=i,
                id=name,
                status=marks["status"],
                native_status=marks["native_status"],
                samples=marks["samples"],
                sha256=marks["sha256"],
                pcm_sha256=marks["pcm_sha256"],
            )
        )
        if samples is None:
            continue
        require(
            samples.dtype == np.float32
            and samples.shape == (marks["samples"],)
            and samples.size > 0
            and samples.size % 1280 == 0,
            "vd54e_frame",
        )
        # cases_from needs exactly these five fields. Never pass a case or marks.
        lines.append(
            encode(
                dict(
                    schema="nexa-synthetic-v1",
                    split="blind",
                    id=name,
                    sha256=marks["sha256"],
                    samples=samples.size,
                )
            )
        )
        waves[name + ".wav"] = (folder / marks["wav"], marks["sha256"], samples)

    manifests = {"forward": b"".join(lines), "reverse": b"".join(reversed(lines))}
    index = encode(
        dict(
            **recipe,
            counts=dict(
                slots=SLOTS,
                readable=len(waves),
                skipped=SLOTS - len(waves),
                status=Counter(row["status"] for row in entries),
            ),
            manifests={k: sha(body) for k, body in manifests.items()},
            rows=entries,
        )
    )
    return index, manifests, waves


def _snapshot(folder):
    def stamp(path, directory=False):
        s = stage.private(path, folder=directory)
        return s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns

    before = stamp(folder, True)
    require({p.name for p in folder.iterdir()} == {INDEX, *ORDERS}, "vd54e_inventory")
    index = stamp(folder / INDEX)
    children = {k: bank._snapshot(folder / k) for k in ORDERS}
    require(before == stamp(folder, True), "vd54e_changed")
    return before, index, children


def _write(folder, index, manifests, waves):
    for order, body in manifests.items():
        (folder / order).mkdir(mode=0o700)
        stage.publish(folder / order / MANIFEST, body)
    for name, (source, digest, _) in waves.items():
        # Copy once per order, without re-encoding or sharing a writable inode.
        wav = stage.locked(source, digest)
        for order in ORDERS:
            stage.publish(folder / order / name, wav)
    stage.publish(folder / INDEX, index)


def _check(folder, index, manifests, waves, before):
    require(stage.locked(folder / INDEX, sha(index)) == index, "vd54e_index")
    _, _, schedules = before
    for order, body in manifests.items():
        _, files = schedules[order]
        require(files.keys() == {MANIFEST, *waves}, "vd54e_inventory")
        path = folder / order / MANIFEST
        if body:
            require(stage.locked(path) == body, "vd54e_manifest")
        else:
            # locked() deliberately disallows empty files. Only a fully failed
            # bank has a zero-byte manifest and no corresponding Rust run.
            require(stage.private(path).st_size == 0, "vd54e_empty")
    for name, (source, digest, samples) in waves.items():
        wav = stage.locked(source, digest)
        require(np.array_equal(bank._decode(wav[44:]), samples), "vd54e_pcm")
        for order in ORDERS:
            require(stage.locked(folder / order / name, digest) == wav, "vd54e_wav")
    require(before == _snapshot(folder), "vd54e_changed")


def _adapter(root, forward, reverse, bank_pin, verify):
    location = stage.private(root, folder=True)
    pins = dict(forward=bank._pin(forward), reverse=bank._pin(reverse))
    bank._pin(bank_pin)
    out = root / FOLDER
    if verify is None:
        require(not os.path.lexists(out), "vd54e_exists")
    else:
        bank._pin(verify)
        prior = _snapshot(out)
        stage.locked(out / INDEX, verify)

    def sources():
        require(
            os.path.samestat(location, stage.private(root, folder=True)), "vd54e_root"
        )
        return (
            _recipe(pins, bank_pin),
            bank._snapshot(root / bank.FOLDER),
            [bank._snapshot(bank.native._path(root, k)) for k in ORDERS],
        )

    before = sources()
    rows = bank.load(root, forward, reverse, bank_pin)
    index, manifests, waves = _plan(root, rows, before[0])
    pin = sha(index)
    require(before == sources(), "vd54e_changed")
    if verify is None:
        with stage.pending(root, out) as tmp:
            _write(tmp, index, manifests, waves)
            _check(tmp, index, manifests, waves, _snapshot(tmp))
            require(before == sources(), "vd54e_changed")
        prior = _snapshot(out)
    else:
        require(pin == verify, "vd54e_rebuild")
    _check(out, index, manifests, waves, prior)
    require(before == sources(), "vd54e_changed")
    return pin, rows


def prepare(root: Path, forward: str, reverse: str, bank_pin: str, verify=None) -> str:
    """Create once, or require both existing orders to match the external pin."""
    return _adapter(root, forward, reverse, bank_pin, verify)[0]


def load(
    root: Path, forward: str, reverse: str, bank_pin: str, pin: str, order="forward"
) -> list:
    """Return all original VD54-D tuples in the specified read order."""
    require(type(order) is str and order in ORDERS, "vd54e_order")
    rows = _adapter(root, forward, reverse, bank_pin, bank._pin(pin))[1]
    return rows if order == "forward" else rows[::-1]


def main(argv=None):
    p = exp.Parser(description=__doc__, allow_abbrev=False)
    p.add_argument("root", type=Path)
    p.add_argument("--forward", required=True)
    p.add_argument("--reverse", required=True)
    p.add_argument("--bank", required=True)
    p.add_argument("--verify")
    a = p.parse_args(argv)
    try:
        pin = prepare(a.root, a.forward, a.reverse, a.bank, a.verify)
    except (
        Invalid,
        OSError,
        KeyError,
        TypeError,
        ValueError,
        OverflowError,
        RecursionError,
    ):
        print("VD54-E invalid", file=sys.stderr)
        return 2
    print(pin)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
