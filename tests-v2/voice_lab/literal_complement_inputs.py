"""WN15-I. Bind LP5's unmodified forward/reverse deliveries to FJ1, in memory."""

import ast
from dataclasses import astuple, replace
from pathlib import Path
import sys

import numpy as np

import experiment as exp
from experiment import require
from hybrid_run import encode, sha
import journey_crops as crops
import late_prefix_run as lp5
from literal_complement import Bank, Wave
import wake_literal_score as wn9

_PLAN = "2e2c82f6b14f79b5e2e3c14ce127108eb8cbfb11ebfaa46d5890e30b24df0366"


def source() -> str:
    """Local Python import closure, independent of Git and other WN15 readers."""
    here = Path(__file__)
    lab = here.resolve().parent
    plan = lab / "LITERAL_COMPLEMENT.md"
    require(
        lab == exp.LAB and not plan.is_symlink() and exp.digest(plan) == _PLAN,
        "wn15_plan",
    )
    # Include imports of constants and functions too. Using sys.modules alone
    # would bind unrelated callers, and miss deferred imports in the scorers.
    files = {p.stem: p for p in lab.glob("*.py")}
    pending = {here.stem}
    paths = {}
    while pending:
        name = pending.pop()
        path = files[name]
        loaded = sys.modules.get(name)
        require(
            path.is_file()
            and not path.is_symlink()
            and (loaded is None or Path(loaded.__file__) == path),
            "wn15_module",
        )
        raw = path.read_bytes()
        paths[name] = sha(raw)
        for node in ast.walk(ast.parse(raw)):
            if isinstance(node, ast.Import):
                pending.update(
                    i.name
                    for i in node.names
                    if i.name in files and i.name not in paths
                )
            elif (
                isinstance(node, ast.ImportFrom)
                and node.module in files
                and node.module not in paths
            ):
                pending.add(node.module)
    return sha(encode(dict(plan=_PLAN, modules=paths)))


def _extract(root, c, triple, index, found):
    row, item, w = triple
    events = row["events"]
    sig = item["signal"]
    pub = next(
        (
            e["body"]
            for e in events
            if e["event"] == "publication"
            and e["body"]["kind"] in lp5.paired.signal.COMMANDS
        ),
        {},
    )
    # LP5 verifies COMMAND options and client/server joins in all four legs.
    # No later read, padded retry or recognizer result can repair the first.
    first = lp5.paired._first_read(c, events, sig, pub)
    expected, goal, control = wn9._reference("fj1", c)
    require(
        row["case"]["id"] == w["id"] == c["id"]
        and row["case"]["scene"] == "solo"
        and (first is None or type(first) is str),
        "wn15_identity",
    )
    status, key = "unpublished", None
    if pub:
        tracks = crops._tracks(root, c, "solo")
        interval = crops._match(c, pub, tracks)
        require(
            interval["status"] == w["status"]
            and interval["complete"] is sig["coverage"]
            and (pub["pcm_sha256"], pub["samples"]) == (w["pcm_sha256"], w["samples"]),
            "wn15_location",
        )
        status = "unlocated"
        if interval["status"] == "unique":
            track, delay = tracks[pub["room"]]
            a, b = interval["begin"], interval["end"]
            require(
                pub["room"] == c["room"] == "escritorio"
                and delay == 0
                and (a, b) == (w["begin"], w["end"])
                and 0 <= a < b <= c["samples"] == len(track)
                and b - a == pub["samples"]
                and (a <= c["onset"] and c["end"] <= b) is interval["complete"]
                and track.dtype == np.dtype("<f4")
                and track.ndim == 1,
                "wn15_interval",
            )
            clip = track[a:b]
            lp5.residual.pcm_units(clip)
            key = pub["pcm_sha256"], pub["samples"]
            require(sha(clip) == key[0], "wn15_pcm")
            # Store only the slice, not its whole backing WAV. An immutable
            # byte owner also prevents setflags(write=True) between replicas.
            raw = clip.tobytes()
            require(found.setdefault(key, raw) == raw, "wn15_collision")
            status = "complete" if interval["complete"] else "partial"
    else:
        require(w["status"] == lp5.onset._MISSING and first is None, "wn15_absent")
    wave = Wave(
        index,
        expected,
        goal is not None,
        control is not None,
        status,
        pub.get("leading_speech_cut", False),
        pub.get("samples", 0),
        pub.get("pcm_sha256"),
        first,
        None,
    )
    return wave, key


def _materialize(root, cases, data, n, previous=None):
    arms = lp5.ARMS[: lp5.LENGTHS.index(n) + 1]
    selected = [(i, c) for i, c in enumerate(cases.values()) if c["cohort"] in arms]
    # During recheck, compare each regenerated crop against the immutable
    # original owner without retaining a second bank of PCM. Never derive
    # the schedule from these keys: a slot missing on replay must disappear.
    found = (
        {}
        if previous is None
        else {k: x.base for k, x in zip(previous.slots, previous.pcm, strict=True)}
    )
    orders = []
    for lane in ("af", "ar"):
        rows = {t[2]["id"]: t for t in data[lane]}
        require(
            len(rows) == len(data[lane]) == len(selected)
            and rows.keys() == {c["id"] for _, c in selected},
            "wn15_population",
        )
        orders.append([_extract(root, c, rows[c["id"]], i, found) for i, c in selected])
    slots = sorted({k for order in orders for _, k in order if k is not None})
    ids = {key: i for i, key in enumerate(slots)}
    forward, reverse = (
        [replace(w, slot=None if k is None else ids[k]) for w, k in order]
        for order in orders
    )
    return Bank(
        forward,
        reverse,
        slots,
        [np.frombuffer(found[k], dtype="<f4") for k in slots],
        "",
    )


def _seal(origin, specs, cases, bank):
    # No plaintext is emitted. The input pins include both unmeasured B legs.
    return sha(
        encode(
            dict(
                schema="wn15-fj1-v1",
                source=origin,
                producer=lp5.PRODUCER,
                acquisition=lp5.SOURCE,
                matrix=lp5.src.MATRIX,
                cases=sha(encode(list(cases.items()))),
                bundles=specs,
                slots=bank.slots,
                forward=[astuple(w) for w in bank.forward],
                reverse=[astuple(w) for w in bank.reverse],
            )
        )
    )


def _stamps(root, specs):
    return [lp5.pool._stamp(root / ("lp5-" + name)) for name, _ in specs]


def _read(root, blocks, previous):
    with lp5.journey_run._evidence():
        specs = lp5._specs(blocks)
        origin = source()
        cases = lp5.src.bank(root)
        before = _stamps(root, specs)
        data, _ = lp5._collect(root, cases, specs)
        lp5._analysis(root, cases, data, len(specs))
        bank = _materialize(root, cases, data, len(specs), previous)
        seal = _seal(origin, specs, cases, bank)
        if previous is not None:
            require(
                _seal(origin, specs, cases, previous) == previous.seal == seal,
                "wn15_changed",
            )
        require(
            lp5._specs(blocks) == specs
            and encode(list(lp5.src.bank(root).items())) == encode(list(cases.items()))
            and _stamps(root, specs) == before
            and source() == origin,
            "wn15_changed",
        )
        return replace(bank, seal=seal)


def load(root: Path, blocks: list[str]) -> Bank:
    return _read(root, blocks, None)


def recheck(root: Path, blocks: list[str], bank: Bank) -> None:
    """Reauthenticate the full bank and the four ledgers, with no inference."""
    with lp5.journey_run._evidence():
        require(
            type(bank) is Bank
            and type(bank.forward) is type(bank.reverse) is list
            and type(bank.pcm) is type(bank.slots) is list
            and len(bank.pcm) == len(bank.slots)
            and len(bank.forward) == len(bank.reverse)
            and all(type(w) is Wave for w in bank.forward + bank.reverse)
            and all(type(slot) is tuple for slot in bank.slots),
            "wn15_bank",
        )
        for slot, x in zip(bank.slots, bank.pcm, strict=True):
            require(
                type(x) is np.ndarray
                and x.dtype == np.dtype("<f4")
                and x.ndim == 1
                and x.flags.c_contiguous
                and not x.flags.writeable
                and type(x.base) is bytes
                and len(x.base) == x.nbytes
                and slot == (sha(x), len(x)),
                "wn15_samples",
            )
        _read(root, blocks, bank)
