"""Reconstruct the native LP278 comparison from the three sealed synthetic streams."""

from pathlib import Path

import edge_margin as margin
from experiment import require
from hybrid_run import encode, sha

bank = margin.lp.bank
replay = bank.replay
TARGETS = (
    bank.TARGETS[1],
    (
        "68389b26ebdb9a8db9a506dc9ffabfdd7157ed43",
        "fed13bf3822410eecfe448ed2a6a5b1ca0bed9d3a2fc231b3ed7c7ce5697ea6f",
    ),
)
# Baseline is the *second* LP200 capture. Both replays used the same driver.
ADDITIONS = {
    "vd54": (
        "51cf7cdf2a115d504ec290837eb7cc11da558c65b93c3c53acd8c5ec4f6bf641",
        "2026b59c5fd490440ef4aaee94d048aaf82c7f16af107fc6f28cfc9f341c12b2",
    ),
    "ba1": (
        "bfb0651f8c744ac5df7f80139477f30b2b0a9f95ce6a8f4dfe3a22edeef6c14f",
        "26751bfcd9afaa00fbc6e6559b1a00406c44c0a0056e456f5bf4510d16055647",
    ),
    "vd86": (
        "8276a89f433e85c01ab467ac7d483677b0e60b8084e314c052f50e4959f386b1",
        "46ad0f81baac4ae588e94f8747bd76e4fe6fbfea5c33b8bb6ec065d59aa07f86",
    ),
}


def identities():
    require(
        tuple(ADDITIONS) == tuple(bank.BANKS) == ("vd54", "ba1", "vd86")
        and bank.DRIVER == "4854d5d7b363c6d0794495923c3cef4bd696a9a0",
        "lp284_scope",
    )
    return {
        name: (code, old, *ADDITIONS[name])
        for name, (code, _, old, _) in bank.BANKS.items()
    }


def _paths(root, code):
    return tuple(
        replay._path(root, f"lp157-{arm}{code}{version}")
        for arm, version in (("b", "u"), ("b", "x"), ("c", "x"))
    )


def snapshot(root):
    require(isinstance(root, Path), "lp284_root")
    return tuple(
        replay.ft97.bank._snapshot(folder)
        for suite, (code, *_) in identities().items()
        for folder in (root / ("ft97-" + suite), *_paths(root, code))
    )


def _select(suite, slots, left, right, changes, pcm):
    selection = bank.selector.select(suite, slots, left, right, pcm)
    indices = [i for i, _, _ in selection]
    different = [
        i
        for i, (a, b) in enumerate(zip(left, right, strict=True))
        if a is not None and encode(a["arms"][1]) != encode(b["arms"][1])
    ]
    require(
        indices == different
        and encode(indices) == encode(changes.get("candidate_vs_current", []))
        and not set(indices).intersection(changes.get("historical_drift", [])),
        "lp284_population",
    )
    for i, _, views in selection:
        a, b = (rows[i]["arms"][1]["clips"][0] for rows in (left, right))
        require(
            all(
                (part["start"], part["end"]) == (clip["start"], clip["end"])
                for part, clip in zip(
                    (views["current"], views["candidate"]), (a, b), strict=True
                )
            )
            and b["end"] == a["end"]
            and a["start"] - b["start"] == 3 * margin.crop.FRAME
            and b["end"] - b["start"] <= 64_000,
            "lp284_span",
        )
    return tuple((i, slots[i], tags, parts) for i, tags, parts in selection)


def _suite(root, suite, source, pcm):
    code, old, new, proof = identities()[suite]
    a, b, c = _paths(root, code)
    slots, events, activity, _ = replay.frames.verified(root, suite, replay.PINS[suite])
    data = b"".join(replay.frames.blocks(suite, slots, events, activity))
    require((len(data), sha(data)) == replay.frames._STREAMS[suite], "lp284_stream")
    layout = replay.wire.layout(data)
    protocol = replay._base(suite, dict(source, driver=bank.DRIVER), data)
    del data, activity
    current, left, _ = replay._read(a, old, protocol, layout)
    candidate, right, _ = replay._read(b, new, protocol, layout)
    require(
        tuple((t["git"], t["sha256"]) for t in (current, candidate)) == TARGETS,
        "lp284_binary",
    )
    report = replay.effects.compare(suite, slots, events, left, right)
    changes = report["changes"]
    raw = encode(
        dict(
            report,
            protocol=protocol,
            current=current,
            candidate=candidate,
            inputs=[old, new],
        )
    )
    require(
        replay.ft97._sealed(c, proof)[1] == raw
        and report["matches_historical_projection"]
        is (not changes.get("historical_drift")),
        "lp284_comparison",
    )
    return _select(suite, slots, left, right, changes, pcm), changes.get(
        "historical_drift", []
    )


def inventory(root):
    before, source = snapshot(root), replay._sources()
    pcm, groups, drift = {}, {}, {}
    for suite in identities():
        groups[suite], drift[suite] = _suite(root, suite, source, pcm)
    outer = groups, pcm, bank.fingerprint(groups, pcm)
    inner = margin.crop.middle(*outer)
    require(
        source == replay._sources() and before == snapshot(root),
        "lp284_changed",
    )
    return (outer, inner), drift
