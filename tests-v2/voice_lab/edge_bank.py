"""LP200. Rebuild both native capture columns before choosing synthetic spans."""

from pathlib import Path

import ct2_reads
import edge_inventory as selector
import experiment as exp
from experiment import require
from hybrid_run import encode, sha
import sealed_replay as replay

DRIVER = "4854d5d7b363c6d0794495923c3cef4bd696a9a0"
TARGETS = (
    (
        "25fca73a12c2d0d76299cf3aa0d5e768a6b2fafe",
        "7f7cd52df351ac8afa38b38d57605cfe2bc3245c3cbf9b87ee8e56bef5bc716c",
    ),
    (
        "7506fe6589ada169fd3ec820392da077f8398ea2",
        "3d11b6f3ef0fc82d9c1bed166449f1b3ebd7c7f75e7b9f70d3aedbbd0e9bf2fa",
    ),
)
BANKS = {
    "vd54": (
        "54",
        "5cf083eae8353020df4779ba2a4b115ab03a0c6b04916cee84c9d646871c6397",
        "10284027772a7367d0224c1ee6fb887ec03e291ea8093bf9a057bea641ae2124",
        "9bc565df99bf63120f77840f387b0872be7e5f545ab563b2efe31e7055eae487",
    ),
    "ba1": (
        "01",
        "7449bf11d6038069fd1995a0edcb9903e0f433be458159583ed2e72c5a0f8606",
        "4d110f5e5401533d40386a19673d45faecd94759c6960aa5eec52fddd7155ca0",
        "369a2e3b11d2fa815899860c9ef7300d1027c2144395b47861ab50e18c73c2b1",
    ),
    "vd86": (
        "86",
        "58e10e3da2f4bf7a359588a152bfe94af1c4242abfb4e22810cdac8a408b1337",
        "2aa663c4ed1e53119cffca2a138633cedf6a3533dd83a97a9af5df3963b0f214",
        "1a9cda0d8c577d4c3d7b5a091cf030b71daed8dc7073d2629642965284461559",
    ),
}


def _paths(root, code):
    return tuple(
        replay._path(root, f"lp157-{stem}")
        for stem in ("a" + code + "t", "b" + code + "u", "c" + code + "u")
    )


def snapshot(root):
    # Scope includes both full capture directories and each comparison.
    # The FT97 reconstruction independently checks the upstream dependencies.
    return tuple(
        replay.ft97.bank._snapshot(folder)
        for suite, (code, *_) in BANKS.items()
        for folder in (root / ("ft97-" + suite), *_paths(root, code))
    )


def _inputs(root, suite, origin):
    code, before, after, report = BANKS[suite]
    a, b, c = _paths(root, code)
    pin = replay.PINS[suite]
    slots, events, activity, _ = replay.frames.verified(root, suite, pin)
    stream = b"".join(replay.frames.blocks(suite, slots, events, activity))
    require(
        len(slots) == replay.ft97.COUNTS[suite]
        and replay.frames._holes(slots) == replay.frames._HOLES[suite]
        and (len(stream), sha(stream)) == replay.frames._STREAMS[suite],
        "lp200_stream",
    )
    plan = replay.wire.layout(stream)
    # Only the checkout identifier of the archived producer differs.
    # The receipt still binds every module digest of that producer.
    base = replay._base(suite, dict(origin, driver=DRIVER), stream)
    del stream, activity
    current, left, _ = replay._read(a, before, base, plan)
    candidate, right, _ = replay._read(b, after, base, plan)
    require(
        tuple((t["git"], t["sha256"]) for t in (current, candidate)) == TARGETS,
        "lp200_targets",
    )
    result = replay.effects.compare(suite, slots, events, left, right)
    # LP157 omits empty delta lists. Confirm the drift indicator independently
    # and bind the complete sparse report below, including missing keys.
    changes = result["changes"]
    require(
        result["matches_historical_projection"]
        is (not changes.get("historical_drift")),
        "lp200_drift",
    )
    exact = encode(
        dict(
            result,
            protocol=base,
            current=current,
            candidate=candidate,
            inputs=[before, after],
        )
    )
    require(replay.ft97._sealed(c, report)[1] == exact, "lp200_contrast")
    return slots, left, right, changes


def _select(root, suite, pcm, origin):
    slots, left, right, changes = _inputs(root, suite, origin)
    rows = selector.select(suite, slots, left, right, pcm)
    ids = [i for i, _, _ in rows]
    # A suite with no changes is allowed. Cross-check the enabled arms
    # independently of both the selector and the sparse report.
    different = [
        i
        for i, (a, b) in enumerate(zip(left, right, strict=True))
        if a is not None and encode(a["arms"][1]) != encode(b["arms"][1])
    ]
    require(
        ids == different == changes.get("candidate_vs_current", [])
        and not set(ids).intersection(changes.get("historical_drift", [])),
        "lp200_selection",
    )
    for i, _, views in rows:
        for name, records in (("current", left), ("candidate", right)):
            clip = records[i]["arms"][1]["clips"][0]
            view = views[name]
            require(
                (view["start"], view["end"]) == (clip["start"], clip["end"]),
                "lp200_arm",
            )
    return tuple((i, slots[i], tags, views) for i, tags, views in rows)


def fingerprint(groups, pcm):
    require(type(groups) is dict and tuple(groups) == tuple(BANKS), "lp200_suites")
    table = {}
    keys = {}
    for suite, rows in groups.items():
        column = []
        for i, slot, tags, parts in rows:
            case, wave, marks = slot
            require(
                type(i) is int
                and 0 <= i < replay.ft97.COUNTS[suite]
                and (not column or i > column[-1][0])
                and tuple(replay.ft97._groups(suite, i, slot)) == tags
                and tuple(parts) == ("current", "candidate"),
                "lp200_row",
            )
            for part in parts.values():
                key = part["key"]
                ct2_reads._signal(key, pcm[key])
                start, end = part["start"], part["end"]
                require(
                    type(start) is type(end) is int
                    and 0 <= start < end <= wave.size
                    and part == dict(start=start, end=end, key=key, closed=None)
                    and wave[start:end].tobytes() == pcm[key].tobytes(),
                    "lp200_signal",
                )
                keys[key] = None
            column.append(
                (i, sha(encode(case)), sha(wave), sha(encode(marks)), tags, parts)
            )
        table[suite] = dict(
            changed=len(rows),
            requests=sum("request" in tags for _, _, tags, _ in rows),
            sha256=sha(encode(column)),
        )
    require(keys and list(pcm) == list(keys), "lp200_order")
    lengths = [(k, x.size) for k, x in pcm.items()]
    return dict(
        suites=table,
        distinct=len(pcm),
        samples=sum(n for _, n in lengths),
        order=sha(encode(lengths)),
    )


def inventory(root):
    require(
        isinstance(root, Path)
        and selector.ft97 is replay.ft97
        and selector.effects is replay.effects
        and selector.frames is replay.frames
        and selector.wire is replay.wire
        and Path(selector.intervals.__file__).resolve()
        == exp.LAB / "fresh_intervals.py"
        and Path(ct2_reads.__file__).resolve() == exp.LAB / "ct2_reads.py",
        "lp200_scope",
    )
    before = snapshot(root)
    source = replay._sources()
    pcm = {}
    groups = {suite: _select(root, suite, pcm, source) for suite in BANKS}
    grid = fingerprint(groups, pcm)
    require(before == snapshot(root) and source == replay._sources(), "lp200_changed")
    return groups, pcm, grid
