"""Capture or compare a sealed synthetic FT97 replay with no model or house.

Run with the original FT97 libraries first on PYTHONPATH. The current
worktree supplies only the four sealed_* modules described in SEALED_REPLAY.
Use a separate trusted build receipt. Here we check the clean worktrees and
the binary hash supplied by the operator, not the origin of an ignored
build product. Private recordings are never input to this tool.
"""

import os
from pathlib import Path
import re
import stat
import subprocess
import sys

import experiment as exp
from experiment import Invalid, require
from hybrid_run import encode, sha
from journey_identity import revision, digest
from journey_inputs import git
import onset_evidence as ft97
import profile_stage as store
import sealed_effects as effects
import sealed_frames as frames
import sealed_wire as wire

ANCHOR = "d11eea34dd5334bccfee16bcf56c516b2b338f49"
PINS = {
    "ba1": "9b34829479ed2dd578fb62b6e62a306b828ba837607fbce38ea1141997e32365",
    "vd54": "50312cad0ba2af2ee88b26ba6bc92fc1d72240b67314718a7ebf610a1ea86c7f",
    "vd86": "68d6b8a8a48585de048e2fe28f491358ec4cf994e8b95b9847aaa50bcb3aa253",
}
TARGET = re.compile(
    r"target/release/(?:deps|build/nexa-audiod/[0-9a-f]{16}/out)/room_pipeline-[0-9a-f]{16}"
)
LAB = Path(__file__).resolve().parent
DRIVER = LAB.parents[1]
SUMMARY = "summary.json"
ROWS = "rows.json"
_SCHEMA = "nexa-synthetic-lp157-v1"
_LIBRARIES = tuple(
    "experiment profile_stage hybrid_run journey_identity journey_inputs "
    "onset_evidence bridge_proof_inputs prefix_geometry sherpa_score "
    "voice_design_matrix voice_design_mix".split()
)


def _checkout(wt):
    require(
        isinstance(wt, Path)
        and wt.is_absolute()
        and wt.resolve() == wt
        and wt.is_dir()
        and Path(git(wt, "rev-parse", "--show-toplevel")) == wt
        and not git(wt, "status", "--porcelain", "--untracked-files=all"),
        "lp157_checkout",
    )
    head = git(wt, "rev-parse", "HEAD")
    require(revision(head), "lp157_checkout")
    return head


def _sources():
    require(
        exp.ROOT != DRIVER
        and _checkout(exp.ROOT) == ANCHOR
        and exp.LAB == exp.ROOT / "tests-v2/voice_lab"
        and all(
            Path(sys.modules[name].__file__).resolve() == exp.LAB / (name + ".py")
            for name in _LIBRARIES
        )
        and all(
            Path(m.__file__).resolve().parent == LAB for m in (wire, frames, effects)
        ),
        "lp157_source",
    )
    return dict(
        archive=ANCHOR,
        driver=_checkout(DRIVER),
        files={
            p.name: exp.digest(p)
            for p in (
                Path(m.__file__).resolve()
                for m in (wire, frames, effects, sys.modules[__name__])
            )
        },
    )


def _target(wt, binary, rev, pin):
    require(
        revision(rev)
        and digest(pin)
        and isinstance(wt, Path)
        and isinstance(binary, Path)
        and binary.is_absolute()
        and binary.is_relative_to(wt)
        and binary.resolve() == binary
        and wt != exp.ROOT
        and TARGET.fullmatch(binary.relative_to(wt).as_posix()),
        "lp157_target",
    )
    s = binary.stat()
    require(
        stat.S_ISREG(s.st_mode)
        and s.st_uid == os.getuid()
        and not s.st_mode & 0o6022
        and os.access(binary, os.X_OK)
        and _checkout(wt) == rev
        and exp.digest(binary) == pin,
        "lp157_binary",
    )
    return dict(
        git=rev, sha256=pin, path=binary.relative_to(wt).as_posix(), test=wire.TEST
    )


def _capture(wt, binary, stream, identity):
    outputs = {}
    for order in ("ab", "ba"):
        require(
            _target(wt, binary, identity["git"], identity["sha256"]) == identity,
            "lp157_changed",
        )
        proc = subprocess.run(
            [
                binary,
                "--ignored",
                "--exact",
                wire.TEST,
                "--nocapture",
                "--test-threads=1",
            ],
            cwd=wt,
            input=stream,
            capture_output=True,
            timeout=2400,
            env={
                "PATH": "/usr/bin:/bin",
                "LC_ALL": "C",
                "CUDA_VISIBLE_DEVICES": "",
                "NEXA_LP154_ORDER": order,
            },
        )
        require(
            proc.returncode == 0
            and not proc.stderr
            and len(proc.stdout) <= store.LIMIT,
            "lp157_child",
        )
        outputs[order] = proc.stdout
        require(
            _target(wt, binary, identity["git"], identity["sha256"]) == identity,
            "lp157_changed",
        )
    return wire.normalized(outputs, sha(stream), wire.layout(stream))


def _base(suite, source, stream):
    return dict(
        schema=_SCHEMA,
        synthetic_only=True,
        production_authorized_by_report=False,
        source=source,
        ft97=PINS[suite],
        suite=suite,
        stream_sha256=sha(stream),
        orders=["ab", "ba"],
        frames_unchanged=True,
    )


def _path(root, name):
    require(
        isinstance(root, Path)
        and type(name) is str
        and re.fullmatch("lp157-[a-z0-9][a-z0-9-]{0,54}", name),
        "lp157_path",
    )
    return root / name


def capture(root, suite, name, wt, binary, rev, pin):
    out = _path(root, name)
    state = store.private(root, folder=True)
    require(not os.path.lexists(out), "lp157_existing")
    source = _sources()
    identity = _target(wt, binary, rev, pin)
    stream = frames.sealed_stream(root, suite, PINS[suite])
    raw = _capture(wt, binary, stream, identity)
    require(
        _sources() == source
        and os.path.samestat(state, store.private(root, folder=True)),
        "lp157_changed",
    )
    summary = encode(dict(_base(suite, source, stream), target=identity, rows=sha(raw)))
    store.store_new(root, out, {SUMMARY: summary, ROWS: raw})
    return sha(summary)


def _read(folder, seal, base, plan):
    require(digest(seal), "lp157_receipt")
    before = ft97.bank._snapshot(folder)
    require(before[1].keys() == {SUMMARY, ROWS}, "lp157_inventory")
    raw = store.locked(folder / SUMMARY, seal)
    summary = store.record(raw, "lp157_receipt")
    require(
        type(summary) is dict
        and type(summary.get("target")) is dict
        and digest(summary.get("rows")),
        "lp157_receipt",
    )
    t = summary["target"]
    require(
        t.keys() == {"git", "sha256", "path", "test"}
        and revision(t["git"])
        and digest(t["sha256"])
        and type(t["path"]) is str
        and TARGET.fullmatch(t["path"])
        and t["test"] == wire.TEST
        and raw == encode(dict(base, target=t, rows=summary["rows"])),
        "lp157_mismatch",
    )
    rows = wire.dense(store.locked(folder / ROWS, summary["rows"]), plan)
    require(before == ft97.bank._snapshot(folder), "lp157_changed")
    return t, rows, before


def compare(root, suite, name, left, first, right, second):
    out = _path(root, name)
    state = store.private(root, folder=True)
    require(
        left != right and first != second and not os.path.lexists(out), "lp157_same"
    )
    source = _sources()
    stream = frames.sealed_stream(root, suite, PINS[suite])
    plan = wire.layout(stream)
    base = _base(suite, source, stream)
    del stream
    a, b = _path(root, left), _path(root, right)
    current, x, sa = _read(a, first, base, plan)
    candidate, y, sb = _read(b, second, base, plan)
    require(
        current["sha256"] != candidate["sha256"] and current["git"] != candidate["git"],
        "lp157_same",
    )
    slots, events, activities, _ = frames.verified(root, suite, PINS[suite])
    require(
        sha(b"".join(frames.blocks(suite, slots, events, activities)))
        == base["stream_sha256"],
        "lp157_rebuild",
    )
    result = effects.compare(suite, slots, events, x, y)
    raw = encode(
        dict(
            result,
            protocol=base,
            current=current,
            candidate=candidate,
            inputs=[first, second],
        )
    )
    require(
        sa == ft97.bank._snapshot(a)
        and sb == ft97.bank._snapshot(b)
        and _sources() == source
        and os.path.samestat(state, store.private(root, folder=True)),
        "lp157_changed",
    )
    store.store_new(root, out, {SUMMARY: raw})
    return sha(raw)


def main(argv=None):
    p = exp.Parser(allow_abbrev=False)
    cmd = p.add_subparsers(dest="mode", required=True)
    for mode in ["capture", "compare"]:
        sub = cmd.add_parser(mode, allow_abbrev=False)
        sub.add_argument("root", type=Path)
        sub.add_argument("suite", choices=PINS)
        sub.add_argument("name")
        for key in (
            ["wt", "binary", "rev", "pin"]
            if mode == "capture"
            else ["left", "first", "right", "second"]
        ):
            sub.add_argument(key, type=Path if key in ("wt", "binary") else str)
    try:
        opts = vars(p.parse_args(argv))
        fn = capture if opts.pop("mode") == "capture" else compare
        print(fn(**opts))
    except (
        Invalid,
        OSError,
        subprocess.SubprocessError,
        ValueError,
        TypeError,
        KeyError,
        IndexError,
        OverflowError,
        RecursionError,
    ):
        print("LP157: no verified result", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
