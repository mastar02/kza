"""WK427. Verify the three distinct checkouts used for WK356.

The six CT2 runs and the catalog were acquired in separate worktrees.
No model is opened. Every field, including both reader revision fields,
must reconstruct exactly as it was at the time of its own acquisition.
"""

import os
from pathlib import Path
import sys

import experiment as exp
from experiment import require
from hybrid_run import encode, sha
import switch_contrast_run as wk

CATALOG_REV = "e7da020e8fa7c9cfcfe0afe3b20040fd1b520f41"
OUT = "wk427-results"
NEW = "switch_contrast_replay"


def _edge(first, last, files):
    expected = {
        f"A\ttests-v2/voice_lab/{prefix}{name}.py"
        for prefix in ("", "test_")
        for name in files
    }
    delta = wk.a._git("diff", "--no-renames", "--name-status", first, last).splitlines()
    require(
        wk.a._git("merge-base", first, last) == first
        and len(delta) == len(expected)
        and set(delta) == expected,
        "wk427_history",
    )


def _bind(source):
    require(
        Path(__file__) == (wk.a.HERE / (NEW + ".py")).resolve(strict=True)
        and Path(wk.__file__) == wk.a.HERE / "switch_contrast_run.py"
        and Path.cwd() == wk.a.HERE.parents[1],
        "wk427_code",
    )
    _edge(
        wk.ACQUISITION,
        CATALOG_REV,
        ["switch_contrast_" + k for k in ("inputs", "score", "sherpa", "run")],
    )
    _edge(CATALOG_REV, source["driver"], [NEW])
    # The historical catalog and Sherpa headers were produced at the same
    # revision, before the replay driver was added. Their bytes must agree.
    return dict(source, driver=CATALOG_REV)


def _bind_reader(first, live, revision):
    saved = wk.stage.record(first, "wk427_first")
    require(type(saved) is dict and type(saved.get("reader")) is dict, "wk427_first")
    captured = saved["reader"]
    require(
        live.get("reader") == wk.a.READER
        and live.get("runner") == revision
        and type(live.get("replay")) is dict
        and live["replay"].get("driver") == revision,
        "wk427_runtime",
    )
    expected = dict(
        live, runner=wk.ACQUISITION, replay=dict(live["replay"], driver=wk.ACQUISITION)
    )
    require(encode(expected) == encode(captured), "wk427_reader")
    return captured


def evaluate(root, binary, pins, verify=None):
    import lost_replay as engine

    sealed = wk._pins(pins)

    def read(key):
        return wk.a._open(root / key, sealed[key])

    def build(source, pcm, _):
        catalog = _bind(source)
        before = engine._source(root, binary)
        recorded = _bind_reader(read(wk.TITLES[1]), before[1], source["driver"])
        raw = wk._contrast(catalog, pcm, read, recorded, sealed)
        report = wk.stage.record(raw, "wk427_report")
        require(
            report["source"] == catalog
            and report["reader_sha256"] == sha(encode(recorded))
            and report["seals"] == sealed,
            "wk427_report",
        )
        for key in sealed:
            read(key)
        require(
            _bind(source) == catalog and engine._source(root, binary) == before,
            "wk427_changed",
        )
        return encode(
            dict(
                report,
                replay=dict(
                    schema="wk427-v1",
                    driver=source["driver"],
                    code=exp.digest(Path(__file__)),
                    ct2=wk.ACQUISITION,
                    catalog=CATALOG_REV,
                    live_reader_sha256=sha(encode(before[1])),
                    original_report_sha256=sha(raw),
                ),
            )
        )

    return wk._publish(root, OUT, verify, build)


def main(argv=None):
    parser = exp.Parser(description=__doc__, allow_abbrev=False)
    parser.add_argument("root", type=Path)
    parser.add_argument("--verify", action="append")
    parser.add_argument("binary", type=Path)
    parser.add_argument("pins", nargs=9)
    mask = os.umask(0o077)
    try:
        args = parser.parse_args(argv)
        [prior] = args.verify or [None]
        print(evaluate(args.root, args.binary, args.pins, prior))
        return 0
    except (Exception, KeyboardInterrupt):
        print("WK427 replay failed", file=sys.stderr)
        return 2
    finally:
        os.umask(mask)


if __name__ == "__main__":
    sys.exit(main())
