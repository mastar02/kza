"""HX858. Freeze one KS840 opportunity per synthetic BA1 waveform.

The caller authenticates the rc840mh1 result list and recomputes KS849,
including its two passes, scores and vetoes. This projection only rebuilds
the BA1 clocks. It does not rerun the encoder, fit or tune a threshold.
"""

import math
from pathlib import Path

import experiment as exp
from experiment import Invalid, require
import function_journey as fj
from hybrid_run import encode, sha
from live_cache import BANKS
import ssl_temporal_seals as seals
import ssl_traces
import ssl_transfer as transfer
import ssl_window
import template_prefix_run as banks

SCHEMA = "nexa-synthetic-hx856-v1"


def _cut(root, report, trace):
    require(
        type(report) is dict
        and report["schema"] == "nexa-synthetic-ks849-v1"
        and report["campaign"] == "rc840mh1"
        and report["arm"] == "mh"
        and all(report[k] is v for k, v in transfer._FLAGS.items()),
        "hx858_report",
    )
    fit, pins = report["fit"], report["pins"]
    seals._header(fit, seals._FIT_KEYS)
    transfer._paths(root, report["campaign"], pins)
    require(
        fit["source"]["arm"] == "mh"
        and fit["source"]["p12"] == banks._BASE
        and type(fit["fitted"]["width"]) is int
        and fit["fitted"]["width"] == 768
        and pins["forward"]["fit"] == pins["inverse"]["fit"] == sha(encode(fit)),
        "hx858_fit",
    )
    cut, threshold = fit["fitted"]["cut"], report["strict"]["threshold"]
    require(
        type(cut) is type(threshold) is float
        and math.isfinite(cut)
        and cut >= 0
        and cut.hex() == threshold.hex(),
        "hx858_cut",
    )
    require(
        type(trace) is dict
        and trace.keys() == banks._SIZES.keys()
        and all(
            type(trace[k]) is dict and len(trace[k]) == n
            for k, n in banks._SIZES.items()
        )
        and report["trace_sha256"] == sha(encode(trace)),
        "hx858_trace",
    )
    return cut


def _tables(root, order, trace, cut):
    cases, waves = banks._waves(root, "ba1", False)
    targets = banks._sealed(root)["ba1"]
    require(
        all(type(d) is dict for d in (cases, waves, targets))
        and len(cases) == 1204
        and cases.keys() == targets.keys() == trace.keys()
        and list(cases) == list(waves)
        and order["forward"]["ba1"] == sha(encode(list(cases)))
        and order["inverse"]["ba1"] == sha(encode(list(reversed(cases)))),
        "hx858_order",
    )
    # FJ1 visits holdout before guard. JSON objects may also be sorted.
    # Bind each output list to its own manifest, never to trace traversal.
    files = fj.files._Files()
    try:
        vad = ssl_window.front.engine(root)
    except Invalid:
        raise
    except Exception:
        # The optional runtime can raise provider-specific exceptions on load.
        raise Invalid("hx858_engine") from None
    tables, seen = {}, set()
    for split, n in BANKS.items():
        raw = files.read(root / split / "manifest.jsonl", fj.BANKS[split])
        manifest = fj.files._rows(raw)
        require(
            len(manifest) == n
            and [r["id"] for r in manifest]
            == [k for k, c in cases.items() if c["split"] == split],
            "hx858_manifest",
        )
        rows = []
        for item in manifest:
            key, pin, samples = item["id"], item["sha256"], item["samples"]
            case, pcm, row = cases[key], waves[key], trace[key]
            require(
                type(key) is str
                and key.startswith(split + "-")
                and key == case["id"]
                and item["split"] == split
                and transfer._hash(pin)
                and pin == case["sha256"]
                and type(samples) is type(case["samples"]) is int
                and samples == case["samples"]
                and 0 < samples <= ssl_window.FRAME * ssl_window.front.MAX_FRAMES
                and samples % ssl_window.FRAME == 0
                and type(pcm) is bytes
                and len(pcm) == 2 * samples,
                "hx858_wave",
            )
            ssl_traces._check_wave(vad, pcm, targets[key], row, seen)
            # Geometry needs the close even on a tie or a negative margin.
            frames = samples // ssl_window.FRAME
            tick, score = row["tick"], row["score"]
            require(
                (tick is None and score is None)
                or (
                    type(tick) is int
                    and ssl_window.AFTER < tick <= frames
                    and type(score) is float
                    and math.isfinite(score)
                ),
                "hx858_projection",
            )
            rows.append([key, pin, frames, tick, tick is not None and score > cut])
        tables[split] = dict(schema=SCHEMA, split=split, rows=rows)
    require(
        len(seen) == len(cases) and seen == {pin for pin, _ in targets.values()},
        "hx858_population",
    )
    files.verify()
    return tables


def make(root: Path, report: dict, trace: dict) -> dict:
    """Return manifest-order tables for the native synthetic capturer only."""
    try:
        require(
            isinstance(root, Path)
            and root.is_absolute()
            and exp.outside(root) == root
            and root.is_dir(),
            "hx858_root",
        )
        cut = _cut(root, report, trace)
        return _tables(root, report["order"], trace["ba1"], cut)
    except (
        KeyError,
        TypeError,
        ValueError,
        OSError,
        OverflowError,
        RuntimeError,
        ImportError,
    ):
        raise Invalid("hx858_input") from None
