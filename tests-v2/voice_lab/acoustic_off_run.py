"""AP976. Frozen, in-memory comparison on OFF and BA1 synthetic audio only."""

import resource
import sys
import time

import numpy as np

import acoustic_off_bank as bank
import acoustic_off_encoder as net
import acoustic_off_panel as panel
import acoustic_off_probe as probe
import experiment as exp
from experiment import require
from hybrid_run import encode, sha


_BINDING = "9786b3ef9ed2cecd1070515c4456cd701322f4835a1fd67226fe70f465a8d79b"
_PLAN = "26489a8593e484d41c4b0f8797426be7eef823adf969267f8ae989a5756afb6d"
_GROUPS = ("off", "waves", "clips")
_COUNTS = (960, 1204, 312)


def _source():
    files = (
        "ACOUSTIC_OFF.md",
        "acoustic_off_run.py",
        "acoustic_off_bank.py",
        "acoustic_off_probe.py",
        "acoustic_off_panel.py",
        "acoustic_off_encoder.py",
        "encoded_off_score.py",
        "ssl_encoder.py",
    )
    result = {k: exp.digest(exp.LAB / k) for k in files}
    require(result["ACOUSTIC_OFF.md"] == _PLAN, "ap976_plan")
    return result


def _ordered(material):
    """Freeze canonical row and column indices before shuffling traversal."""
    require(
        material.binding() == _BINDING
        and [r["id"] for r in material.rows] == list(material.off)
        and list(material.cases) == list(material.waves) == list(material.clips)
        and (
            len(material.off),
            len(material.waves),
            sum(map(len, material.clips.values())),
        )
        == _COUNTS,
        "ap976_bank",
    )
    rows = [("off", k, 0, raw) for k, raw in material.off.items()]
    rows.extend(("waves", k, 0, raw) for k, raw in material.waves.items())
    rows.extend(
        ("clips", k, i, raw)
        for k, seq in material.clips.items()
        for i, raw in enumerate(seq)
    )
    usable, short = [], []
    for row in rows:
        if net.steps(row[-1]) >= 8:
            usable.append(row)
        else:
            require(row[0] == "clips", "ap976_short")
            short.append(row[1:3])
    return usable, short


def _times(ns):
    if not ns:
        return None
    ordered = sorted(ns)
    return dict(
        total=sum(ns),
        **{f"p{p}": ordered[(p * len(ns) + 99) // 100 - 1] for p in (50, 95, 99)},
    )


def _speeds(times):
    out = {}
    for name in _GROUPS:
        items = times[name]
        seconds = sum(n for n, _, _ in items) / 16000
        wall = _times([w for _, w, _ in items])
        cpu = _times([c for _, _, c in items])
        out[name] = dict(
            signals=len(items),
            seconds=seconds,
            wall_ns=wall,
            cpu_ns=cpu,
            rtf=(wall["total"] / 1e9 / seconds if items else None),
        )
    return out


def _features(encoder, rows, reverse, progress):
    count = len(rows)
    order = range(count - 1, -1, -1) if reverse else range(count)
    matrices = {
        view: np.empty((count, w), np.float32) for view, w in net.WIDTHS.items()
    }
    proof = [None] * count
    times = {k: [] for k in _GROUPS}
    for done, i in enumerate(order, 1):
        group, k, j, raw = rows[i]
        obs = encoder.extract(raw)
        times[group].append((len(raw) // 2, obs.wall_ns, obs.cpu_ns))
        digests = obs.digests()
        for name, matrix in matrices.items():
            vector = obs.views[name]
            require(
                vector.shape == matrix[i].shape
                and vector.dtype == np.float32
                and not vector.flags.writeable
                and np.isfinite(vector).all(),
                "ap976_vector",
            )
            matrix[i] = vector
            require(
                sha(matrix[i].astype("<f4", copy=False).tobytes()) == digests[name],
                "ap976_copy",
            )
        proof[i] = (group, k, j, sha(raw), obs.states, digests)
        if progress and (done % 100 == 0 or done == count):
            progress(reverse, done, count)
    for matrix in matrices.values():
        matrix.setflags(write=False)
    return (
        matrices,
        dict(traversal=sha(encode(list(order))), latency=_speeds(times)),
        sha(encode(proof)),
    )


def _transfer(material, rows, margins, cutoff):
    require(
        type(margins) is np.ndarray
        and margins.dtype == np.float64
        and margins.shape == (len(rows),)
        and np.isfinite(margins).all(),
        "ap976_margins",
    )
    waves = {}
    clips = {k: [None] * len(seq) for k, seq in material.clips.items()}
    for (group, k, i, _), x in zip(rows, margins.tolist(), strict=True):
        if group == "waves":
            waves[k] = x
        else:
            require(group == "clips" and clips[k][i] is None, "ap976_clip")
            clips[k][i] = x
    return panel.report(
        material.cases, waves, {k: tuple(v) for k, v in clips.items()}, cutoff
    )


def _score(material, rows, matrices, short):
    n = len(material.off)
    views = {}
    for name, data in matrices.items():
        off, margins, cutoff = probe.evaluate(name, data[:n], material.rows, data[n:])
        transfer = _transfer(material, rows[n:], margins, cutoff)
        all_rows = transfer["total"]["all"]
        require(
            (all_rows["n"], all_rows["publications"]) == _COUNTS[1:]
            and all_rows["short_clips"] == len(short),
            "ap976_coverage",
        )
        views[name] = dict(
            off=off,
            transfer=transfer,
            cutoff=cutoff,
            margins_sha256=sha(margins.astype("<f8", copy=False).tobytes()),
        )
    return views


def _once(root, reverse, progress):
    material = bank.prepare(root)
    rows, short = _ordered(material)
    encoder = net.Extractor(root)
    config = encoder.check()
    locked = encode(config)
    start = time.perf_counter_ns()
    data, metrics, digest = _features(encoder, rows, reverse, progress)
    elapsed = time.perf_counter_ns() - start
    start = time.perf_counter_ns()
    views = _score(material, rows, data, short)
    require(encode(encoder.check()) == locked, "ap976_encoder")
    metrics.update(
        reverse=reverse,
        extraction_ns=elapsed,
        scoring_and_check_ns=time.perf_counter_ns() - start,
        load_ns=config.pop("load_ns"),
        prepare_ns=config.pop("prepare_ns"),
    )
    require(
        material.binding() == _BINDING == bank.prepare(root).binding(), "ap976_changed"
    )
    return dict(
        encoder=config,
        signals=len(rows),
        short_clips=short,
        states_and_views_sha256=digest,
        results=views,
    ), metrics


def evaluate(root, *, progress=None):
    """In one fresh CPU process, load the same model twice and require bit parity.

    Compare in canonical order, excluding only direction and instrumentation.
    Return aggregates and digests. The driver never writes samples or features.
    """
    source = _source()
    wall, cpu = time.perf_counter_ns(), time.process_time_ns()
    first, a = _once(root, False, progress)
    expected = encode(first)
    second, b = _once(root, True, progress)
    require(
        encode(second) == expected
        and encode(first) == expected
        and a["traversal"] != b["traversal"],
        "ap976_order",
    )
    require(source == _source(), "ap976_source")
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return dict(
        schema="nexa-synthetic-ap976-v1",
        synthetic_only=True,
        production_authorized_by_report=False,
        physical_actions_measured=False,
        independent_validation=False,
        prior_vetoes_retained=True,
        reverse_equal=True,
        source=source,
        bank=_BINDING,
        stable_sha256=sha(expected),
        **first,
        timings=[a, b],
        wall_ns=time.perf_counter_ns() - wall,
        cpu_ns=time.process_time_ns() - cpu,
        peak_rss_bytes=peak if sys.platform == "darwin" else peak * 1024,
    )
