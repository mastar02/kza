"""SV2-A. Nano shadows for fixed synthetic KS2/LQ1 publications, offline audit."""

from __future__ import annotations

import os
from functools import partial
from pathlib import Path
import platform
import re
import resource
import sys
import time
from importlib.metadata import version

import numpy as np

import aux_tempo_bind as binding
import experiment as exp
import modal_report
import sherpa_diagnostics
import sherpa_matrix as sm
import solo_nano as si3
import speaker_reads as ks
import transition_report as tr
from boundary_audit import read
from experiment import require
from hybrid_run import encode, sha
from phase_repeat_inputs import parse
from rebind_reads import timing

PREREG = "af1a90cc95c9d01062b18c2dab07e3374d79c2e1"
FIXTURES = {
    "ks2": (tr._ks2(), "ks1-bank-a"),
    "lq1": (modal_report.FIXTURE, "lq1-bank-a"),
}
DEPENDENCIES = (
    "AUX_TEMPO.md",
    "aux_tempo.py",
    "aux_tempo_bind.py",
    "solo_nano.py",
    "solo_island.py",
    "experiment.py",
    "corpus.py",
    "hybrid_run.py",
    "modal_report.py",
    "modal_reads.py",
    "modal_reserve.py",
    "transition_report.py",
    "speaker_reads.py",
    "speaker_reserve.py",
    "boundary_audit.py",
    "boundary_reads.py",
    "boundary_trace.py",
    "boundary_trace_run.py",
    "endpoint_reads.py",
    "endpoint_report.py",
    "bridge_admission_inputs.py",
    "phase_repeat_inputs.py",
    "flow_pairs_inputs.py",
    "rebind_reads.py",
    "rearm_proof_inputs.py",
    "bridge_proof_inputs.py",
    "causal_cover_cache.py",
    "guard_pressure.py",
    "name_cover.py",
)


def _backend(root):
    [prior] = si3.checked(root / "rc37sm1rerun1/nano/report.json", si3.SM1)
    current = sm.lineage()
    require(
        prior["schema"] == "nexa-sherpa-matrix-v1"
        and prior["name"] == "nano"
        and prior["source"]
        == dict(current, commit="222af8b30975543ed128f504acccd07c4588ff3c")
        and prior["native_diagnostics"]["errors"] == 0
        and prior["synthetic_only"] is True
        and prior["production_authorized_by_report"] is False,
        "sv2_lineage",
    )
    source = dict(
        git=current["commit"],
        files=current["sources"] | {k: exp.digest(exp.LAB / k) for k in DEPENDENCIES},
    )
    return dict(
        source=source,
        model=prior["model"],
        environment=prior["environment"],
        sm1=si3.SM1,
    )


def _input(root, suite):
    fixture, name = FIXTURES[suite]
    require(fixture.bank == suite, "sv2_fixture")
    cases, events, columns = tr._frozen(root, fixture)
    context = dict(
        schema="nexa-sv2-reads-v1",
        suite=suite,
        synthetic_only=True,
        production_authorized_by_report=False,
        preregistration=PREREG,
        **_backend(root),
        baseline=dict(
            reader=fixture.reader,
            producer=fixture.producer,
            seal=fixture.seal,
            capture=list(fixture.capture),
            manifest=fixture.manifest,
            files={k: sha(v) for k, v in columns.items()},
        ),
    )
    return context, (root / name, cases, events, columns)


def _runtime(so):
    return dict(
        python=platform.python_version(),
        machine=platform.machine(),
        numpy=np.__version__,
        soundfile=version("soundfile"),
        sherpa=so.__version__,
        runtime=sm.build.identify("nano", so),
        threads=2,
        method="greedy_search",
        provider="cpu",
    )


def _decode(root, context, inputs):
    require(
        sys.platform == "linux" and os.environ.get("CUDA_VISIBLE_DEVICES") == "",
        "sv2_cpu",
    )
    import sherpa_onnx as so

    require(
        so.__version__ == sm.models.VERSION and _runtime(so) == context["environment"],
        "sv2_runtime",
    )
    assets = root / "assets/asr37"
    state = sm.models.verify(assets, "nano")
    require(state[0] == context["model"], "sv2_weights")
    start = time.perf_counter_ns()
    engine = sm.models.configure("nano", assets, so.OfflineRecognizer)
    load = (time.perf_counter_ns() - start) / 1e6
    warm = []
    for seconds in (1, 3):
        silence = np.frombuffer(bytes(4 * 16000 * seconds), dtype=np.float32)
        obs = sm.observe(engine, silence, sha(silence))
        warm.append(dict(nonempty=bool(obs.pop("text").strip()), **obs))

    _, columns, totals = binding.bind(*inputs, invoke=partial(sm.observe, engine))
    del engine
    require(
        sm.models.verify(assets, "nano") == state
        and _runtime(so) == context["environment"],
        "sv2_decoder_drift",
    )
    telemetry = dict(
        warm=warm,
        load_ms=load,
        peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    )
    return columns, totals, telemetry


def _telemetry(raw):
    diagnostics = raw["native_diagnostics"]
    require(
        type(diagnostics) is dict
        and diagnostics.keys() == {"errors", "non_eos_fallbacks"}
        and type(diagnostics["errors"]) is int
        and diagnostics["errors"] == 0
        and type(diagnostics["non_eos_fallbacks"]) is int
        and diagnostics["non_eos_fallbacks"] >= 0,
        "sv2_native",
    )
    warm = raw["warm"]
    require(
        type(warm) is list
        and len(warm) == 2
        and all(
            type(w) is dict
            and w.keys() == {"nonempty", "latency_ms", "cpu_ms"}
            and type(w["nonempty"]) is bool
            and timing(w["cpu_ms"])
            and timing(w["latency_ms"])
            and w["latency_ms"] > 0
            for w in warm
        )
        and timing(raw["load_ms"])
        and raw["load_ms"] > 0
        and type(raw["peak_rss_kib"]) is int
        and raw["peak_rss_kib"] > 0,
        "sv2_cost",
    )
    return {
        k: raw[k] for k in ("native_diagnostics", "warm", "load_ms", "peak_rss_kib")
    }


def _report(context, columns, totals, telemetry):
    return dict(
        **context,
        **totals,
        **_telemetry(telemetry),
        files={k: sha(v) for k, v in columns.items()},
    )


def _audit(inputs, context, columns, body):
    require(len(body) <= 2**20, "sv2_report_size")
    record = parse(body)
    git = record["source"]["git"]
    require(type(git) is str and re.fullmatch("[0-9a-f]{40}", git), "sv2_git")
    # Admit an independently integrated scorer without replacing producer
    # provenance. All relevant reader and decoder sources must match.
    lineage = dict(context, source=dict(context["source"], git=git))
    events, _, totals = binding.bind(
        *inputs, candidate=columns, entries=record["measurements"]
    )
    require(encode(_report(lineage, columns, totals, record)) == body, "sv2_report")
    return inputs[1], events, columns, record


def _destination(root, out, suite, seal):
    require(suite in FIXTURES, "sv2_suite")
    return ks._destination(root, out, seal, rf"sv2-{suite}-rc40sv2r[1-9][0-9]{{0,3}}")


def run(root: Path, out: Path, suite: str) -> str:
    with _destination(root, out, suite, None) as parent:
        context, inputs = _input(root, suite)
        (columns, totals, resources), status = sherpa_diagnostics.monitored(
            _decode, root, context, inputs
        )
        body = encode(
            _report(
                context, columns, totals, dict(resources, native_diagnostics=status)
            )
        )
        # Repeat the binding from disk, including the original frozen reader,
        # before atomically publishing. No partial set is consumable.
        current, refreshed = _input(root, suite)
        require(encode(context) == encode(current), "sv2_sources_changed")
        _audit(refreshed, current, columns, body)
        identity = ks._commit(parent, out, columns, body)
        ks._check_output(out, identity, columns, body)
        return sha(body)


def load_verified(
    root: Path, out: Path, suite: str, seal: str
) -> tuple[dict, dict, dict, dict]:
    """Reconstruct the event projection offline. No GPU or Sherpa invocation."""
    require(type(seal) is str and tr.PIN.fullmatch(seal), "sv2_seal")
    with _destination(root, out, suite, seal):
        identity = ks._inventory(out)
        body = read(out / ks.REPORT, 2**20)
        require(sha(body) == seal, "sv2_seal")
        columns = {arm: ks._column(out, arm) for arm in tr.ARMS}
        context, inputs = _input(root, suite)
        result = _audit(inputs, context, columns, body)
        ks._check_output(out, identity, columns, body)
        return result


def main(argv=None):
    p = exp.Parser(description=__doc__, allow_abbrev=False)
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--suite", required=True, choices=tuple(FIXTURES))
    p.add_argument("--verify")
    args = p.parse_args(argv)
    try:
        if args.verify is None:
            print(run(args.root, args.out, args.suite))
        else:
            load_verified(args.root, args.out, args.suite, args.verify)
            print(args.verify)
    except (Exception, SystemExit):
        print("sv2_reads_failed", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
