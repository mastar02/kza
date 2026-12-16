"""QD2. Compare synthetic histories before bit-identical low-level tails."""

from __future__ import annotations

import hashlib
import json
import os
import sys
import time
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import experiment as exp
import quiet_floor as qf
from corpus import FRAME
from experiment import require

PROTOCOL = "6d46a7ef1cfd640ed2de1197aecd08b4954396b0"
TUNE = "c315012268bfa3b014e7b42d47a7cb5fdcb8eb1d76ed1c1765dd8e04694778da"
LENGTHS = (34, 37, 41)
TAILS = (
    ("zero", 0),
    ("white", 1),
    ("white", 90),
    ("filtered", 40),
    ("mains", 90),
    ("pulsed", 12),
)
JOIN = 50
TAIL = 40
WINDOWS = {"primary": 16, "probe": 12}
BOUND = {"vector": 11, "primary": 26, "probe": 22}
PAIRS = 504


def source():
    src = qf.source()
    for name in ("quiet_memory.py", "QUIET_MEMORY.md", "initial_ctc.py"):
        src["runners"]["tests-v2/voice_lab/" + name] = exp.digest(exp.LAB / name)
    return src


def digest(value):
    return hashlib.sha256(
        json.dumps(
            value, sort_keys=True, allow_nan=False, separators=(",", ":")
        ).encode()
    ).hexdigest()


def validate(bank):
    require(bank.name == "tune", "qd2_bank")
    cases, info = qf.signal.frozen.bank(bank)
    require(
        info == dict(split="tune", cases=348, manifest_sha256=TUNE)
        and len(cases) == 348,
        "qd2_grid",
    )
    return cases


def prefixes(bank, cases):
    """Take fixed native frames. No peak search, trimming or time shifts."""
    result = []
    for voice in range(3):
        for phrase in (0, 1, 17, 18):
            for profile in range(2):
                key = f"tune-{voice}-{phrase:03}-{profile}"
                case = cases[key]
                named = phrase < 2
                require(
                    case["id"] == key
                    and case["split"] == "tune"
                    and case["onset"] // FRAME == 30
                    and case["request"] is named
                    and case["named"] is named,
                    "qd2_case",
                )
                samples = qf.signal.reference(bank, case)
                result.append(("named" if named else "unnamed", samples))
    for family in qf.SEEDS:
        pcm, _ = qf.prepare(qf.waveform(family, 512))
        result.append(("background", pcm[: max(LENGTHS) * FRAME].copy()))
    require(len(result) == 28, "qd2_prefixes")
    return result


def scene(family, level):
    import numpy as np

    pcm, stats = qf.prepare(qf.waveform(family, level))
    tail = pcm[JOIN * FRAME : (JOIN + TAIL) * FRAME]
    rms = np.sqrt(
        np.square(tail.reshape(TAIL, FRAME), dtype=np.float64).mean(axis=1)
    ).astype(np.float32)
    require(np.all(rms <= np.float32(0.004)), "qd2_not_low")
    return pcm, dict(
        scene=stats, tail_sha256=qf._sha(tail), max_frame_rms=float(rms.max())
    )


@dataclass(frozen=True)
class Trial:
    frames: int
    pcm_sha256: str
    tail_sha256: str
    vectors: object
    scores: dict

    def fingerprints(self):
        import numpy as np

        return dict(
            pcm=self.pcm_sha256,
            tail=self.tail_sha256,
            scores={
                h: qf._sha(np.asarray(values[WINDOWS[h] - 1 :], dtype="<f4"))
                for h, values in self.scores.items()
            },
        )


def scan(pcm, stream, heads):
    """Capture one causal pass. The vectors never leave the comparison."""
    import numpy as np

    require(
        pcm.ndim == 1
        and pcm.dtype == np.dtype("<f4")
        and pcm.size % FRAME == 0
        and pcm.size >= (min(LENGTHS) + TAIL) * FRAME
        and np.isfinite(pcm).all()
        and np.abs(pcm).max() <= 1
        and {k: v.window for k, v in heads.items()} == WINDOWS,
        "qd2_input",
    )
    pcm.setflags(write=False)
    pin = qf._sha(pcm)
    vectors = stream(pcm)
    scores = qf.scan(pcm, lambda _: vectors, heads)
    require(qf._sha(pcm) == pin, "qd2_mutated_pcm")
    return Trial(len(pcm) // FRAME, pin, qf._sha(pcm[-TAIL * FRAME :]), vectors, scores)


def certify(scene_pcm, replay, stream, heads):
    """Compare the control native alignment against longer and independently padded inputs."""
    import numpy as np

    original = scan(scene_pcm[: qf.CHECK * FRAME], stream, heads)
    check = qf.verify(scene_pcm, original.scores, 30, stream, heads, replay)
    check.pop("replay_s")
    controls = {}
    for p in LENGTHS:
        trial = scan(
            scene_pcm[(JOIN - p) * FRAME : (JOIN + TAIL) * FRAME], stream, heads
        )
        require(
            trial.vectors[-TAIL:].tobytes()
            == original.vectors[JOIN : JOIN + TAIL].tobytes(),
            "qd2_control_vectors",
        )
        for head in WINDOWS:
            a = np.asarray(trial.scores[head][-TAIL:], dtype="<f4")
            b = np.asarray(original.scores[head][JOIN : JOIN + TAIL], dtype="<f4")
            require(a.tobytes() == b.tobytes(), "qd2_control_scores")
        controls[p] = trial
    return controls, check


def compare(control, changed):
    """Rows contain only counters and absolute deltas. Tail indices are one-based."""
    import numpy as np

    require(
        control.frames == changed.frames
        and control.frames - TAIL in LENGTHS
        and control.tail_sha256 == changed.tail_sha256,
        "qd2_misaligned",
    )
    different = np.any(
        control.vectors[-TAIL:].view(np.uint32)
        != changed.vectors[-TAIL:].view(np.uint32),
        axis=1,
    )
    require(not different[BOUND["vector"] - 1 :].any(), "qd2_vector_bound")
    rows = [dict(vector_diff=int(v)) for v in different]
    for name, gate in qf.GATES.items():
        # The last prefix score determines carry-in. Earlier pending windows
        # have no values, and cannot count as previous threshold crossings.
        a, b = [
            np.asarray(trial.scores[name][WINDOWS[name] - 1 :], dtype="<f4")
            for trial in (control, changed)
        ]
        diff = a[-TAIL:].view("<u4") != b[-TAIL:].view("<u4")
        require(not diff[BOUND[name] - 1 :].any(), "qd2_" + name + "_bound")
        ca, cb = a >= gate, b >= gate
        seen_a, seen_b = bool(ca[:-TAIL].any()), bool(cb[:-TAIL].any())
        for i, row in enumerate(rows):
            idx = i - TAIL
            x, y = bool(ca[idx]), bool(cb[idx])
            exclusive = y and not x
            reverse = x and not y
            fresh = not seen_a and not seen_b
            flags = dict(
                diff=diff[i],
                both=x and y,
                neither=not x and not y,
                changed_only=exclusive,
                control_only=reverse,
                changed_rise=y and not cb[idx - 1],
                control_rise=x and not ca[idx - 1],
                changed_carry=y and cb[idx - 1],
                control_carry=x and ca[idx - 1],
                changed_first=y and not seen_b,
                control_first=x and not seen_a,
                direct=exclusive and fresh,
                reverse=reverse and fresh,
                changed_only_prior=exclusive and not fresh,
                control_only_prior=reverse and not fresh,
            )
            row.update({f"{name}_{k}": int(v) for k, v in flags.items()})
            row[name + "_max_delta"] = abs(float(a[idx]) - float(b[idx]))
            seen_a |= x
            seen_b |= y
    return rows


class Summary:
    def __init__(self):
        self.frames = [Counter() for _ in range(TAIL)]
        self.pairs = Counter()
        self.last_diff = {key: Counter() for key in BOUND}

    def add(self, rows):
        require(len(rows) == TAIL, "qd2_frame_count")
        self.pairs["n"] += 1
        for dest, row in zip(self.frames, rows, strict=True):
            for key, value in row.items():
                if key.endswith("_max_delta"):
                    dest[key] = max(dest[key], value)
                else:
                    dest[key] += value
        for stage in BOUND:
            last = max(
                (i for i, r in enumerate(rows, 1) if r[stage + "_diff"]), default=0
            )
            self.last_diff[stage][str(last)] += 1
        # Count each pair at most once per event in the predeclared band.
        self.pairs.update(
            {
                key
                for row in rows[14:25]
                for key, value in row.items()
                if value and not key.endswith("_max_delta")
            }
        )

    def report(self):
        # An isolated equal score need not be the start of convergence.
        stable = {
            stage: {
                str(j): sum(n for last, n in hist.items() if int(last) < j)
                for j in (11, 15, 22, 26, 27)
            }
            for stage, hist in self.last_diff.items()
        }
        return dict(
            n=self.pairs["n"],
            stable_from=stable,
            pairs_15_25={
                k: self.pairs[k] for k in self.frames[0] if not k.endswith("_max_delta")
            },
            last_diff=self.last_diff,
            by_frame=self.frames,
        )


def measure(stimuli, replay, stream, heads):
    import numpy as np

    totals = Summary()
    groups = {k: defaultdict(Summary) for k in ("prefix", "tail", "length")}
    fingerprints = []
    checks = {}
    timing = Counter()
    for family, level in TAILS:
        key = f"{family}_{level}"
        t0 = time.perf_counter()
        full, stats = scene(family, level)
        tail = full[JOIN * FRAME : (JOIN + TAIL) * FRAME]
        t1 = time.perf_counter()
        controls, verification = certify(full, replay, stream, heads)
        checks[key] = dict(
            **stats,
            verification=verification,
            controls={str(p): c.fingerprints() for p, c in controls.items()},
        )
        t2 = time.perf_counter()
        timing.update(generate_s=t1 - t0, certify_s=t2 - t1)
        for group, samples in stimuli:
            for p, control in controls.items():
                wave = np.concatenate((samples[: p * FRAME], tail))
                require(
                    wave.size == (p + TAIL) * FRAME
                    and qf._sha(wave[p * FRAME :]) == stats["tail_sha256"],
                    "qd2_splice",
                )
                started = time.perf_counter()
                changed = scan(wave, stream, heads)
                timing["treatment_s"] += time.perf_counter() - started
                rows = compare(control, changed)
                fingerprints.append((key, group, p, changed.fingerprints()))
                for summary in (
                    totals,
                    groups["prefix"][group],
                    groups["tail"][key],
                    groups["length"][str(p)],
                ):
                    summary.add(rows)
    overall = totals.report()
    require(
        overall["n"] == PAIRS
        and {k: v.pairs["n"] for k, v in groups["prefix"].items()}
        == {"named": 216, "unnamed": 216, "background": 72},
        "qd2_incomplete",
    )
    late = overall["pairs_15_25"]
    criterion = dict(
        primary_exclusive_first=late["primary_direct"],
        primary_reverse=late["primary_reverse"],
        probe_exclusive_first=late["probe_direct"],
        probe_reverse=late["probe_reverse"],
        reproduced_in_matrix=bool(late["primary_direct"]),
    )
    evidence = dict(
        overall=overall,
        criterion=criterion,
        controls=checks,
        by={
            k: {group: s.report() for group, s in cells.items()}
            for k, cells in groups.items()
        },
        paired_input_scores_sha256=digest(fingerprints),
    )
    return dict(
        **evidence,
        measurements_sha256=digest(evidence),
        timings=dict(timing),
        settings=dict(
            hz=qf.HZ,
            frame=FRAME,
            lengths=list(LENGTHS),
            tail_start=JOIN,
            tail_frames=TAIL,
            late_inclusive=[15, 25],
            bounds=BOUND,
            windows=WINDOWS,
            gates=qf.GATES,
            seeds=qf.SEEDS,
            pulses=[list(x) for x in qf.PULSES],
            heads=qf.FILES,
            comparisons=PAIRS * TAIL,
            workers=1,
            threads=1,
            provider="CPUExecutionProvider",
        ),
    )


def paths(args):
    assets, target = qf._paths(args)
    bank = args.bank
    require(
        bank.is_absolute()
        and exp.outside(bank) == bank
        and bank.is_dir()
        and bank.name == "tune"
        and not target.is_relative_to(bank)
        and not bank.is_relative_to(assets)
        and not assets.is_relative_to(bank),
        "qd2_paths",
    )
    return assets, bank, target


def run(args):
    assets, bank, target = paths(args)
    src = source()
    start = datetime.now(UTC).isoformat()
    t0 = time.perf_counter()
    cpu = time.process_time()
    cases = validate(bank)
    stimuli = prefixes(bank, cases)
    t1 = time.perf_counter()
    replay, stream, heads, files, stamps, meta = qf.load_models(assets)
    t2 = time.perf_counter()
    result = measure(stimuli, replay, stream, heads)
    require(
        paths(args) == (assets, bank, target)
        and validate(bank) == cases
        and all(
            p.resolve() == p and exp.digest(p) == meta["sha256"][name]
            for name, p in files.items()
        )
        and exp.stamps(files) == stamps
        and source() == src,
        "qd2_changed_inputs",
    )
    result["timings"].update(
        bank_prefixes_s=t1 - t0,
        load_models_s=t2 - t1,
        elapsed_s=time.perf_counter() - t0,
        cpu_s=time.process_time() - cpu,
    )
    report = dict(
        schema="nexa-quiet-memory-v1",
        state="complete",
        preregistration=PROTOCOL,
        manifest_sha256=TUNE,
        source=src,
        runtime=meta,
        started=start,
        ended=datetime.now(UTC).isoformat(),
        synthetic_only=True,
        vad_measured=False,
        asr_measured=False,
        actions_measured=False,
        production_authorized_by_report=False,
        **result,
    )
    qf.publish(target, report)
    return report


def main(argv=None):
    parser = exp.Parser(description=__doc__, allow_abbrev=False)
    for name in ("assets", "bank", "output"):
        parser.add_argument("--" + name, required=True, type=Path)
    args = parser.parse_args(argv)
    for key in (
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
        "BLIS_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
    ):
        os.environ[key] = "1"
    try:
        report = run(args)
    except Exception:
        print("No se pudo validar la medición QD2.", file=sys.stderr)
        return 2
    print(
        json.dumps(
            dict(
                **report["criterion"], measurements_sha256=report["measurements_sha256"]
            ),
            sort_keys=True,
            allow_nan=False,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
