"""VD54-N. Offline negative calibration with 24 artificial, speech-free signals.

Two silences and eleven paired patterns span 14 to 187 frames. Each pair
shares its waveform before scaling and S16 rounding. The two decode orders
use the same open reader. Only passes.json contains hypotheses. Counts are
per waveform in each order, including truncated outputs, never permissions.

Use a new ROOT/vd54n-<run> directory. Save the index digest from stdout
for --verify. Numeric counts go to stderr. Nonempty includes punctuation,
with_words follows measure.words, verb uses VD54-W switch directions and
negation uses the rate_views markers. These indicators can overlap.
"""

from contextlib import redirect_stderr, redirect_stdout
import os
from pathlib import Path
import platform
import re
import sys

import numpy as np

import experiment as exp
from experiment import Invalid, require
from hybrid_run import encode, sha
import measure
import profile_stage as stage
import rate_views as rate
import voice_design_pass as reader
import voice_design_words as words

HZ, FRAME = 16_000, 1_280
SEED = 540014
LEVELS = (128, 4096)
PLAN = "8bd3e697de15c03aa417a18be597c705b383b4336e915150cf6eb3b8b43aee79"


def _patterns():
    # Quantize one period before integer phase lookup and mixing. No resampling,
    # time-dependent seed or input files enter this schedule.
    t = np.arange(187 * FRAME, dtype=np.int64)
    table = np.rint(32767 * np.sin(2 * np.pi * np.arange(HZ) / HZ)).astype(np.int64)

    def tone(hz):
        return table[t * hz % HZ]

    yield "silence", np.zeros(14 * FRAME, dtype=np.int64)
    yield "silence", np.zeros(187 * FRAME, dtype=np.int64)

    white = (np.random.PCG64(SEED).random_raw(t.size) & 65535).astype(np.int64) - 32768
    yield "hiss", white[: 50 * FRAME]
    hum = 3 * tone(50) + tone(100)
    yield "hum", hum[: 71 * FRAME]
    air = np.convolve(white, np.ones(32, dtype=np.int64), mode="same")
    fan = air + hum + 3 * tone(240)
    yield "fan", fan[: 99 * FRAME]

    # Hard disconnect and opposite impulses at the mute and reconnect edges.
    gap = fan[: 80 * FRAME].copy()
    gap[13 * FRAME : 52 * FRAME] = 0
    gap[13 * FRAME - 1], gap[52 * FRAME] = 1_000_000, -1_000_000
    yield "reconnect", gap
    yield "dropouts", np.where((t // FRAME) % 20 < 13, fan, 0)
    yield "stuck_frame", np.tile(white[:FRAME], 72)
    edges = np.zeros(14 * FRAME, dtype=np.int64)
    edges[0], edges[7 * FRAME], edges[-1] = 1, -1, 1
    yield "clicks", edges

    yield "tone", tone(1000)[: 14 * FRAME]
    yield "dual_tone", (tone(697) + tone(1209))[: 40 * FRAME]
    # Fixed dot, dash and gap durations in frames. No text encoder.
    keying = np.repeat([1, 0, 1, 0, 1, 0, 1, 0], [1, 1, 3, 3, 3, 1, 1, 7])
    yield "morse", (tone(700) * keying[(t // FRAME) % keying.size])[: 80 * FRAME]
    harmonics = 4 * tone(120) + 2 * tone(240) + tone(360)
    yield "modulated", harmonics * (32768 + tone(4))


def signals():
    """Return a blind immutable PCM dictionary and its separate ordered ledger."""
    pcm, rows = {}, []
    for family, wave in _patterns():
        peak = int(np.abs(wave).max())
        for level in LEVELS if peak else (0,):
            codes = np.sign(wave) * ((np.abs(wave) * level + peak // 2) // max(peak, 1))
            raw = (codes.astype("<f4") * np.float32(1 / 32768)).tobytes()
            key = sha(raw)
            require(key not in pcm, "vd54n_duplicate")
            pcm[key] = np.frombuffer(raw, dtype="<f4")
            rows.append(
                dict(
                    family=family,
                    samples=wave.size,
                    peak_s16=level,
                    energy_s16=int(codes @ codes),
                    pcm_f32le_sha256=key,
                )
            )
    proof = dict(rate=HZ, format="mono-f32le", seed=SEED, count=len(pcm), rows=rows)
    _bound(pcm, proof)
    return pcm, proof


def _bound(pcm, proof):
    require(
        sha(encode(proof)) == PLAN
        and list(pcm) == [row["pcm_f32le_sha256"] for row in proof["rows"]]
        and all(
            x.dtype == np.dtype("<f4")
            and x.ndim == 1
            and x.flags.c_contiguous
            and not x.flags.writeable
            and sha(x) == key
            for key, x in pcm.items()
        ),
        "vd54n_pcm",
    )


def _markers(item):
    """A name or verb can occur anywhere, even in a negated or partial read."""
    text = item["text"]
    tokens = measure.words(text)
    return dict(
        nonempty=int(bool(text.strip())),
        with_words=int(bool(tokens)),
        name=int("nexa" in tokens),
        initial_nexa=int(tokens[:1] == ["nexa"]),
        verb=int(any(w in words._DIRECTION for w in tokens)),
        negation=int(bool(rate.markers(tokens))),
        cancellation=int("cancela" in tokens),
        literal_switch=int(words._literal(text, tokens) is not None),
        truncated=int(item["status"] == "truncated"),
    )


def _count(measured, summary):
    # The validated reverse traversal is aligned only for diagnostics.
    first, second = measured["passes"]
    rows = [
        dict(
            key=a["key"],
            forward=_markers(a["read"]),
            reverse=_markers(b["read"]),
            divergent=int(a["read"] != b["read"]),
        )
        for a, b in zip(first, reversed(second), strict=True)
    ]
    counts = dict(
        n=len(rows), divergent=summary["divergent"], differences=summary["differences"]
    )
    for order in ("forward", "reverse"):
        counts[order] = {k: sum(row[order][k] for row in rows) for k in rows[0][order]}
    return counts, rows


def _metadata(root, name):
    return dict(
        source=reader._code(),
        probes={
            f: exp.digest(exp.LAB / (f + ".py"))
            for f in (
                "voice_design_nonverbal",
                "measure",
                "granite_score",
                "rate_views",
                "spanish_adapter_score",
            )
        },
        environment=dict(
            python=platform.python_version(),
            machine=platform.machine(),
            system=sys.platform,
            numpy=np.__version__,
        ),
        context=reader._runtime(root, name),
    )


def run(root: Path, out: Path, name: str, verify: str | None = None) -> str:
    """Create one sealed result or recheck every byte without running inference."""
    require(
        type(name) is str
        and name in reader.MODELS
        and out.parent == root
        and re.fullmatch(r"vd54n-[a-z0-9-]{1,42}", out.name),
        "vd54n_args",
    )
    location = stage.private(root, folder=True)
    if verify is None:
        require(not os.path.lexists(out), "vd54n_exists")
    else:
        require(type(verify) is str and reader.PINS.fullmatch(verify), "vd54n_pin")
        stage.private(out, folder=True)
        index = stage.record(stage.locked(out / "index.json", verify), "vd54n_index")
        pin = index["files"]["passes.json"]
        require(type(pin) is str and reader.PINS.fullmatch(pin), "vd54n_passes")

    pcm, proof = signals()
    metadata = _metadata(root, name)
    before = encode(metadata)
    if verify is None:
        measured = reader._infer(root, name, pcm)
    else:
        measured = stage.record(stage.locked(out / "passes.json", pin), "vd54n_passes")
    _bound(pcm, proof)
    _, summary = reader._check_inference(name, measured, pcm)
    counts, rows = _count(measured, summary)
    files = {"passes.json": encode(measured)}
    files["index.json"] = encode(
        dict(
            schema="nexa-vd54n-v1",
            synthetic_only=True,
            physical_actions_measured=False,
            independent_validation=False,
            production_authorized_by_report=False,
            name=name,
            plan=PLAN,
            inputs=proof,
            **metadata,
            summary=summary,
            counts=counts,
            observations=rows,
            files={"passes.json": sha(files["passes.json"])},
        )
    )
    require(all(0 < len(v) <= stage.LIMIT for v in files.values()), "vd54n_size")
    require(
        before == encode(metadata) == encode(_metadata(root, name))
        and os.path.samestat(location, stage.private(root, folder=True)),
        "vd54n_drift",
    )
    if verify is None:
        stage.store_new(root, out, files)
        verify = sha(files["index.json"])
    reader._verify(out, verify, files)
    return verify


def main(argv=None):
    p = exp.Parser(description=__doc__, allow_abbrev=False)
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--name", required=True, choices=reader.MODELS)
    p.add_argument("--verify")
    args = p.parse_args(argv)
    try:
        # Keep Python decoder output out of both channels. The native Sherpa
        # diagnostic monitor still owns fd 2 during acquisition.
        with (
            open(os.devnull, "w") as sink,
            redirect_stdout(sink),
            redirect_stderr(sink),
        ):
            pin = run(args.root, args.out, args.name, args.verify)
        index = stage.record(stage.locked(args.out / "index.json", pin), "vd54n_index")
    except (
        Invalid,
        AttributeError,
        TypeError,
        ValueError,
        RuntimeError,
        OverflowError,
        KeyError,
        IndexError,
        OSError,
        ImportError,
    ):
        print("VD54-N invalid", file=sys.stderr)
        return 2
    print(encode(index["counts"]).decode(), end="", file=sys.stderr)
    print(pin)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
