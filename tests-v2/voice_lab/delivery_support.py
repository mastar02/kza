"""FT66-H. Acoustic support at BA1's two nominal publication boundaries.

Only the sealed solo chronology and generation recipe enter the measurements.
Positions and deliveries are zero based. Profiles are near, far, pause, overlap
(0..3). Absent deliveries have no measured loss. Each aggregate counts waves
once, regardless of the number of affected ends. In incomplete rows the
activity counters count windows, with core restricted to the interior.
The bounds and activity probes neither replace FJ2 coverage nor establish
speech, intelligibility, phonemes, identity, permission or physical effects.

corpus.render keeps *up to* 480 samples outside each threshold crossing.
Those margins need not be silent. Interior excludes both possible margins.
corpus.generate reuses one synthesis across profiles except actual pauses.
Overlapping sources and S16 rails are excluded from direct measurements.
The second view is a consistency witness for one source, not a second trial.

All energies use S16 units squared. room_lower includes reflections.
direct_lower_ppm bounds the omitted fraction of the whole direct energy
from below in parts per million. Activity uses nonoverlapping 20 ms windows
fully inside each interval, anchored at the cut. The unframed remainder still
counts toward energy. 60 and 48 mean RMS >= -60 and -48 dBFS, as in VQ1.
Band activity uses a Hann-weighted 300..3400 Hz subspace. Shared activity
requires a positive lower bound on the real cross-power there and band
activity in both views. shared_over_floor60 also requires each direct band
to exceed its own reconstructed noise band. This is a power comparison,
not a masking model. Zero counts do not establish absence of signal.
"""

from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from corpus import HZ
import delivery_bank as bank
from delivery_echo_run import CASES
import delivery_reads
from delivery_replay import LEDGER
from experiment import require
from hybrid_run import encode, sha
import journey_crops
from late_prefix_residual import _floor
from signal_views import pcm_units

_PROFILES = ("near", "far", "pause", "overlap")
_ECHO = ((432, 0.31), (928, -0.18), (1760, 0.10))
_LEVEL = dict(far=0.016, pause=0.038)
_MARGIN = 480
_BLOCK = 320
_WINDOW = np.hanning(_BLOCK)
_SCALE = np.sqrt(2 / (_BLOCK * np.sum(_WINDOW**2)))


@dataclass
class _Track:
    raw: np.ndarray
    floor: np.ndarray
    direct: np.ndarray | None
    error: int
    rails: int


def _inverse(samples):
    """Undo just corpus.mix's causal three taps. Each source block is final."""
    out = samples.copy()
    width = _ECHO[0][0]
    for start in range(width, len(out), width):
        stop = min(start + width, len(out))
        for delay, weight in _ECHO:
            left = max(start, delay)
            if left < stop:
                out[left:stop] -= weight * out[left - delay : stop - delay]
    return out


def _track(root, c, entry):
    pcm, _ = journey_crops._tracks(root, c, "solo")[c["room"]]
    start, end = c["onset"], c["end"]
    if entry is not None:
        i, j = entry["begin"], entry["end"]
        require(
            0 <= i < j <= len(pcm)
            and sha(pcm[i:j]) == entry["key"]
            and entry["complete"] is (i <= start and j >= end),
            "ft66h_delivery",
        )
    q, noise = pcm_units(pcm), _floor(c)
    profile = c["profile"]
    overlap = profile == "overlap"
    before = start - (HZ // 2 if overlap else 0)
    stop = end + (0 if profile == "near" else _ECHO[-1][0])
    require(
        0 < before
        and stop < len(q) == len(noise) == c["samples"]
        and np.array_equal(q[:before], noise[:before])
        and (overlap or np.array_equal(q[stop:], noise[stop:])),
        "ft66h_background",
    )
    rails = int(np.count_nonzero((q == -32768) | (q == 32767)))
    require(0 <= c["clipped"] <= rails, "ft66h_rails")
    # LP6-W bounds the noise-subtracted mixture to two S16 units. The
    # inverse amplifies a uniform error by at most 1/(1-.31-.18-.10).
    # Six units leave >0.4 unit per sample for f32 reflection roundoff.
    direct = None
    error = 2 if profile == "near" else 6
    if not (rails or overlap):
        x = q[start:stop] - noise[start:stop]
        if profile != "near":
            x = _inverse(x)
            require(np.max(np.abs(x[end - start :])) <= error, "ft66h_echo_tail")
        direct = x[: end - start]
    return _Track(q[start:end], noise[start:end], direct, error, rails)


def _pair(near, other, profile):
    """One positive gain must explain every aligned sample, without shifting.

    The shared RMS and peak caps give level/0.055 <= gain <= 1. Intersect
    these constraints with each sample's interval using the worst-case error
    from both branches. No fitted gain is applied to the measurements.
    """
    x, y = near.direct, other.direct
    if x is None or y is None:
        return False
    require(
        x.ndim == y.ndim == 1
        and x.size == y.size > 0
        and np.any((np.abs(x) > near.error) & (np.abs(y) > other.error)),
        "ft66h_pair_support",
    )
    error = near.error + other.error
    mask = x != 0
    amp = np.abs(x[mask])
    signed = y[mask] * np.sign(x[mask])
    ratio = _LEVEL[profile] / 0.055
    # Below the 0.82 peak cap neither profile can have been peak-limited.
    capped = np.max(amp, initial=0.0) + near.error + 1 >= 0.82 * 32768
    low = np.max((signed - error) / amp, initial=ratio)
    high = np.min((signed + error) / amp, initial=1.0 if capped else ratio)
    require(low <= high and np.all(np.abs(y[~mask]) <= error), "ft66h_pair")
    return True


def _windows(x):
    # With a unit-norm Hann window, a pointwise perturbation of at most e
    # contributes at most e to this projected norm. The FFT bins are 50 Hz.
    f = np.fft.rfft(x * _WINDOW)[:, 6:69] * _SCALE
    size = np.sqrt(np.sum(np.abs(f) ** 2, axis=1))
    return f, size


def _activity(x, error, peer, head, floors=None):
    n = len(x) // _BLOCK
    start = len(x) % _BLOCK if head else 0
    span = slice(start, start + n * _BLOCK)
    frames = x[span].reshape(n, _BLOCK)
    rms = np.sqrt(np.mean(frames**2, axis=1)) - error
    f, band = _windows(frames)
    shared = np.zeros(n)
    clear = np.zeros(n, dtype=bool)
    if peer is not None:
        y, dy = peer
        g, other = _windows(y[span].reshape(n, _BLOCK))
        power = np.sum((f * np.conj(g)).real, axis=1)
        # Cauchy-Schwarz applied to the two error terms and their product.
        positive = power > error * other + dy * band + error * dy
        shared = np.where(positive, np.minimum(band - error, other - dy), 0)
        if floors is not None:
            (_, bed), (_, other_bed) = (
                _windows(q[span].reshape(n, _BLOCK)) for q in floors
            )
            clear = (band - error > bed) & (other - dy > other_bed)
    out = dict(
        blocks=n, shared_over_floor60=int(np.count_nonzero(clear & (shared >= 32.768)))
    )
    for db in (60, 48):
        limit = 32768 * 10 ** (-db / 20)
        for name, values in (
            ("active", rms),
            ("band", band - error),
            ("shared", shared),
        ):
            out[name + str(db)] = int(np.count_nonzero(values >= limit))
    return out


def _energy(x, error=0):
    return int(np.sum(np.square(np.maximum(np.abs(x) - error, 0))))


def _lost(track, peer, count, head):
    n = len(track.raw)
    lo, hi = (0, count) if head else (n - count, n)
    core = slice(max(lo, _MARGIN), min(hi, n - _MARGIN))
    out = dict(samples=count, interior=max(0, core.stop - core.start))
    if not count or track.direct is None:
        return out
    span = slice(lo, hi)
    x, error = track.direct, track.error
    raw, floor = track.raw[span], track.floor[span]
    lower = _energy(x[span], error)
    upper = int(np.ceil(np.sum((np.abs(x) + error) ** 2)))

    def activity(interval):
        paired = None if peer is None else (peer.direct[interval], peer.error)
        floors = None if peer is None else (track.floor[interval], peer.floor[interval])
        return _activity(x[interval], error, paired, head, floors)

    out.update(
        floor_energy=_energy(floor),
        room_lower=_energy(raw - floor, 2),
        direct_lower=lower,
        direct_lower_ppm=lower * 1_000_000 // upper,
        interior_lower=_energy(x[core], error),
        core=activity(core),
        **activity(span),
    )
    return out


def _observe(c, e, track, peer):
    n = len(track.raw)
    head = min(n, max(e["begin"] - c["onset"], 0)) if e else 0
    tail = min(n, max(c["end"] - e["end"], 0)) if e else 0
    require(
        head + tail <= n and (not e or e["complete"] is (head + tail == 0)),
        "ft66h_coverage",
    )
    return dict(
        head=_lost(track, peer, head, True),
        tail=_lost(track, peer, tail, False),
        measured=int(track.direct is not None),
        paired=int(peer is not None),
        rails=track.rails,
        rerendered=int(c["pause_ms"] > 0),
        overlap=int(c["profile"] == "overlap"),
    )


def _panel(root, cases, ledger):
    summaries = {k: Counter() for k in ("all", "request", "control", *_PROFILES)}
    incomplete = []
    delivery = 0
    rows = list(cases.values())
    pos = 0
    while pos < len(rows):
        width = 2 if rows[pos]["split"] == "tune" else 4
        group = rows[pos : pos + width]
        require(
            tuple(c["profile"] for c in group) == _PROFILES[:width], "ft66h_profiles"
        )
        near = group[0]
        tracks = []
        for p, c in enumerate(group):
            require(
                all(
                    c[f] == near[f]
                    for f in ("split", "voice_sha256", "length_scale", "speaker")
                )
                and c["seed"] == near["seed"] + p
                and (
                    c["pause_ms"]
                    or c["end"] - c["onset"] == near["end"] - near["onset"]
                ),
                "ft66h_recipe",
            )
            tracks.append(_track(root, c, ledger[c["id"]]))
        peers = [None] * width
        if _pair(tracks[0], tracks[1], "far"):
            peers[0], peers[1] = tracks[1], tracks[0]
        if (
            width == 4
            and not group[2]["pause_ms"]
            and _pair(tracks[0], tracks[2], "pause")
        ):
            peers[2] = tracks[0]
        for p, c in enumerate(group):
            e = ledger[c["id"]]
            row = _observe(c, e, tracks[p], peers[p])
            ends = row["head"], row["tail"]
            lost = bool(e and not e["complete"])
            if lost:
                incomplete.append(
                    dict(
                        position=pos + p,
                        delivery=delivery,
                        profile=p,
                        request=int(c["request"]),
                        kind=e["kind"],
                        leading_cut=int(e["leading_cut"]),
                        **row,
                    )
                )
            counts = dict(
                n=1,
                delivered=int(e is not None),
                absent=int(e is None),
                incomplete=int(lost),
                measured=row["measured"],
                paired=row["paired"],
                rails=int(row["rails"] > 0),
                rerendered=row["rerendered"],
                overlap=row["overlap"],
                measured_loss=int(lost and row["measured"]),
                paired_loss=int(lost and row["paired"]),
                head=int(bool(ends[0]["samples"])),
                tail=int(bool(ends[1]["samples"])),
                interior=int(any(d["interior"] for d in ends)),
                windowed=int(any(d.get("blocks", 0) for d in ends)),
                paired_windowed=int(
                    row["paired"] and any(d.get("blocks", 0) for d in ends)
                ),
                core_windowed=int(
                    any(d.get("core", {}).get("blocks", 0) for d in ends)
                ),
            )
            counts["paired_core_windowed"] = row["paired"] * counts["core_windowed"]
            for name in (
                "active60",
                "band60",
                "shared60",
                "shared_over_floor60",
                "active48",
                "band48",
                "shared48",
            ):
                counts[name] = int(any(d.get(name, 0) for d in ends))
                counts["core_" + name] = int(
                    any(d.get("core", {}).get(name, 0) for d in ends)
                )
            for k in ("all", "request" if c["request"] else "control", c["profile"]):
                summaries[k].update(counts)
            delivery += int(e is not None)
        pos += width
    return dict(
        **{k: dict(summaries[k]) for k in ("all", "request", "control")},
        by_profile={p: dict(summaries[p]) for p in _PROFILES},
        incomplete=incomplete,
    )


def load(root: Path):
    """Read only the pinned BA1 waveforms and original FJ2 delivery ledger."""
    with bank.run._evidence():
        cases, pcm, ledger, baseline = bank.load(root, delivery_reads.SPECS)
        require(
            len(cases) == 1204
            and len(pcm) == 312
            and list(cases) == list(ledger) == list(baseline)
            and sha(encode(cases)) == CASES
            and sha(encode(ledger)) == LEDGER
            and sha(encode(baseline)) == bank.BASELINE,
            "ft66h_bank",
        )
        result = _panel(root, cases, ledger)
        closing = bank.inputs.bank(root)
        require(
            result["all"]["delivered"] == 312
            and result["request"]["delivered"] == 132
            and list(closing) == list(cases)
            and sha(encode(closing)) == CASES,
            "ft66h_drift",
        )
        return result
