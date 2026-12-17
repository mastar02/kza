"""PR8-B. Generate each fixture in RAM, without reading a corpus or audio."""

from dataclasses import dataclass
from hashlib import sha256

import numpy as np

DIRECT = (0, 112, 272, 432)
SHIFTS = (-192, -128, -64, 0, 64, 96, 112, 128, 192)
RATES = (-1000, -100, 0, 100, 1000)
END = 30_000
LENGTH = 32_768


@dataclass(frozen=True)
class Scene:
    family: str
    delays: tuple[int, ...] | None = DIRECT
    signs: int = 0
    echo: bool = False
    control: str = ""
    period: int = 0
    seed: int = 0
    shift: int = 0
    ppm: int = 0

    def arrival(self, t):
        if self.delays is None:
            return None
        # Direct path in millionths of a sample, independent of the
        # interpolated PCM. A tied first arrival has no winning label.
        a, *others = self.delays
        times = [(a + self.shift) * 10**6 + t * self.ppm, *(d * 10**6 for d in others)]
        first = min(times)
        return times.index(first) if times.count(first) == 1 else None

    def truth(self):
        unsupported = None
        if self.family == "edge" and self.delays[-1] >= 800:
            unsupported = "outside"
        elif 0 < self.signs < 15:
            unsupported = "mixed_sign"
        elif self.control and self.control != "margin":
            unsupported = self.control
        return dict(
            origin=None if self.delays is None else 0,
            initial=self.arrival(0),
            final=self.arrival(END),
            unsupported=unsupported,
        )


def scenes():
    return (
        *(Scene("edge", (0, 64, 799, d)) for d in (*range(795, 806), 1280)),
        *(Scene("polarity", signs=s, echo=e) for e in (False, True) for s in range(16)),
        Scene("control", None, control="silence"),
        Scene("control", None, control="unrelated", seed=71),
        Scene("control", control="mute"),
        Scene("control", (0, 0, 272, 432), control="tie"),
        Scene("control", (0, 63, 272, 432), control="short"),
        Scene("control", (0, 64, 272, 432), control="margin"),
        *(
            Scene("clock", period=period, seed=seed, shift=q, ppm=p)
            for period, seed in ((113, 17), (149, 29))
            for q in SHIFTS
            for p in RATES
        ),
    )


def _short(s):
    data = np.zeros((4, 4096), np.float32)
    if s.control == "unrelated":
        rng = np.random.Generator(np.random.PCG64(s.seed))
        noise = rng.integers(-8192, 8193, data.shape, dtype=np.int64)
        data[:] = noise / 32768
    if s.delays is not None:
        for r, d in enumerate(s.delays):
            gain = (0.25, 1.0, 0.125, 0.75)[r] * (-1 if s.signs & (1 << r) else 1)
            if r == 3 and s.control == "mute":
                continue
            data[r, 512 + d] = gain
            if s.echo:
                data[r, 513 + d] = gain * r / 256
    return data


def _sample(x, offset, ppm):
    # Invert the affine clock separately at every output sample. Use
    # integer numerators through interpolation, including both zero tails.
    den = 10**6 + ppm
    ticks = (np.arange(LENGTH, dtype=np.int64) - offset) * 10**6
    i, fraction = np.divmod(ticks, den)
    padded = np.pad(x, 1)
    left = padded.take(i + 1, mode="clip")
    right = padded.take(i + 2, mode="clip")
    return ((left * (den - fraction) + right * fraction) / (den * 32768)).astype(
        np.float32
    )


def _clock(s):
    rng = np.random.Generator(np.random.PCG64(s.seed))
    source = rng.integers(-3072, 3073, END + 1, dtype=np.int64)
    source += 96 * (np.arange(END + 1) % s.period) - 48 * (s.period - 1)
    source[9000:10600] = 0
    source[19500:21100] = 0
    data = np.empty((4, LENGTH), np.float32)
    for r, d in enumerate(s.delays):
        offset = 1024 + d + (s.shift if r == 0 else 0)
        voice = _sample(source, offset, s.ppm if r == 0 else 0)
        gain = np.float32((0.55, 1.95, 1.10, 1)[r])
        scale = np.float32((1, 0.47, 0.27, 0.15)[r])
        bits = rng.integers(0, 2, LENGTH, dtype=np.int64)
        noise = np.where(bits, np.float32(0.002), np.float32(-0.002))
        data[r] = gain * (scale * voice + noise)
    return data


def channels(scene):
    data = _clock(scene) if scene.family == "clock" else _short(scene)
    if not (np.isfinite(data).all() and np.abs(data).max() <= 1):
        raise ValueError("pr8b_signal")
    data.flags.writeable = False
    return tuple(data)


def hashes(waves):
    return [sha256(x.astype("<f4", copy=False)).hexdigest() for x in waves]
