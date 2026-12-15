"""Online decisions over one 80 ms observation. No PCM, crop or corpus metadata."""

from collections import Counter, deque
from dataclasses import dataclass

import rebind_reads as binder
from experiment import require
from name_cover import BANK_MIN, native_score

VAD = native_score(0.35)
RMS = native_score(0.002)
QUIET_VAD = native_score(0.20)
QUIET_RMS = native_score(0.0036)
PREFIX, TRAILING, SETTLE = 6, 4, 12
MAX_LENGTH, MIN_VOICE, INITIAL = 87, 3, 15
HEADS = (
    ("primary", binder.THRESHOLD),
    ("bank", BANK_MIN),
    ("probe", binder.PROBE_MIN),
)
RULE = dict(
    vad=VAD,
    rms=RMS,
    quiet_vad=QUIET_VAD,
    quiet_rms=QUIET_RMS,
    prefix=PREFIX,
    trailing=TRAILING,
    settle=SETTLE,
    max_length=MAX_LENGTH,
    min_voice=MIN_VOICE,
    initial=INITIAL,
    heads=HEADS,
)


def checked(value):
    require(binder.timing(value) and value <= 1, "invalid_frame")
    return native_score(value)


@dataclass(frozen=True, slots=True)
class Acoustic:
    vad: float
    rms: float

    def __post_init__(self):
        object.__setattr__(self, "vad", checked(self.vad))
        object.__setattr__(self, "rms", checked(self.rms))

    @property
    def quiet(self):
        return 0 < self.rms < QUIET_RMS and self.vad < QUIET_VAD

    @property
    def voiced(self):
        return self.rms >= RMS and self.vad >= VAD


@dataclass(frozen=True, slots=True)
class Cut:
    # Half-open frame boundaries. decided is the number of frames observed.
    start: int
    end: int
    onset: int
    decided: int
    quiet_before: int


class Segmenter:
    """Acoustic boundaries are independent of the presence of any name."""

    def __init__(self):
        self.seen = self.quiet = self.voiced = self.before = 0
        self.onset = None
        self.blocked = False
        self.counts = Counter()

    def abort(self, reason):
        if self.onset is not None:
            self.counts[reason] += 1
        self.onset = None
        self.blocked = True
        self.quiet = 0

    def step(self, sound: Acoustic) -> Cut | None:
        i = self.seen
        self.seen += 1
        if sound.rms == 0:
            self.counts["blank_frames"] += 1
            self.abort("blank_abort")
            return None
        if sound.quiet:
            self.quiet = min(self.quiet + 1, SETTLE)
            if self.quiet == SETTLE:
                self.blocked = False
                if self.onset is not None:
                    onset, self.onset = self.onset, None
                    if self.voiced < MIN_VOICE:
                        self.counts["short"] += 1
                        return None
                    return Cut(
                        onset - min(self.before, PREFIX),
                        self.seen - SETTLE + TRAILING,
                        onset,
                        self.seen,
                        self.before,
                    )
            return None
        quiet, self.quiet = self.quiet, 0
        if self.blocked:
            return None
        if self.onset is None:
            self.onset = i
            self.before = quiet
            self.voiced = 0
        self.voiced += sound.voiced
        if self.seen - self.onset + min(PREFIX, self.before) + TRAILING > MAX_LENGTH:
            self.abort("over_limit")
        return None

    def diagnostics(self):
        return {
            **{
                k: self.counts[k]
                for k in ("blank_frames", "blank_abort", "short", "over_limit")
            },
            "pending": int(self.onset is not None),
            "blocked": int(self.blocked),
        }


@dataclass(frozen=True, slots=True)
class Crossing:
    frame: int
    detector: str
    score: float


@dataclass(frozen=True, slots=True)
class Decision:
    cut: Cut
    reason: str
    evidence: Crossing | None


class Stream:
    """Observe crossings separately. Only filter a cut once it has closed."""

    def __init__(self):
        self.acoustic = Segmenter()
        # Include the full 12-frame preceding proof, the crop (including
        # padding), and the part of the closure not submitted to ASR.
        self.history = deque(maxlen=MAX_LENGTH + 2 * SETTLE)

    def step(self, sound: Acoustic, primary, bank, probe) -> Decision | None:
        values = tuple(checked(v) for v in (primary, bank, probe))
        frame = self.acoustic.seen
        for (head, minimum), value in zip(HEADS, values, strict=True):
            if value >= minimum:
                self.history.append(Crossing(frame, head, value))
                break
        cut = self.acoustic.step(sound)
        if cut is None:
            return None
        if cut.quiet_before < SETTLE:
            return Decision(cut, "prefix_short", None)
        # At most one crossing stored per frame. The bounded history
        # always covers this cut and its preceding proof.
        first = next(
            (e for e in self.history if cut.onset - SETTLE <= e.frame < cut.end),
            None,
        )
        if first is None:
            return Decision(cut, "absent", None)
        if first.frame < cut.onset:
            return Decision(cut, "prefix_collision", None)
        if first.frame - cut.onset >= INITIAL:
            return Decision(cut, "late", None)
        return Decision(cut, "initial", first)
