"""HF20-D. Compare the native private projection and reader to a window oracle.

Synthetic counts only. Enumerate actual reset outcomes for each known live
window, never the validators' residual inequalities. This checks the counter
contract, not whether a signal could produce a particular VAD trajectory.
"""

import itertools
import json
import subprocess
import sys

import mixed_voice_cross as mixed
import raw_pairs_cross as raw
import voice_pairs_cross as voice

BANDS = ("early", "sustained", "soft")
STATES = ("quiet", "brief", "sustained")
FIELDS = ("known", "peer_known", "active", "both")
SLOTS = tuple(itertools.product(range(3), repeat=2))
PREFIX = mixed.SIZE + 24
EMPTY = (0,) * 36
NAMES = tuple(
    f"pair_{band}_{key}" for band in voice.BANDS for key in voice.FIELDS
) + tuple(
    f"reset_{band}_{state}_{key}"
    for band, state, key in itertools.product(BANDS, STATES, FIELDS)
)


def _prefix(windows):
    # A window is (band, continuous live category, peer sign). Band 3
    # means mixed, category 3 means unknown. Both remain in the HF18 base.
    row = list(voice.BASE) + [0] * 24
    for band, state, peer in windows:
        start = voice.INDEX[band]
        row[start + 1] += 1
        row[start + 2] += peer
        known = int(state != 3)
        quiet = int(state == 0)
        sustained = int(state == 2)
        counts = (known, quiet, sustained, peer * known, peer * quiet, peer * sustained)
        for i, value in enumerate(counts, mixed.SIZE + 6 * band):
            row[i] += value
    return tuple(row)


def _possible(windows):
    # None is a missing live reset. The two observed signs and absence,
    # independently of peer sign, give the six possible window outcomes.
    eligible = [(SLOTS.index((b, s)), p) for b, s, p in windows if (b, s) in SLOTS]
    answers = set()
    for resets in itertools.product((None, 0, 1), repeat=len(eligible)):
        row = list(EMPTY)
        for (slot, peer), active in zip(eligible, resets, strict=True):
            if active is not None:
                for i, value in enumerate((1, peer, active, peer * active), 4 * slot):
                    row[i] += value
        answers.add(tuple(row))
    return answers


def _cell(slot, values):
    pos = slot * 4
    return EMPTY[:pos] + values + EMPTY[pos + 4 :]


def _isolated():
    for i, (band, state) in enumerate(SLOTS):
        group = f"{BANDS[band]}_{STATES[state]}"
        for n in (1, 2):
            for peers in range(n + 1):
                windows = [(band, state, int(k < peers)) for k in range(n)]
                prefix = _prefix(windows)
                allowed = _possible(windows)
                # Include one beyond each marginal even for a single window.
                for counts in itertools.product(range(n + 2), repeat=4):
                    candidate = _cell(i, counts)
                    yield group, prefix + candidate, candidate in allowed


def _neighbors():
    # Try every isolated single reset in every slot, including transfers to
    # the wrong band or row. Also require all valid two-reset assignments.
    probes = {
        _cell(slot, (1, peer, active, peer * active))
        for slot, peer, active in itertools.product(range(9), range(2), range(2))
    }
    events = itertools.product(range(4), range(4), range(2))
    for left, right in itertools.combinations_with_replacement(events, 2):
        if left[:2] == right[:2] and left[:2] in SLOTS:
            continue  # already exhaustive in _isolated
        if 3 in (left[0], right[0]):
            group = "mixed"
        elif 3 in (left[1], right[1]):
            group = "unknown"
        else:
            group = "same_band" if left[0] == right[0] else "cross_band"
        prefix = _prefix([left, right])
        allowed = _possible([left, right])
        candidates = probes | allowed
        if left[:2] in SLOTS and right[:2] in SLOTS and left[2] != right[2]:
            # Swap the peer signs while retaining both live categories and
            # all global marginals. Independent cell checks must catch this.
            candidates.update(_possible([(*left[:2], right[2]), (*right[:2], left[2])]))
        for candidate in sorted(candidates):
            yield group, prefix + candidate, candidate in allowed


def _cases():
    yield from _isolated()
    yield from _neighbors()
    empty = _prefix([]) + EMPTY
    yield "empty", empty, True
    for slot, (band, state) in enumerate(SLOTS):
        positive = _prefix([(band, state, 1)]) + _cell(slot, (1, 1, 1, 1))
        # Repeat an entire block up to the last permitted minute.
        for scale in (359, 360):
            yield "grant", tuple(scale * x for x in positive), scale == 359
        for i in range(PREFIX + 4 * slot, PREFIX + 4 * slot + 4):
            for high in (2**31, 2**63, raw.MAX):
                yield "overflow", positive[:i] + (high,) + positive[i + 1 :], False
    # Corrupt each older field individually, including the mixed assessment.
    # None can exceed the finite block budget even with no reset evidence.
    for i in range(PREFIX):
        yield "inherited", empty[:i] + (raw.MAX,) + empty[i + 1 :], False


def _accepted(reader, row):
    if len(row) != PREFIX + len(EMPTY):
        raise ValueError("width")
    coverage, floor = voice._message_parts(row[:PREFIX])
    bands = bytearray()
    for i in range(3):
        cells = bytearray()
        for j in range(3):
            pos = PREFIX + i * 12 + j * 4
            cells += mixed._message(j + 1, mixed._scalars(row[pos : pos + 4]))
        bands += mixed._message(i + 1, cells)
    floor += mixed._message(15, bands)
    try:
        data = reader["coverage_block"](
            coverage + mixed._message(12, floor), reset_pairs=True
        )
    except ValueError:
        return False
    expected = dict(zip(NAMES, row[mixed.SIZE :], strict=True))
    actual = {k: v for k, v in data.items() if k.startswith(("pair_", "reset_"))}
    if actual != expected or any(type(v) is not int for v in actual.values()):
        raise ValueError("projection")
    return True


def main():
    try:
        if len(sys.argv) != 1:
            raise ValueError("arguments")
        cases = list(_cases())
        report = raw._measure(
            cases,
            *mixed._sources(reset_pairs=True),
            accept=_accepted,
            pins=mixed.PINS,
        )
        report["oracle"] = raw._sha(bytes(48 + ok for _, _, ok in cases))
        report["ok"] &= report["oracle"] == report["rust"] == report["python"]
    except (ValueError, OSError, RuntimeError, subprocess.SubprocessError):
        print("HF20-D failed", file=sys.stderr)
        return 2
    print(json.dumps(report, sort_keys=True))
    return int(not report["ok"])


if __name__ == "__main__":
    raise SystemExit(main())
