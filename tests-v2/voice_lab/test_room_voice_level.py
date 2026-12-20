"""HF145-A. Script the snapshot lock, VAD decision, veto and Drop in memory."""

import json
import math
import struct
import unittest

import room_voice_level as lab

GUARD = (
    "normal strict cooldown strict_blocked cooldown_blocked strict_blocked_voice "
    "cooldown_blocked_voice normal_voice strict_voice cooldown_voice"
).split()
MAX = (1 << 64) - 1
POLLS = 2400
EDGES = (36, 72, 159, 197, 328)


def _neighbor(units, step):
    (bits,) = struct.unpack("<I", struct.pack("<f", units / 32768))
    return struct.unpack("<f", struct.pack("<I", bits + step))[0] * 32768


class Wire:
    """One MicrophoneFrames owner with arbitrary historical counter lag."""

    def __init__(self, lag=7):
        self.frames = 100 + lag
        self.guard = dict.fromkeys(GUARD, 0)
        self.guard.update(normal=100, normal_voice=16)
        self.pending = None

    def capture(self, units):
        self.frames += 1
        self.rms = units / 32768
        self.flush()

    def observe(self, probability, state="normal"):
        assert self.pending is None
        self.pending = state, 0.5 <= probability <= 1.0

    def flush(self, blocked=False):
        if self.pending is not None:
            state, voice = self.pending
            self.pending = None
            self.guard[state] += 1
            self.guard[state + "_voice"] += int(voice)
            if blocked:
                assert state in ("strict", "cooldown")
                self.guard[state + "_blocked"] += 1
                self.guard[state + "_blocked_voice"] += int(voice)

    def poll(self):
        return self.frames, self.rms, self.guard.copy()

    def frame(self, units=328, probability=0.9, state="normal", blocked=False):
        self.capture(units)
        self.observe(probability, state)
        if blocked:
            self.flush(True)
        return self.poll()


def _finish(polls):
    meter = lab.Alignment()
    for p in polls:
        meter.add(*p)
    for _ in range(POLLS - len(polls)):
        meter.add(*polls[-1])
    return meter.report()


def _windows(bits, size):
    return sum(all(bits[i : i + size]) for i in range(len(bits) - size + 1))


class AlignmentTests(unittest.TestCase):
    def test_exact_55_ms_cadence_over_80_ms_frames_and_closed_schema(self):
        self.assertEqual(
            (lab.POLLS, lab.INTERVAL_MS, lab.THRESHOLDS, lab.GUARD),
            (POLLS, 55, EDGES, GUARD),
        )
        wire = Wire()
        meter = lab.Alignment()
        frames = []
        for i in range(POLLS):
            if i * 55 // 80 == len(frames):
                j = len(frames)
                level = (0, 36, 72, 158, 197, 328, 32768)[j // 17 % 7]
                probability = 0.5 if j % 23 < 17 else _neighbor(16384, -1) / 32768
                wire.frame(level, probability)
                frames.append((level, j % 23 < 17))
            meter.add(*wire.poll())
        self.assertEqual(len(frames), 1650)
        aligned = frames[:-2]
        expected = dict(
            polls=2400,
            span_frames=1649,
            observations=1649,
            voice_observations=sum(int(v) for _, v in frames[:-1]),
            blocked=0,
            blocked_voice=0,
            duplicates=750,
            duplicate_flushes=0,
            gaps=0,
            gap_frames=0,
            aligned=1648,
            aligned_voice=sum(int(v) for _, v in aligned),
            unconfirmed=1,
        )
        for threshold in (0, *EDGES):
            hits = [v and level >= threshold for level, v in aligned]
            name = "voice"
            if threshold:
                name += f"_ge{threshold}"
                expected[name] = sum(hits)
                expected[f"level_ge{threshold}"] = sum(
                    x >= threshold for x, _ in aligned
                )
            for n in (3, 10):
                expected[f"{name}_windows_{n}"] = _windows(hits, n)
        result = meter.report()
        self.assertEqual(result, expected)
        self.assertEqual(set(lab.FIELDS), set(expected))
        self.assertTrue(all(type(n) is int and n >= 0 for n in result.values()))
        self.assertEqual(json.loads(json.dumps(result, allow_nan=False)), expected)
        result.clear()
        self.assertEqual(meter.report(), expected)

    def test_voice_belongs_to_previous_level_at_both_edges(self):
        for high_voice in (True, False):
            with self.subTest(high_voice=high_voice):
                w = Wire()
                out = _finish(
                    [
                        w.frame(328, float(high_voice)),
                        w.frame(0, float(not high_voice)),
                        w.frame(328, 1.0),
                        w.frame(0),
                    ]
                )
                self.assertEqual(
                    (out["aligned"], out["aligned_voice"], out["level_ge328"]),
                    (2, 1, 1),
                )
                self.assertEqual(out["voice_ge328"], int(high_voice))
                self.assertEqual(
                    (out["voice_observations"], out["unconfirmed"]), (2, 1)
                )

    def test_f32_neighbors_and_sliding_windows(self):
        for t in EDGES:
            with self.subTest(threshold=t):
                w = Wire()
                polls = [
                    w.frame(_neighbor(t, side))
                    for side in (-1, 0, 1)
                    for _ in range(10)
                ]
                out = _finish(polls + [w.frame(), w.frame()])
                self.assertEqual(
                    (out["voice_windows_3"], out["voice_windows_10"]), (28, 21)
                )
                self.assertEqual(out[f"level_ge{t}"], 20)
                self.assertEqual(out[f"voice_ge{t}"], 20)
                self.assertEqual(out[f"voice_ge{t}_windows_3"], 18)
                self.assertEqual(out[f"voice_ge{t}_windows_10"], 11)

    def test_gap_confirms_the_preceding_pair_but_breaks_runs(self):
        w = Wire()
        polls = [w.frame() for _ in range(4)]
        for _ in range(11):
            w.frame()
        polls.extend(w.frame() for _ in range(5))
        out = _finish(polls)
        self.assertEqual(
            (out["gaps"], out["gap_frames"], out["span_frames"]), (1, 12, 19)
        )
        self.assertEqual((out["observations"], out["voice_observations"]), (19, 19))
        self.assertEqual((out["aligned"], out["aligned_voice"]), (6, 6))
        self.assertEqual((out["voice_windows_3"], out["voice_ge328_windows_3"]), (2, 2))
        self.assertEqual(out["voice_windows_10"], 0)

    def test_early_block_during_duplicate_credits_only_its_predecessor(self):
        w = Wire()
        polls = [w.frame() for _ in range(3)]
        polls.append(w.frame(state="strict"))
        w.flush(blocked=True)
        w.flush(blocked=True)  # no second credit
        polls.append(w.poll())
        polls.extend(w.frame() for _ in range(5))
        out = _finish(polls)
        self.assertEqual(
            (out["blocked"], out["blocked_voice"], out["duplicate_flushes"]), (1, 1, 1)
        )
        self.assertEqual((out["span_frames"], out["duplicates"]), (8, 2391))
        self.assertEqual((out["observations"], out["voice_observations"]), (8, 8))
        self.assertEqual((out["aligned"], out["voice_windows_3"]), (6, 2))

    def test_coalesced_and_back_to_back_blocks_cannot_supply_a_level(self):
        w = Wire()
        polls = [
            w.frame(),
            w.frame(0, 0.1, "strict", True),  # two observations
            w.frame(0, 0.9, "cooldown", True),  # one blocked observation
            w.frame(36),  # no observation
            w.frame(0),
            w.frame(0),
        ]
        out = _finish(polls)
        self.assertEqual((out["blocked"], out["blocked_voice"]), (2, 1))
        self.assertEqual((out["observations"], out["voice_observations"]), (5, 4))
        self.assertEqual(
            (out["aligned"], out["voice_ge36"], out["level_ge72"]), (1, 1, 0)
        )

    def test_first_poll_offset_can_hide_an_early_block(self):
        for lag in (0, 7):
            with self.subTest(lag=lag):
                w = Wire(lag)
                a = w.frame(328, 0.1, "strict", True)
                w.frame(0, 0.9, "strict")
                w.flush()  # Drop at B, so the new observation belongs to B.
                b = w.poll()
                out = _finish([a, b])
                self.assertEqual(
                    (out["observations"], out["voice_observations"]), (1, 1)
                )
                self.assertEqual((out["aligned"], out["voice_ge328"]), (0, 0))
                # Only a pre-existing deficit allows another explanation
                # with A pending and the block belonging to an older frame.
                self.assertEqual(out["unconfirmed"], int(lag > 0))
                if lag == 0:
                    with self.assertRaisesRegex(ValueError, "^alignment$"):
                        _finish([a, b, w.frame()])
                else:
                    other = Wire(lag - 1)
                    other.frame(0, 0.1, "strict", True)
                    self.assertEqual(other.frame(328, 0.9, "strict"), a)
                    self.assertEqual(other.frame(0, 0.1, "strict"), b)
                    out = _finish([a, b, other.frame()])
                    self.assertEqual((out["aligned"], out["voice_ge328"]), (1, 1))

    def test_observed_early_block_then_drop_is_never_provisional(self):
        for lag in (0, 7):
            with self.subTest(lag=lag):
                w = Wire(lag)
                polls = [w.frame(328, 0.1, "strict")]
                w.flush(blocked=True)
                polls.append(w.poll())  # The duplicate identifies A's block.
                w.frame(0, 0.9)
                w.flush()
                polls.append(w.poll())
                out = _finish(polls)
                self.assertEqual((out["observations"], out["blocked"]), (2, 1))
                self.assertEqual(
                    (out["voice_observations"], out["blocked_voice"]), (1, 0)
                )
                self.assertEqual((out["aligned"], out["unconfirmed"]), (0, 0))
                with self.assertRaisesRegex(ValueError, "^alignment$"):
                    _finish(polls + [w.frame()])

    def test_terminal_flush_on_duplicate_cannot_confirm_a_pair_or_restart(self):
        w = Wire()
        polls = [w.frame(), w.frame()]
        self.assertEqual(_finish(polls)["unconfirmed"], 1)
        w.flush()
        polls.append(w.poll())
        out = _finish(polls)
        self.assertEqual((out["observations"], out["duplicate_flushes"]), (2, 1))
        self.assertEqual((out["aligned"], out["unconfirmed"]), (0, 0))
        with self.assertRaisesRegex(ValueError, "^alignment$"):
            _finish(polls + [w.frame()])

    def test_early_block_on_duplicate_still_allows_a_successor(self):
        w = Wire()
        polls = [w.frame(), w.frame(0, 0.1, "strict")]
        w.flush(blocked=True)
        polls.append(w.poll())
        self.assertEqual(_finish(polls)["unconfirmed"], 1)
        out = _finish(polls + [w.frame(0)])
        self.assertEqual(
            (out["aligned"], out["voice_ge328"], out["unconfirmed"]), (1, 1, 0)
        )

    def test_advance_and_drop_together_still_confirm_the_preceding_pair(self):
        w = Wire()
        polls = [w.frame(), w.frame(0, 0.1)]
        w.frame(0, 0.1)
        w.flush()
        polls.append(w.poll())
        out = _finish(polls)
        self.assertEqual((out["observations"], out["voice_observations"]), (3, 1))
        self.assertEqual(
            (out["aligned"], out["voice_ge328"], out["unconfirmed"]), (1, 1, 0)
        )
        with self.assertRaisesRegex(ValueError, "^alignment$"):
            _finish(polls + [w.frame()])

    def test_block_before_capture_may_also_be_seen_in_the_next_poll(self):
        w = Wire()
        a = w.frame(328, 0.9, "strict")
        w.flush(blocked=True)
        out = _finish([a, w.frame(36), w.frame(0), w.frame(328)])
        self.assertEqual((out["observations"], out["blocked_voice"]), (3, 1))
        self.assertEqual(
            (out["aligned"], out["level_ge36"], out["voice_ge72"]), (1, 1, 0)
        )

    def test_only_one_exact_series_and_no_raw_state_after_completion(self):
        meter = lab.Alignment()
        w = Wire()
        f, rms, guard = w.frame()
        before = guard.copy()
        meter.add(f, rms, guard)
        guard.clear()
        for _ in range(POLLS - 2):
            meter.add(f, rms, before)
        with self.assertRaisesRegex(ValueError, "^alignment$"):
            meter.report()
        meter.add(f, rms, before)
        result = meter.report()
        self.assertEqual(result["duplicates"], POLLS - 1)
        self.assertEqual(result["aligned"], 0)
        self.assertEqual(result["span_frames"], 0)
        self.assertEqual(result["observations"], 0)
        self.assertIsNone(meter._last)
        self.assertIsNone(meter._pending)
        with self.assertRaisesRegex(ValueError, "^alignment$"):
            meter.add(*w.frame())
        self.assertEqual(meter.report(), result)

    def test_negative_wire_zero_rejected_even_without_a_preceding_level(self):
        negative_zero = struct.unpack("<f", struct.pack("<I", 1 << 31))[0]
        w = Wire()
        meter = lab.Alignment()
        a, b, c = w.frame(0), w.frame(0), w.frame(0)
        for poll in (a, a, b):
            with self.assertRaisesRegex(ValueError, "^alignment$"):
                meter.add(poll[0], negative_zero, poll[2])
            meter.add(*poll)
        for _ in range(POLLS - 3):
            meter.add(*c)
        self.assertEqual(meter.report(), _finish([a, a, b, c]))

    def test_final_provisional_pair_survives_in_counts_only(self):
        w = Wire()
        meter = lab.Alignment()
        for _ in range(POLLS):
            meter.add(*w.frame())
        self.assertIsNone(meter._last)
        self.assertIsNone(meter._pending)
        self.assertFalse(meter._states)
        self.assertFalse(meter._runs)
        out = meter.report()
        self.assertEqual((out["aligned"], out["unconfirmed"]), (POLLS - 2, 1))

    def test_abort_releases_incomplete_or_complete_series_and_is_final(self):
        for n in (0, 4, POLLS):
            with self.subTest(n=n):
                meter = lab.Alignment()
                w = Wire()
                try:
                    for _ in range(n):
                        meter.add(*w.frame())
                    if n == POLLS:
                        saved = meter.report()
                    elif n:
                        self.assertIsNotNone(meter._pending)
                        with self.assertRaisesRegex(ValueError, "^alignment$"):
                            meter.add(*w.frame(-1))
                finally:
                    meter.abort()
                meter.abort()
                self.assertIsNone(meter._last)
                self.assertIsNone(meter._pending)
                self.assertFalse(meter._states)
                self.assertFalse(meter._runs)
                self.assertFalse(meter._counts)
                with self.assertRaisesRegex(ValueError, "^alignment$"):
                    meter.add(*w.frame())
                with self.assertRaisesRegex(ValueError, "^alignment$"):
                    meter.report()
                if n == POLLS:
                    self.assertEqual(saved["aligned"], POLLS - 2)

    def test_bad_snapshots_are_rejected_without_charging_a_poll(self):
        class Guard(dict):
            pass

        class Room(str):
            pass

        f, rms, g = Wire().frame()
        missing = g.copy()
        del missing["normal"]
        meter = lab.Alignment()
        for bad in (
            None,
            Guard(g),
            missing,
            dict(missing, CANARY=100),
            dict(g, CANARY=1),
            {**missing, Room("normal"): 100},
            dict.fromkeys(GUARD, 0),
            dict(g, normal=f + 1),
            dict(g, normal_voice=101),
            dict(g, strict=3, strict_blocked=2, strict_voice=2),
            dict(g, strict=1, strict_blocked_voice=1, strict_blocked=1),
            dict(g, cooldown=1, cooldown_blocked_voice=1, cooldown_voice=1),
            dict(g, cooldown=1, cooldown_blocked=2),
        ):
            with self.assertRaisesRegex(ValueError, "^alignment$"):
                meter.add(f, rms, bad)
        for bad in (-1, True, 1.0, "CANARY", MAX, MAX + 1):
            with self.assertRaisesRegex(ValueError, "^alignment$"):
                meter.add(bad, rms, g)
            with self.assertRaisesRegex(ValueError, "^alignment$"):
                meter.add(f, rms, dict(g, strict=bad))
        for bad in (
            None,
            "CANARY",
            True,
            0,
            1,
            math.nan,
            math.inf,
            -math.inf,
            -1e-9,
            1.0001,
            1e-50,
            math.nextafter(rms, 1.0),
        ):
            with self.assertRaisesRegex(ValueError, "^alignment$"):
                meter.add(f, bad, g)
        for _ in range(POLLS):
            meter.add(f, rms, g)
        self.assertEqual(meter.report()["duplicates"], POLLS - 1)

    def test_monotonic_totals_alone_cannot_prove_a_valid_transition(self):
        w = Wire()
        f, rms, g = w.frame()
        g.update(strict=4, strict_voice=1, strict_blocked=1)
        meter = lab.Alignment()
        meter.add(f, rms, g)
        for step, changed in [
            (-1, {}),
            (13, {"normal": 113}),
            (0, {"normal": 102}),
            (1, {"normal": 103}),
            (2, {}),
            (1, {"normal": 101, "strict": 3}),
            (1, {"normal": 101, "normal_voice": 15}),
            (1, {"normal": 101, "normal_voice": 18}),
            (1, {"strict": 5, "strict_blocked": 2, "strict_voice": 2}),
            (1, {"strict": 5, "strict_blocked_voice": 1}),
        ]:
            with self.assertRaisesRegex(ValueError, "^alignment$"):
                meter.add(f + step, rms, dict(g, **changed))
        with self.assertRaisesRegex(ValueError, "^alignment$"):
            meter.add(f, _neighbor(328, 1) / 32768, g)
        # A subsequent good pair still starts at the original poll.
        b = (f + 1, 0.0, dict(g, normal=101, normal_voice=17))
        c = (f + 2, 0.0, dict(g, normal=102, normal_voice=17))
        meter.add(*b)
        for _ in range(POLLS - 2):
            meter.add(*c)
        self.assertEqual(meter.report(), _finish([(f, rms, g), b, c]))

    def test_local_deltas_can_be_possible_but_globally_inconsistent(self):
        w = Wire()
        a = w.frame()
        b = w.frame(state="strict", blocked=True)
        # B already flushed both its predecessor and its own vote. A
        # second flush for B cannot happen, even with spare historical lag.
        f, rms, guard = b
        with self.assertRaisesRegex(ValueError, "^alignment$"):
            _finish([a, b, (f, rms, dict(guard, strict=2, strict_blocked=2))])
        # Without any prior block a new frame cannot add zero observations.
        with self.assertRaisesRegex(ValueError, "^alignment$"):
            _finish([a, (a[0] + 1, 0.0, a[2])])

    def test_valid_counts_near_u64_limit_cannot_saturate(self):
        g = dict.fromkeys(GUARD, 0)
        g["normal"] = MAX - 3
        meter = lab.Alignment()
        meter.add(MAX - 2, 1.0, g)
        meter.add(MAX - 1, 1.0, dict(g, normal=MAX - 2))
        with self.assertRaisesRegex(ValueError, "^alignment$"):
            meter.add(MAX, 1.0, dict(g, normal=MAX - 1))
