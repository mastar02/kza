"""HF143-A. Synthetic common polls with no microphone or service."""

from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
import json
import math
import struct
import unittest

import room_energy as energy

ROOMS = ("escritorio", "living", "hall", "cocina")
EDGES = tuple(
    map(
        int,
        "0 1 4 16 32 40 64 72 88 100 131 150 158 159 197 256 328 512 1024 2048 4096 8192 16384 32768".split(),
    )
)


def _neighbor(units, step):
    (bits,) = struct.unpack("<I", struct.pack("<f", units / 32768))
    return struct.unpack("<f", struct.pack("<I", bits + step))[0]


def _fill(meter, levels, n=600):
    for _ in range(n):
        meter.add(levels)


def _same(value):
    return dict.fromkeys(ROOMS, value)


class RoomEnergyTests(unittest.TestCase):
    def test_closed_report_on_repeated_polls_and_no_shared_mutability(self):
        self.assertEqual(
            (energy.ROOMS, energy.BOUNDS, energy.POLLS), (ROOMS, EDGES, 600)
        )
        meter = energy.Energy()
        poll = _same(158.5 / 32768)
        with self.assertRaisesRegex(ValueError, "^incomplete$"):
            meter.report()
        _fill(meter, poll, 599)
        with self.assertRaisesRegex(ValueError, "^incomplete$"):
            meter.report()
        meter.add(poll)
        poll.clear()
        with self.assertRaisesRegex(ValueError, "^complete$"):
            meter.add(_same(1.0))
        result = meter.report()
        expected = {"polls": 600, "rooms": {}}
        for room in ROOMS:
            expected["rooms"][room] = {
                "histogram_s16": {str(x): (600 if x == 159 else 0) for x in EDGES},
                "upper_s16": dict.fromkeys(("p10", "p20", "p50", "p95", "p99"), 159),
                "peers": {
                    peer: {"peer_ge328_local_le72": 0, "both_ge328": 0}
                    for peer in ROOMS
                    if peer != room
                },
            }
        self.assertEqual(json.dumps(result, allow_nan=False), json.dumps(expected))
        result["rooms"]["hall"]["histogram_s16"]["159"] = -1
        result["rooms"]["living"]["peers"]["hall"].clear()
        self.assertEqual(meter.report(), expected)

    def test_every_inclusive_endpoint_and_adjacent_wire_values(self):
        meter = energy.Energy()
        expected = dict.fromkeys(map(str, EDGES), 0)
        for i, edge in enumerate(EDGES):
            meter.add(_same(edge / 32768))
            expected[str(edge)] += 1
            if edge:
                meter.add(_same(_neighbor(edge, -1)))
                expected[str(edge)] += 1
            if edge < 32768:
                meter.add(_same(_neighbor(edge, 1)))
                expected[str(EDGES[i + 1])] += 1
        remaining = 600 - sum(expected.values())
        _fill(meter, _same(-0.0), remaining)
        expected["0"] += remaining
        for table in meter.report()["rooms"].values():
            self.assertEqual(table["histogram_s16"], expected)

    def test_nearest_rank_at_last_member_of_each_bucket_and_empty_bins(self):
        meter = energy.Energy()
        for edge, count in [
            (0, 60),
            (4, 60),
            (72, 180),
            (150, 270),
            (328, 24),
            (32768, 6),
        ]:
            _fill(meter, _same(edge / 32768), count)
        self.assertEqual(
            meter.report()["rooms"]["hall"]["upper_s16"],
            {"p10": 0, "p20": 4, "p50": 72, "p95": 150, "p99": 328},
        )

    def test_directed_pairs_at_and_around_both_thresholds(self):
        a, b, c, d = ROOMS
        meter = energy.Energy()
        _fill(
            meter,
            {d: _neighbor(328, -1), b: 328 / 32768, c: _neighbor(72, 1), a: 72 / 32768},
            400,
        )
        _fill(meter, {a: 1.0, b: 0.0, c: _neighbor(328, 1), d: _neighbor(72, -1)}, 200)
        low_high = {(a, b): 400, (b, a): 200, (b, c): 200, (d, a): 200, (d, c): 200}
        for room, row in meter.report()["rooms"].items():
            for peer, counts in row["peers"].items():
                self.assertEqual(
                    counts["peer_ge328_local_le72"], low_high.get((room, peer), 0)
                )
                self.assertEqual(
                    counts["both_ge328"], 200 if {room, peer} == {a, c} else 0
                )

    def test_same_marginal_histograms_different_coincidence(self):
        together, apart = energy.Energy(), energy.Energy()
        high = 328 / 32768
        for x in [0.0, high]:
            _fill(together, _same(x), 300)
            _fill(apart, dict(_same(x), cocina=high - x), 300)
        a, b = [meter.report()["rooms"]["cocina"] for meter in (together, apart)]
        self.assertEqual(a["histogram_s16"], b["histogram_s16"])
        self.assertEqual(
            a["peers"]["hall"], {"peer_ge328_local_le72": 0, "both_ge328": 300}
        )
        self.assertEqual(
            b["peers"]["hall"], {"peer_ge328_local_le72": 300, "both_ge328": 0}
        )

    def test_invalid_polls_cannot_change_any_count_or_echo_a_value(self):
        class Level(float):
            pass

        class Room(str):
            pass

        class Mapping(dict):
            pass

        meter = energy.Energy()
        _fill(meter, _same(0.0), 599)
        missing = _same(1.0)
        del missing["cocina"]
        output = StringIO()
        with redirect_stdout(output), redirect_stderr(output):
            for wrong in (
                None,
                [],
                Mapping(_same(1.0)),
                missing,
                dict(missing, CANARY=0.0),
                dict(_same(1.0), CANARY=1.0),
                {**missing, Room("cocina"): 1.0},
            ):
                with self.assertRaisesRegex(ValueError, "^rooms$"):
                    meter.add(wrong)
            for wrong in (
                True,
                0,
                1,
                Level(1.0),
                None,
                "CANARY",
                math.nan,
                math.inf,
                -math.inf,
                -_neighbor(0, 1),
                _neighbor(32768, 1),
                1e-50,
                math.nextafter(72 / 32768, 1.0),
            ):
                with self.assertRaisesRegex(ValueError, "^rms$"):
                    meter.add(dict(missing, cocina=wrong))
        self.assertEqual(output.getvalue(), "")
        with self.assertRaisesRegex(ValueError, "^incomplete$"):
            meter.report()
        meter.add(_same(0.0))
        control = energy.Energy()
        _fill(control, _same(0.0))
        self.assertEqual(meter.report(), control.report())

    def test_only_order_independent_fixed_integer_counts_survive(self):
        def state(meter):
            self.assertFalse(hasattr(meter, "__dict__"))
            return {slot: getattr(meter, slot) for slot in meter.__slots__}

        def leaves(obj):
            if type(obj) is dict:
                return sum(leaves(value) for value in obj.values())
            if type(obj) is list:
                return sum(leaves(value) for value in obj)
            self.assertIs(type(obj), int)
            self.assertGreaterEqual(obj, 0)
            return 1

        forward, reverse = energy.Energy(), energy.Energy()
        size = 1 + len(ROOMS) * (len(EDGES) + 2 * (len(ROOMS) - 1))
        self.assertEqual(leaves(state(forward)), size)
        for i in range(600):
            forward.add(_same(i / 32768))
            reverse.add(_same((599 - i) / 32768))
        self.assertEqual(leaves(state(forward)), size)
        self.assertEqual(state(forward), state(reverse))
        self.assertEqual(forward.report(), reverse.report())
        self.assertEqual(leaves(forward.report()), size + 5 * len(ROOMS))
