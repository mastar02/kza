"""An echo and an independent source collide only after the reduction."""

import summary_collision as lab
from producer_progress_model import Decision, Pick, play


def test_two_physical_inputs_differ_before_projection():
    echo = lab.render(lab.ECHO)
    pair = lab.render(lab.TWO)
    assert echo[0] == pair[0] and echo[2:] == pair[2:]
    assert echo[1] != pair[1]
    # Every subwindow has equal energy, not just the published whole and tail.
    assert tuple(map(abs, echo[1])) == tuple(map(abs, pair[1]))
    assert (
        [*map(lab.energy, echo)]
        == [*map(lab.energy, pair)]
        == [
            16_000_000,
            2_560_000,
            1_081_600,
            360_000,
        ]
    )
    # Align only for this independent physical check, never in the actor.
    direct = echo[0][16:80]
    reflected, local = echo[1][32:96], pair[1][32:96]
    assert all(5 * r == 2 * d for d, r in zip(direct, reflected, strict=True))
    assert sum(d * v for d, v in zip(direct, local, strict=True)) == 0
    assert not any(lab.render((lab.ORIGIN,))[1])
    assert lab.render((lab.TWO[1],))[1] == pair[1]


def test_projection_excludes_physical_truth_but_preserves_actor_fields():
    _, echo, a = lab.observe(lab.ECHO)
    _, two, b = lab.observe(lab.TWO)
    assert echo == two
    openings = [m for _, m in echo if m.kind == "open"]
    endings = [m for _, m in echo if m.kind == "closed"]
    assert [(x.low, x.high) for x in openings] == [
        (16, 16),
        (32, 32),
        (40, 40),
        (48, 48),
    ]
    assert [
        (x.lane, x.low, x.high, x.voice, x.confidence, x.peak, x.final) for x in endings
    ] == [
        (0, 80, 80, 100, 74, 700, 100),
        (1, 96, 96, 40, 74, 280, 40),
        (2, 104, 104, 26, 74, 182, 26),
        (3, 112, 112, 15, 74, 105, 15),
    ]
    assert a == b == Decision(145, Pick(0, True, False), "selected")
    assert play(echo, lab.GENERATIONS, 80, "timer") == play(
        two, lab.GENERATIONS, 80, "timer"
    )
    report = lab.report()
    assert report["source_rooms"] == [[0], [0, 1]]
    assert report["authority"] is False
    assert len(set(report["channel_sha256"])) == 2
    assert len(set(report["summaries_sha256"])) == 1


def test_energy_change_only_affects_second_level_fields_and_reverses_pick():
    _, original, before = lab.observe(lab.TWO)
    first, second = lab.TWO
    _, changed, after = lab.observe((first, second._replace(level=200)))
    diffs = [(a, b) for a, b in zip(original, changed, strict=True) if a != b]
    ((a, b),) = diffs
    assert a.event.lane == 1 and a.at == b.at
    assert a.event._replace(voice=200, peak=1400, final=200) == b.event
    assert before.pick.lane == 0 and after == Decision(
        145, Pick(1, True, False), "selected"
    )


def test_timing_change_detectable_at_one_tick_and_safe_at_touching_boundary():
    channels, original, before = lab.observe(lab.TWO)
    first, second = lab.TWO
    for start in (33, 80):
        traces, messages, after = lab.observe((first, second._replace(start=start)))
        assert list(map(lab.energy, traces)) == list(map(lab.energy, channels))
        assert messages != original
        bounds = [
            (m.kind, m.low, m.high)
            for _, m in messages
            if m.lane == 1 and m.kind != "advance"
        ]
        assert bounds == [("open", start, start), ("closed", start + 64, start + 64)]
        if start == 33:
            assert after == before
        else:
            assert after == Decision(145, Pick(), "uncertain_overlap")
