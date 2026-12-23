"""Reduced, entirely synthetic order, timing and veto examples for HX885."""

from copy import deepcopy

import pytest

from experiment import Invalid
from hybrid_run import encode, sha
import temporal_endpoint_compare as r
import test_temporal_endpoint_score as f

LOG = b"\nrunning 1 test\ntest inference_cache::late_tick::temporal_capture ... ok\n\ntest result: ok. 1 passed; 0 failed; 0 ignored; 0 measured; 119 filtered out; finished in 49.51s\n\n"
TIME = b"49.54 19.47 1.98 2921456\n"


def test_linux_time_preserves_wall_cpu_and_physical_units():
    assert r._cost(LOG, TIME) == dict(
        wall_ms=49540, user_ms=19470, system_ms=1980, rss_kib=2921456
    )


@pytest.mark.parametrize(
    "log,raw",
    [
        (LOG.replace(b"1 passed", b"0 passed"), TIME),
        (LOG * 2, TIME),
        (LOG.replace(b"... ok", b"... FAILED"), TIME),
        (LOG, TIME[:-1]),
        (LOG, b"1 2 3 4\n"),
        (LOG, b"1.00 -0.10 1.00 2\n"),
        (LOG, TIME * 2),
        (LOG, b"0.00 0.02 0.01 12\n"),
    ],
)
def test_partial_or_failed_process(log, raw):
    with pytest.raises(Invalid):
        r._cost(log, raw)


def test_pinned_file_and_length(tmp_path):
    p = tmp_path.resolve() / "report"
    p.write_bytes(TIME)
    assert r._read(p, sha(TIME)) == TIME
    with pytest.raises(Invalid, match="hx885_file"):
        r._read(p, sha(TIME), len(TIME) - 1)
    p.write_bytes(TIME + b" ")
    with pytest.raises(Invalid, match="hx885_digest"):
        r._read(p, sha(TIME))


def _grid():
    cases, base, trial, ticks = f._rows(f.OFF, f.NEGATED, f.UNNAMED)
    ticks[f.UNNAMED] = None
    for k in cases:
        f._publish(trial[k], f.fake._clip())
    states = {a: {} for a in r.ARMS}
    clocks = {a: {} for a in r.ARMS}
    for a in r.ARMS:
        for k, t in ticks.items():
            offset = {"budget": 0, "geometry": 0, "delayed": 1, "instant": -1}.get(a)
            enabled = offset is not None and (t is not None or a == "geometry")
            clocks[a][k] = 40 + offset if enabled else None
            states[a][k] = r.observation((trial if enabled else base)[k])
    return cases, states, clocks


def test_timing_change_and_control_outside_submitted_mask_are_different():
    cases, states, ticks = _grid()
    states["delayed"][f.OFF] = states["silent"][f.OFF]
    states["instant"][f.NEGATED]["dropped"] = 1
    out = r._sensitivity(cases, states, ticks)
    assert out["all"]["shifts"] == 2
    assert out["all"]["shift_changes"] == 2
    assert out["all"]["shift_publications"] == 1
    assert out["f02"]["delayed_change"] == 1
    assert out["controls"]["instant_change"] == 1
    assert out["unnamed"]["geometry_only"] == 1
    assert out["named_controls"]["geometry_only"] == 0
    assert out["actions"]["pulsed_still_missing"] == 0


@pytest.mark.parametrize("arm", r.ARMS)
def test_three_effective_pulses_and_their_matched_geometry_are_binding(arm):
    cases, states, ticks = _grid()
    ticks[arm][f.OFF] = 45
    with pytest.raises(Invalid, match="hx885_shift"):
        r._sensitivity(cases, states, ticks)


@pytest.mark.parametrize("k,arm", [(f.OFF, "geometry"), (f.UNNAMED, "silent")])
def test_same_clock_cannot_produce_different_base_evidence(k, arm):
    cases, states, ticks = _grid()
    states[arm][k]["selected"] += 1
    with pytest.raises(Invalid, match="hx885_matched_clock"):
        r._sensitivity(cases, states, ticks)


def test_totals_preserve_nonexclusive_vetoes_and_empty_splits():
    one = f._rows(f.OFF)
    two = f._rows(f.UNNAMED, f.NEGATED)
    f._publish(one[2][f.OFF], f.fake._clip())
    for e in two[2].values():
        f._publish(e, f.fake._clip())
    parts = [r.scoring.report(*rows) for rows in (one, two)]
    combined = r._sum(parts)
    assert combined == r.scoring.report(*[a | b for a, b in zip(one, two, strict=True)])
    assert combined["all"]["veto"]["control_publication"] == 2
    assert combined["all"]["veto"]["unnamed_pulse"] == 1
    assert combined["f02"]["n"] == 1
    for out in combined.values():
        f._assert_panel(out)


def test_both_modes_need_f02_and_cooldown_can_veto():
    d = {
        m: dict(
            budget=dict(
                total=dict(
                    all=dict(veto={}),
                    requests=dict(gained_full=1),
                    f02=dict(gained_full=1),
                )
            )
        )
        for m in r.MODES
    }
    d["cooldown"]["budget"]["total"]["f02"]["gained_full"] = 0
    assert r._gates(d) == []
    d["cooldown"]["budget"]["total"]["all"]["veto"] = {"lost_clip": 1}
    d["normal"]["budget"]["total"]["f02"]["gained_full"] = 0
    d["strict"]["budget"]["total"]["requests"]["gained_full"] = 0
    assert set(r._gates(d)) == {
        "cooldown_lost_clip",
        "normal_no_complete_f02",
        "strict_no_complete_requests",
    }


def _call(monkeypatch, mutate):
    cases, base, trial, pulses = f._rows(f.OFF)
    f._publish(trial[f.OFF], f.fake._clip())
    data = {d: (d, {}) for d in r.DIRECTIONS}

    def capture(folder, _inv, stem, split, arm, count, rev, *_):
        assert folder == ("inverse" if rev else "forward")
        assert stem == "budget-tune-g0" and count == 0
        run, t = deepcopy((trial, pulses))
        if rev:
            mutate(run[f.OFF], t)
        return run, t, r._cost(LOG, TIME)

    monkeypatch.setattr(r, "_capture", capture)
    monkeypatch.setattr(r.closing_inputs, "unique", lambda *_: None)
    return r._paired(data, "tune", "budget", 0, b"none", cases, base, {f.OFF: b"test"})


def test_repeat_does_not_double_count_and_keeps_no_verifier_text(monkeypatch):
    panel, stable, _, proof = _call(
        monkeypatch, lambda e, _: e["clips"][0].update(shadow_ms=50)
    )
    assert panel["all"]["n"] == 1 and panel["all"]["gained"] == 1
    assert proof["observation"] == sha(encode(stable))
    assert b'"shadow"' not in encode([panel, stable, proof])


@pytest.mark.parametrize(
    "mutate",
    [
        lambda e, t: t.update({f.OFF: None}),
        lambda e, _: e.update(selected=2),
        lambda e, _: e["clips"][0].update(shadow="changed"),
        lambda e, _: e["clips"][0].update(end=1),
    ],
)
def test_replay_disagreement_cannot_be_averaged_away(monkeypatch, mutate):
    with pytest.raises(Invalid, match="hx885_repeat"):
        _call(monkeypatch, mutate)


@pytest.mark.parametrize(
    "bad",
    [
        LOG + b"aborted\n",
        b"test foo ... FAILED\n" + LOG,
        LOG.replace(b"0 measured", b"1 measured"),
        LOG.replace(b"119 filtered", b"118 filtered"),
        LOG.replace(b"running 1", b"running 2"),
        LOG.replace(b"test result", b"atest result"),
        LOG.replace(b"49.51s", b"49.5s"),
    ],
)
def test_closed_native_run_grammar(bad):
    with pytest.raises(Invalid, match="hx885_test"):
        r._cost(bad, TIME)


@pytest.mark.parametrize(
    "bad", [b"0.00 1.00 0.00 3\n", b"1.00 0.00 0.01 12\n", b"1.00 1.00 0.01 0\n"]
)
def test_native_run_must_show_cpu_memory_and_elapsed(bad):
    with pytest.raises(Invalid):
        r._cost(LOG, bad)


def _slow(elapsed, copies=1):
    progress = b"test inference_cache::late_tick::temporal_capture has been running for over 60 seconds\n"
    return LOG.replace(b"49.51", elapsed).replace(
        b"running 1 test\n", b"running 1 test\n" + progress * copies
    )


def test_one_slow_annotation_is_supported():
    wall = TIME.replace(b"49.54", b"61.03")
    assert r._cost(_slow(b"61.00"), wall)["wall_ms"] == 61030
    assert r._cost(_slow(b"60.00"), wall)["wall_ms"] == 61030
    # The notice is optional, including for longer tests.
    assert r._cost(LOG.replace(b"49.51", b"61.00"), wall)["wall_ms"] == 61030
    with pytest.raises(Invalid, match="^hx885_test$"):
        r._cost(_slow(b"61.00", copies=2), wall)


@pytest.mark.parametrize(
    "elapsed,wall",
    [(b"49.51", b"61.03"), (b"59.99", b"60.01"), (b"60.00", b"59.99")],
)
def test_slow_annotation_requires_both_clocks_to_reach_a_minute(elapsed, wall):
    with pytest.raises(Invalid, match="^hx885_cost$"):
        r._cost(_slow(elapsed), TIME.replace(b"49.54", wall))


def test_in_process_duration_fits_wall_after_centisecond_rounding():
    for wall in (b"49.51", b"49.50"):
        assert r._cost(LOG, TIME.replace(b"49.54", wall))["user_ms"] == 19470
    with pytest.raises(Invalid, match="^hx885_cost$"):
        r._cost(LOG, TIME.replace(b"49.54", b"49.49"))


@pytest.mark.parametrize("kind", ["hard", "soft", "empty", "directory"])
def test_observation_must_be_a_single_nonempty_regular_file(tmp_path, kind):
    p = tmp_path.resolve() / "entry"
    other = p.with_name("fixture")
    other.write_bytes(TIME)
    if kind == "hard":
        p.hardlink_to(other)
    elif kind == "soft":
        p.symlink_to(other)
    elif kind == "empty":
        p.write_bytes(b"")
    else:
        p.mkdir()
    with pytest.raises(Invalid, match="hx885_file"):
        r._read(p, sha(TIME))


@pytest.mark.parametrize("error", [KeyError, ValueError, RecursionError])
def test_internal_exception_is_not_mistaken_for_a_bad_capture(
    monkeypatch, tmp_path, error
):
    def defect(*args):
        raise error("internal")

    monkeypatch.setattr(r, "_inventories", defect)
    with pytest.raises(error, match="internal"):
        r.compare(tmp_path.resolve(), {}, {})


@pytest.mark.parametrize("prior", [True, False])
@pytest.mark.parametrize(
    "payload",
    [b'{"synthetic": "\xff"}', b'{"synthetic":', None],
    ids=["unicode", "malformed", "deep"],
)
def test_compare_rejects_bad_json_at_the_read_boundary(
    tmp_path, monkeypatch, prior, payload
):
    root = tmp_path.resolve()
    monkeypatch.setattr(r, "_inventories", lambda *_: {})
    if payload is None:
        # The nesting depth that exhausts the decoder varies by platform.
        payload = b"[[]]"

        def too_deep(raw):
            assert raw == payload
            raise RecursionError("synthetic")

        monkeypatch.setattr(r.json, "loads", too_deep)
    if prior:
        (root / "rc849mh1.json").write_bytes(payload)
        monkeypatch.setattr(r, "PRIOR", sha(payload))
    else:
        prepared = r.ssl_guard._Prepared(tuple((key, payload) for key in r.SPLITS))
        monkeypatch.setattr(r.ssl_guard, "prepare", lambda _: prepared)
        monkeypatch.setattr(r, "_prior", lambda _: ({}, {}, []))
    with pytest.raises(Invalid, match="^hx885_input$") as exc:
        r.compare(root, {}, {})
    assert exc.value.__suppress_context__ and exc.value.__cause__ is None


@pytest.mark.parametrize("raw", [b"null", b"[{}]", b'[{"k":{}},[],{"k":"pin"}]'])
def test_json_snapshot_needs_the_three_mappings(raw, monkeypatch):
    monkeypatch.setattr(r, "SPLITS", {"tune": 1})
    prepared = r.ssl_guard._Prepared(tuple((key, raw) for key in r.SPLITS))
    with pytest.raises(Invalid, match="^hx885_split$"):
        r._panels(None, {}, {}, prepared, None)


def test_boundaries_of_one_signed_capture_are_exercised(monkeypatch, tmp_path):
    folder = tmp_path.resolve() / "acquire"
    folder.mkdir()
    stem = "silent-tune-g0"
    log = folder.parent / f"{folder.name}-{stem}.log"
    meta = {log: LOG}
    raw, receipt, plan = b"obs", b"side", b"mask"
    for ext, v in [(".jsonl", raw), (".time", TIME), (".jsonl.cache.json", receipt)]:
        meta[folder / (stem + ext)] = v
    for p, v in meta.items():
        p.write_bytes(v)
    inv = {p: sha(v) for p, v in meta.items()}
    cases, base, _, _ = f._rows(f.OFF)
    pulses = {f.OFF: None}

    def verify(*args):
        assert args == (raw, receipt, plan, "tune", "silent", 0, True)
        return pulses

    def read(*args):
        assert args == (raw, cases, base, pulses, 0, True)
        return base

    monkeypatch.setattr(r.receipts, "verify", verify)
    monkeypatch.setattr(r.events, "read", read)
    args = (folder, inv, stem, "tune", "silent", 0, True, plan, cases, base)
    assert r._capture(*args) == (base, pulses, r._cost(LOG, TIME))
    (folder / (stem + ".jsonl.cache.json")).write_bytes(b"wrong")
    with pytest.raises(Invalid, match="hx885_digest"):
        r._capture(*args)
