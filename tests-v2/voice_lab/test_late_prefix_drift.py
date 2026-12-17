"""LP7. In-memory FJ1 doubles on the complete scripted matrix. No model or RPC."""

from copy import deepcopy
import json

import numpy as np
import pytest

from experiment import Invalid
from hybrid_run import encode, sha
import late_prefix_drift as drift
from test_journey_join import call, error, server
import test_late_prefix_pair as fixtures
from test_late_prefix_pair import (
    _sample,
    VAR,
    FAR,
    CONTROL,
    CANARY,
)
from test_late_prefix_run import _specs

bank = fixtures.bank


def _wire(row):
    replies = {
        e["body"]["start"]: e["body"] for e in row["events"] if e["event"] == "asr_end"
    }
    records = []
    for i, e in enumerate(row["events"]):
        if e["event"] != "asr":
            continue
        output = replies[i]
        if "error" in output:
            record = call(status="CANCELLED")
        else:
            record = call(text=output["text"], ms=output["latency_ms"])
            record.update(avg_logprob=output["avg_logprob"])
        records.append(
            dict(
                record,
                pcm_sha256=e["body"]["pcm_sha256"],
                pcm_bytes=4 * e["body"]["samples"],
            )
        )
    return server(*records)


def _links(row):
    return drift.rpc.join([row], _wire(row))[0]


def _data(bank, n=2, **variants):
    cases, side = bank
    data, joins = {}, {}
    for key in drift._LANES:
        items = side(*variants.get(key, ()), repeat=True, full=n != 2)
        rows = items["forward" if key.endswith("f") else "reverse"]
        if n == 3:
            rows = [t for t in rows if cases[t[2]["id"]]["cohort"] != "control"]
        data[key] = rows
        joins[key] = [_links(r) for r, _, _ in rows]
    return data, joins


def _row(cases, triple):
    row, item, w = triple
    key = w["id"]
    c = cases[key]
    decision = drift.pair.journey_reasons._reading(c, row, item)
    o = drift.pair._observation(c, triple, decision, {})
    return drift._view(
        c, triple, o, _links(row), drift.lp5.residual._entry(None, c, *triple)
    )


def _failed_retry(cases):
    row, _, _ = _sample(cases)
    events = row["events"]
    start = deepcopy(events[2])
    start["us"] = events[-1]["us"]
    failed = error(len(events), code=4)
    failed["us"] = start["us"] + 1
    events.extend([start, failed])
    track = np.arange(cases[VAR]["samples"], dtype="<f4") / 32768
    return drift.lp5._triples(
        track, cases, [row], _wire(row), dict(source=dict(git=drift.lp5.PRODUCER))
    )[0]


def _producer(monkeypatch):
    origin = dict(git=drift.lp5.PRODUCER)
    monkeypatch.setattr(drift.lp5, "SOURCE", sha(encode(origin)))
    return dict(source=origin)


def test_real_failure_after_turn_preserves_first_read_and_both_vetoes(
    bank, monkeypatch
):
    _producer(monkeypatch)
    cases, _ = bank
    ok = _sample(cases)
    failure = _failed_retry(cases)
    data, joins = _data(bank, af=[ok], ar=[ok], bf=[failure], br=[ok])
    report = drift.diagnose(None, cases, data, joins, 2)
    assert report["lp5"]["consistency"]["after_changed"] == 1
    assert report["lp5"]["discard"] and report["lp5"]["credited_rescues"] == 0
    (wave,) = report["cases"]
    assert wave["position"] == list(cases).index(VAR)
    entry = wave["lanes"]["bf"]
    assert entry["read"]["exact"] and not entry["bits"]["asr_ok"]
    assert (
        entry["bits"]["effect"]
        and entry["bits"]["risky"]
        and not entry["bits"]["success"]
    )
    assert entry["missing_for_attempt"] == ["complete"]
    assert entry["missing_for_success"] == ["complete", "safe"]
    assert entry["calls"][1]["reasons"] == [
        "client_deadline_exceeded",
        "server_cancelled",
    ]
    assert entry["calls"][1]["after_turn"]
    assert entry["risk"]["unverified_attempt"]
    edge = wave["axes"]["forward"]
    assert edge["first"] == "post_turn" and all(edge["same"].values())
    assert set(edge["lost"]) == {"asr_ok", "success"}
    assert edge["gained"] == ["risky"]
    assert {"lost_success", "lost_asr_ok", "risky"} <= set(edge["lp5"]["blockers"])
    assert wave["axes"]["after"]["gained"] == edge["lost"]
    assert wave["axes"]["before"]["first"] == wave["axes"]["reverse"]["first"] == "same"
    assert report["summary"]["after"]["variant"]["first"] == dict(same=141, post_turn=1)


def test_changed_position_without_drift_of_totals_and_quality_only(bank):
    cases, _ = bank
    ok = _sample(cases)
    diff = _sample(cases, hyp=CANARY, act=False)
    alternative = _sample(cases, FAR, lo=29, hi=60)
    other = _sample(cases, FAR, lo=29, hi=60, act=False, hyp=CANARY)
    quality = deepcopy(ok)
    quality[0]["events"][3]["body"]["avg_logprob"] = -0.75
    data, joins = _data(
        bank,
        af=[ok, other],
        ar=[quality, other],
        bf=[diff, alternative],
        br=[diff, alternative],
    )
    report = drift.diagnose(None, cases, data, joins, 2)
    variant = report["summary"]["forward"]["variant"]
    assert variant["before"]["success"] == variant["after"]["success"] == 1
    assert variant["gained"]["success"] == variant["lost"]["success"] == 1
    assert variant["first"]["stt_output"] == 2
    assert variant["same_input"]["output"]["changed"] == 2
    assert report["summary"]["before"]["variant"]["additional"] == 1
    assert not report["lp5"]["consistency"]["before_changed"]
    first, second = report["cases"]
    edge = first["axes"]["before"]
    assert edge["stages"] == ["quality"] and not edge["same"]["quality"]
    assert "success" in first["axes"]["forward"]["lost"]
    assert "success" in second["axes"]["forward"]["gained"]
    raw = encode(report)
    for value in (
        VAR,
        FAR,
        CANARY,
        cases[VAR]["text"],
        cases[VAR]["sha256"],
        ok[2]["pcm_sha256"],
        "worker_ms",
        "latency_ms",
        "rpc_ms",
        "shadow_ms",
        "lag_us",
        "utterance",
    ):
        assert value.encode() not in raw


def test_nominal_recovery_distinct_from_detectable_floor_and_action(bank, monkeypatch):
    cases, _ = bank

    def floor(root, c, w, pub):
        n = w["leading_lost"]
        q = np.zeros(n, dtype=np.int64)
        q[-1] = 4 if c["id"] == VAR else 2
        return "measured", drift.lp5.residual._metrics(q, np.zeros_like(q))

    monkeypatch.setattr(drift.lp5.residual, "_measure", floor)
    a = [_sample(cases, k, lo=32, hi=60) for k in (VAR, FAR)]
    b = [_sample(cases, k, lo=28, hi=60) for k in (VAR, FAR)]
    data, joins = _data(bank, af=a, ar=a, bf=b, br=b)
    report = drift.diagnose(None, cases, data, joins, 2)
    for item, lower in zip(report["cases"], [1, 0], strict=True):
        before = item["lanes"]["af"]
        assert before["window"]["floor"]["lower_samples"] == lower
        assert before["risk"]["unverified_attempt"]
        assert before["bits"]["effect"] and not before["bits"]["coverage"]
        changed = item["axes"]["forward"]
        assert changed["first"] == "window" and changed["lp5"]["shift"] == 5120
        assert changed["recovered_lower_samples"] == lower
        assert changed["lp5"]["already_effect"] and not changed["lp5"]["new_success"]
    assert report["lp5"]["population"] == dict(variant=142, reference=0, control=0)


@pytest.mark.parametrize(
    "mode", ["authorization", "publication", "quality", "capture", "time", "stt_output"]
)
def test_closed_first_stage_and_time_invariance(bank, mode):
    cases, _ = bank
    a = _sample(cases)
    b = deepcopy(a)
    if mode == "authorization":
        b = _sample(cases, act=False)
    if mode == "publication":
        b = _sample(cases, edit=lambda p: p.update(shadow=CANARY))
    if mode == "quality":
        b[0]["events"][3]["body"]["avg_logprob"] = -0.0
    if mode == "capture":
        b[0]["audio"]["rooms"][0]["primary_high"] += 1
        b[1]["signal"]["primary"] = True
    if mode == "time":
        b[0]["events"][3]["body"]["latency_ms"] = 1
        b[1]["signal"]["primary_read"]["worker_ms"] = 1
        b[0]["audio"]["rooms"][0]["lag_us"][0] += 11
    if mode == "stt_output":
        b = _sample(cases, hyp=cases[VAR]["text"] + "!")
    x, y = (_row(cases, v) for v in (a, b))
    out = drift._edge(x, y, True)
    assert out["first"] == ("same" if mode == "time" else mode)
    assert CANARY.encode() not in encode([x.public, y.public, out])
    if mode == "stt_output":
        assert out["same"]["words"] and not out["same"]["output"]
        assert "same_clip_read_drift" in out["lp5"]["blockers"]
    if mode == "time":
        assert not out["stages"] and not out["lp5_changed"]


@pytest.mark.parametrize("n", [3, 16])
def test_all_signed_sizes_report_each_direction_only_once(bank, n):
    cases, _ = bank
    test = _sample(cases, CONTROL, act=False, expose=True, hyp=CANARY)
    data, joins = _data(bank, n, bf=[test], br=[test])
    report = drift.diagnose(None, cases, data, joins, n)
    assert report["lp5"]["complete"] == (n == 16)
    for per_arm in report["summary"].values():
        assert per_arm["variant"]["n"] == 142
        assert per_arm["reference"]["n"] == 80
        if n == 3:
            assert "control" not in per_arm
    if n == 3:
        assert report["cases"] == []
    else:
        edge = report["summary"]["reverse"]["control"]
        assert edge["n"] == 982 and edge["gained"]["exposure"] == 1
        (wave,) = report["cases"]
        assert wave["control"] and wave["goal"] is None
        assert wave["axes"]["reverse"]["first"] == "capture"
        assert wave["axes"]["reverse"]["same"]["input"] is None
        assert wave["axes"]["reverse"]["lp5"]["new_control_exposure"]
        assert wave["axes"]["reverse"]["recovered_lower_samples"] is None
        assert CANARY.encode() not in encode(report)


@pytest.mark.parametrize(
    "change",
    ["missing_lane", "reverse", "duplicates", "partial", "wrong_clip", "smaller"],
)
def test_reject_bad_alignment(bank, change):
    cases, _ = bank
    data, joins = _data(bank, br=[_sample(cases)])
    if change == "missing_lane":
        joins.pop("af")
    if change == "reverse":
        data["br"].reverse()
    if change == "duplicates":
        data["ar"][0] = data["ar"][1]
    if change == "partial":
        data["bf"].pop()
    if change == "wrong_clip":
        row = next(r for r, _, w in data["br"] if w["bits"]["command"])
        row["events"][1]["body"]["pcm_sha256"] = "0" * 64
    with pytest.raises(Invalid):
        drift.diagnose(None, cases, data, joins, 3 if change == "smaller" else 2)


@pytest.mark.parametrize("code", ["ambiguous", "server", "unfinished", "unknown"])
def test_unpaired_result_not_converted_to_permission(code):
    from test_journey_join import begin, answer, trace

    a = trace(begin(), answer())
    if code == "ambiguous":
        a = trace(begin(), answer(), begin(), answer(2))
        source = server(call(), call())
    elif code == "unfinished":
        a, source = trace(begin()), server()
    else:
        a, source = trace(begin(), error()), server(call())
    links = drift.rpc.join([a], source)[0]
    read = dict(reads=False)
    if code == "unknown":
        links[0]["reasons"].append(CANARY)
        with pytest.raises(Invalid, match="lp7_rpc"):
            drift._calls(a, links, read)
        return
    first = drift._calls(a, links, read)[0].public
    assert not first["paired"]
    if code == "unfinished":
        assert first["reasons"] == ["missing_finish", "missing_call"]
    elif code == "ambiguous":
        assert first["reasons"] == ["ambiguous"]
    else:
        assert first["reasons"] == ["client_unavailable", "server_ok"]
        assert first["quality"] is None


def test_clipping_and_overlap_have_no_invented_lower_bound():
    def view(end, lost, status):
        return dict(end=end, leading_lost=lost, floor=dict(status=status))

    full = view(90000, 0, "not_applicable")
    for status in ("overlap", "saturation"):
        old = view(90000, 900, status)
        assert drift._regained(old, full, 5120) is None
    assert drift._regained(full, view(80000, 0, "not_applicable"), 0) is None
    assert drift._regained(None, full, None) is None
    bad = view(90000, 6000, "measured")
    bad["floor"]["lower_samples"] = 6000
    with pytest.raises(Invalid, match="lp7_floor"):
        drift._regained(bad, full, 5120)


@pytest.mark.parametrize(
    "problem", ["bad_order", "other_lane", "other_source", "missing_call", "none"]
)
def test_all_four_legs_revalidated_in_original_block_order(
    bank, tmp_path, monkeypatch, problem
):
    cases, _ = bank
    index = _producer(monkeypatch)
    blocks = drift.lp5._specs(_specs(2))
    seen = []

    def bundle(root, path, pin, table):
        n = len(seen)
        assert pin == blocks[n][1] and path == tmp_path / ("lp5-b" + str(n))
        assert table is cases
        seen.append(n)
        row = _sample(cases)[0]
        wire = _wire(row)
        lanes = {lane: ([row], wire, index) for lane in drift._LANES}
        if problem == "other_lane":
            lanes["extra"] = lanes.pop("af")
        if problem == "other_source":
            index["source"]["unknown"] = True
        if problem == "missing_call":
            lanes["br"] = ([row], server(), index)
        return dict(arm="variant", batch=n + int(problem == "bad_order")), lanes

    monkeypatch.setattr(drift.lp5.pool, "verified", bundle)
    if problem != "none":
        with pytest.raises(Invalid):
            drift._load(tmp_path, cases, blocks)
        return
    track = np.arange(cases[VAR]["samples"], dtype="<f4") / 32768
    monkeypatch.setattr(
        drift.pair.signal, "locate", lambda _, c, r: fixtures._locate(track, c, r)
    )
    monkeypatch.setattr(
        fixtures.journey_crops, "locate", lambda _, c, r: fixtures._locate(track, c, r)
    )
    data, joins = drift._load(tmp_path, cases, blocks)
    assert seen == [0, 1]
    assert all(
        len(data[k]) == len(joins[k]) == 2 and joins[k][0][0]["paired"]
        for k in drift._LANES
    )


def test_no_forged_receipt_rebuild_or_free_text(tmp_path, monkeypatch, capsys):
    root = tmp_path.resolve()
    root.chmod(0o700)
    path = root / "lp7-drift-real.json"
    blocks = _specs(2)
    args = [str(root), str(path), "--block", blocks[0], "--block", blocks[1]]
    obj = dict(known=True)
    monkeypatch.setattr(drift, "build", lambda *_: encode(obj))
    assert drift.main(args) == 0
    pin = capsys.readouterr().out.strip()
    assert json.loads(path.read_bytes()) == obj and pin == sha(path.read_bytes())
    assert drift.main([*args, "--verify", pin]) == 0
    assert drift.main(args) == 1
    assert drift.main([*args, "--verify", "c" * 64]) == 1
    obj.update(known=False)
    assert drift.main([*args, "--verify", pin]) == 1
    assert drift.main([args[0], str(root / "lp5-result-r.json"), *args[2:]]) == 1

    def fail(*args):
        raise Invalid(CANARY)

    monkeypatch.setattr(drift, "build", fail)
    assert drift.main([*args, "--verify", pin]) == 1
    assert CANARY not in str(capsys.readouterr())


def test_exact_wave_identity_required_even_with_all_equal_totals(bank, monkeypatch):
    data, joins = _data(bank)
    previous = drift.lp5._analysis

    def changed(*args):
        report, details = previous(*args)
        report["orders"]["reverse"]["variant"]["digest"] = "0" * 64
        return report, details

    monkeypatch.setattr(drift.lp5, "_analysis", changed)
    with pytest.raises(Invalid, match="lp7_recount"):
        drift.diagnose(None, bank[0], data, joins, 2)


def test_wire_evidence_uses_float32_even_when_presentation_differs():
    from test_journey_join import answer, begin, trace

    def joined(value):
        end = answer()
        end["body"]["no_speech_prob"] = value
        row = trace(begin(), end)
        call_f32 = call()
        call_f32["no_speech_prob"] = float(np.float32(value))
        joins = drift.rpc.join([row], server(call_f32))[0]
        return drift._calls(row, joins, dict(reads=False))

    assert not drift._first(joined(0.2), joined(float(np.float32(0.2))))[0]
    assert drift._first(joined(-0.0), joined(0.0))[0] == {"quality"}


def test_two_block_end_to_end_rebuild_uses_original_client_order(
    tmp_path, bank, monkeypatch
):
    cases, _ = bank
    root = tmp_path.resolve()
    root.chmod(0o700)
    old = _sample(cases)
    new = _sample(cases, hyp=CANARY, act=False)
    data, _ = _data(bank, af=[old], bf=[new], br=[old], ar=[old])
    index = _producer(monkeypatch)
    track = np.arange(cases[VAR]["samples"], dtype="<f4") / 32768
    monkeypatch.setattr(
        drift.pair.signal, "locate", lambda _, c, r: fixtures._locate(track, c, r)
    )
    monkeypatch.setattr(
        fixtures.journey_crops, "locate", lambda _, c, r: fixtures._locate(track, c, r)
    )
    monkeypatch.setattr(drift, "_source", lambda: dict(test=True))
    monkeypatch.setattr(drift.lp5.src, "bank", lambda d: cases)
    for n in range(2):
        d = root / f"lp5-b{n}"
        d.mkdir()
        path = d / drift.lp5.pool.REPORT
        path.write_bytes(encode(n))
        path.chmod(0o600)

    def bundle(folder, path, pin, table):
        n = json.loads(drift.lp5.storage.locked(path / drift.lp5.pool.REPORT, pin))
        lanes = {}
        for key, ts in data.items():
            rows = [r for r, _, _ in ts[80 * n : 80 * (n + 1)]]
            calls = [c for r in rows for c in _wire(r)["calls"]]
            lanes[key] = (rows, server(*calls), index)
        return dict(arm="variant", batch=n), lanes

    monkeypatch.setattr(drift.lp5.pool, "verified", bundle)
    path = root / "lp7-drift-matrix.json"
    proof = drift.execute(root, path, _specs(2), None)
    assert drift.execute(root, path, _specs(2), proof) == proof
    report = json.loads(path.read_bytes())
    assert report["summary"]["after"]["variant"]["first"] == dict(
        same=141, stt_output=1
    )
    assert report["summary"]["forward"]["variant"]["lost"]["success"] == 1
    assert report["lp5"]["discard"] and not report["production_authorized_by_report"]
    assert report["pins"] == [sha(encode(i)) for i in range(2)]
    assert CANARY.encode() not in path.read_bytes()
    assert path.stat().st_mode & 0o777 == 0o600
    assert len(encode(report["cases"][0])) * 1204 < drift.lp5.storage.LIMIT
