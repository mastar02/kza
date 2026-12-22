"""WA592. Synthetic controls for the pre-emphasis comparison."""

from collections import Counter
from hashlib import sha256
import json

import pytest

from experiment import Invalid
from test_wake_half_frame import _example, _line, _set
import wake_emphasis_score as w


def _row():
    return dict(
        id="ref",
        sha256="1" * 64,
        samples=5120,
        silent=[1],
        bypass=[3],
        primary40=[0],
        primary55=[],
        emphasized40=[0, 1, 2],
        emphasized55=[1],
        pcm_sha256="2" * 64,
        trace_sha256="3" * 64,
    )


def _native(r):
    return _line({"primary40": r["primary40"]})


def _proof(r):
    return r["silent"], r["bypass"], r["pcm_sha256"]


def _fixture():
    cases, source, _, requests, controls = _example()
    seen = Counter()
    raw, rows, proofs = [], {}, {}
    for (name, c), line in zip(cases.items(), source.splitlines(), strict=True):
        native = json.loads(line)
        group = c["cohort"]
        row = _row()
        row.update(
            id=name,
            sha256=c["sha256"],
            samples=c["samples"],
            primary40=list(native["primary40"]),
            emphasized40=[],
            emphasized55=[],
        )
        if group != "control":
            meter = requests["rows"][name]
            _set(meter, **dict.fromkeys(requests["fields"], 0))
            # Control the four absence totals independently of native votes.
            sub = group + "_f02"
            if c["goal"] == "f02":
                seen[sub] += 1
                i = seen[sub]
                gap, unseen = w._GAPS[sub]
            else:
                seen[group] += 1
                i = seen[group]
                gap, unseen = (
                    a - b for a, b in zip(w._GAPS[group], w._GAPS[sub], strict=True)
                )
            native["primary40"] = row["primary40"] = [] if i <= gap else [0]
            if i > gap:
                _set(meter, primary_high=1, detected=1, selected=1, published=1)
            elif i > unseen:
                _set(meter, extra_high=1)
            if i == 1 or i > unseen:
                row["emphasized40"] = row["emphasized55"] = [0]
        rows[name] = row
        proofs[name] = _proof(row)
        raw.append(_line(native) + b"\n")
    return (
        cases,
        b"".join(raw),
        b"".join(reversed(raw)),
        requests,
        controls,
        rows,
        proofs,
    )


def _run(trial, *, missing=False):
    cases, a, b, requests, controls, rows, receipts = trial
    lines = [_line(v) + b"\n" for v in rows.values()]
    f, r = b"".join(lines), b"".join(reversed(lines))
    return w.report(
        cases,
        a,
        b,
        f,
        r,
        requests,
        None if missing else controls,
        pins=(sha256(f).hexdigest(), sha256(r).hexdigest()),
        receipts=receipts,
    )


def test_recovered_crossings_need_both_strata_and_every_control():
    t = _fixture()
    s = _run(t)
    assert s["eligible_for_simulation"] and all(s["checks"].values())
    assert s["groups"]["reference_f02"]["new55"] == 1
    assert s["groups"]["variant"]["new55"] == 2
    assert s["groups"]["variant"]["absent55"] == 8
    assert s["groups"]["variant_f02"]["absent55"] == 3
    assert s["groups"]["reference"]["loss40"] == 0
    assert s["groups"]["reference"]["gain55"] > 2
    assert s["groups"]["control"]["silent"] == 982
    absent = _run(t, missing=True)
    assert not absent["eligible_for_simulation"]
    assert not absent["checks"]["complete_controls"]
    assert "new55" not in absent["groups"]["control"]
    assert absent["groups"]["control"]["waves"] == 982
    del t[4]["rows"][next(iter(t[4]["rows"]))]
    with pytest.raises(Invalid, match="wk562_table"):
        _run(t)


def test_a_literal_gain_also_counts_as_one_reference_gain():
    t = _fixture()
    for name, c in t[0].items():
        if c["cohort"] == "reference" and c["goal"] != "f02":
            t[5][name]["emphasized55"] = []
    s = _run(t)
    assert s["eligible_for_simulation"]
    assert (
        s["groups"]["reference_f02"]["new55"] == s["groups"]["reference"]["new55"] == 1
    )


def test_count_retains_all_four_native_055_outcomes():
    t = _fixture()
    # Control the entire reference bucket, including the two gains
    # outside the four already-published waves under comparison.
    cases, _, _, requests, _, waves, _ = t
    rows, unseen = [], []
    for name, row in waves.items():
        if cases[name]["cohort"] != "reference":
            continue
        row.update(primary55=[], emphasized55=[])
        if row["emphasized40"] != [0]:
            continue
        meter = requests["rows"][name]["sessions"]["base-forward"]["desk"]
        counts = dict(zip(requests["fields"], meter, strict=True))
        if counts["published"] and row["primary40"] == [0]:
            rows.append(row)
        elif not counts["primary_high"] and not counts["extra_high"]:
            unseen.append(row)
    assert len(rows) >= 4 and len(unseen) >= 2
    for row in unseen[:2]:
        row["emphasized55"] = [0]
    for i, (native, extra) in enumerate(
        ((True, True), (True, False), (False, True), (False, False))
    ):
        rows[i]["primary55"] = [0] if native else []
        rows[i]["emphasized55"] = [0] if extra else []
    c = _run(t)["groups"]["reference"]
    assert c["primary55"] == 2 and c["loss55"] == 1
    assert c["gain55"] == 3 and c["emphasized55"] == 4
    assert c["new55"] == 2


def test_no_unseen_publication():
    t = _fixture()
    _, _, _, _, controls, waves, _ = t
    name, meter = next(
        (name, meter)
        for name, meter in controls["rows"].items()
        if not any(meter["sessions"]["base-forward"]["desk"])
    )
    before = _run(t)["groups"]["control"]["absent"]
    _set(meter, extra_high=1, detected=1, selected=1, published=1)
    assert _run(t)["groups"]["control"]["absent"] == before - 1

    # Removing only the supporting crossing trips WK562 before WA592.
    _set(meter, extra_high=0)
    with pytest.raises(Invalid, match="^wk562_funnel$"):
        _run(t)
    desk = meter["sessions"]["base-forward"]["desk"]
    counts = dict(zip(controls["fields"], desk, strict=True))
    with pytest.raises(Invalid, match="^wa592_publication$"):
        w._count(Counter(), waves[name], counts)


def test_extra_only_or_primary_control_crossing_is_not_new():
    t = _fixture()
    controls = [t[5][k] for k in t[4]["rows"]]
    for row in controls[:2]:
        row["emphasized40"] = row["emphasized55"] = [3]
    controls[2]["emphasized40"] = [3]
    s = _run(t)
    assert s["eligible_for_simulation"] and s["groups"]["control"]["new40"] == 1
    controls[2]["emphasized55"] = [3]
    s = _run(t)
    assert not s["eligible_for_simulation"] and not s["checks"]["no_new_control"]
    assert s["groups"]["control"]["new55"] == 1


@pytest.mark.parametrize(
    "cohort,only_f02,key",
    [
        ("reference", True, "literal"),
        ("reference", False, "reference"),
        ("variant", False, "variant"),
    ],
)
def test_losses_cannot_be_net_against_another_group(cohort, only_f02, key):
    t = _fixture()
    for name, c in t[0].items():
        if c["cohort"] == cohort and (not only_f02 or c["goal"] == "f02"):
            t[5][name]["emphasized55"] = []
    s = _run(t)
    assert not s["eligible_for_simulation"] and not s["checks"][key]
    assert s["groups"][cohort]["new40"] > 0


@pytest.mark.parametrize(
    "change,reason",
    [
        ({"primary40": [2]}, "wa592_primary"),
        ({"primary40": [False]}, "wk562_clock"),
        ({"primary55": [1]}, "wa592_nested"),
        ({"silent": [1, 1]}, "wk562_clock"),
        ({"silent": [1, 3]}, "wa592_mode"),
        ({"bypass": [0]}, "wa592_pcm"),
        ({"emphasized55": [3]}, "wa592_nested"),
        ({"emphasized40": [3, 2]}, "wk562_clock"),
        ({"emphasized40": [4]}, "wk562_clock"),
        ({"samples": 5120.0}, "wa592_identity"),
        ({"samples": 1281}, "wa592_identity"),
        ({"trace_sha256": "F" * 64}, "wa592_identity"),
        ({"pcm_sha256": "4" * 64}, "wa592_pcm"),
        ({"unknown": 0}, "wa592_schema"),
    ],
)
def test_duplicated_errors_on_both_passes_are_not_evidence(change, reason):
    original = _row()
    with pytest.raises(Invalid, match=reason):
        w._read(_line(original | change), original, _native(original), _proof(original))


def test_oracle_cannot_turn_a_boolean_into_a_silent_frame():
    r = _row()
    with pytest.raises(Invalid, match="wk562_clock"):
        w._read(_line(r), r, _native(r), ([True], [3], r["pcm_sha256"]))


def test_check_primary_positions_not_just_count_and_both_order_pins():
    t = _fixture()
    r = next(v for v in t[5].values() if v["primary40"] == [0])
    r["primary40"] = [1]
    with pytest.raises(Invalid, match="wa592_primary"):
        _run(t)
    f, b = b"a\nb\n", b"b\na\n"
    pins = (sha256(f).hexdigest(), sha256(b).hexdigest())
    assert w._orders(f, b, pins, 2) == [b"a", b"b"]
    with pytest.raises(Invalid, match="wa592_seal"):
        w._orders(f, b, pins[::-1], 2)
    with pytest.raises(Invalid, match="wa592_repeat"):
        w._orders(f, f, pins[:1] * 2, 2)
    with pytest.raises(Invalid, match="wa592_series"):
        w._orders(f, b[:-1], pins, 2)


def test_reject_an_incomplete_proof_table_before_scoring():
    t = _fixture()
    t[-1].popitem()
    with pytest.raises(Invalid, match="wa592_receipts"):
        _run(t)


def test_only_uncompressed_mono_ba1_s16():
    import io
    import wave

    f = io.BytesIO()
    data = bytes(2560)
    with wave.open(f, "wb") as a:
        a.setparams((1, 2, 16000, 1280, "NONE", "not compressed"))
        a.writeframes(data)
    wavebytes = f.getvalue()
    assert w._payload(wavebytes, 1280) == data
    for i in (0, 4, 8, 12, 16, 20, 22, 24, 28, 32, 34, 36, 40):
        damaged = bytearray(wavebytes)
        damaged[i] ^= 1
        with pytest.raises(Invalid, match="wa592_riff"):
            w._payload(bytes(damaged), 1280)
    with pytest.raises(Invalid, match="wa592_riff"):
        w._payload(wavebytes[:-2], 1280)


@pytest.mark.parametrize("n", [True, 1280.0, 0, 1279, 1281, 400640])
def test_geometry_rejection_before_wave_unpacking(n):
    with pytest.raises(Invalid, match="wa592_length"):
        w._payload(b"", n)


def test_receipts_bind_s16_to_the_opened_wave_and_recheck_after_scoring(
    tmp_path, monkeypatch
):
    import io
    import wave

    f = io.BytesIO()
    pcm = bytes(range(256)) * 10
    with wave.open(f, "wb") as a:
        a.setparams((1, 2, 16000, 1280, "NONE", "uncompressed"))
        a.writeframes(pcm)
    path = tmp_path.resolve() / "tune" / "tune-a.wav"
    path.parent.mkdir()
    raw = f.getvalue()
    path.write_bytes(raw)
    cases = {"tune-a": dict(samples=1280, split="tune", sha256=sha256(raw).hexdigest())}
    seen = []
    monkeypatch.setattr(w.study, "_bank", seen.append)

    def proof(data):
        assert data == pcm
        return [], [], sha256(data * 2).hexdigest()

    def replace_wave(data):
        path.write_bytes(raw[:-1] + b"x")
        return proof(data)

    assert w.witnesses(tmp_path.resolve(), cases, proof) == {"tune-a": proof(pcm)}
    assert seen == [cases]
    with pytest.raises(Invalid, match="sm1_"):
        w.witnesses(tmp_path.resolve(), cases, replace_wave)
    with pytest.raises(Invalid, match="sm1_"):
        w.witnesses(tmp_path.resolve(), cases, lambda _: pytest.fail("wrong wave"))
