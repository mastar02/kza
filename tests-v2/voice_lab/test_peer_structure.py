"""HF22. Tiny fabricated witnesses, no bank, model or external service."""

import json
from pathlib import Path

import numpy as np
import pytest

from experiment import Invalid
from hybrid_run import encode, sha
import peer_structure as h


def _reset(hits):
    for rooms in (1, 4):
        for reset in (False, True):
            n = rooms * 184
            yield {
                "rooms": rooms,
                "opportunities": n,
                "with_window": reset,
                "calls": (2 if reset else 1) * n,
                "no_job": 0,
                "peak_concurrent_reads": rooms,
                "peer_missing_after_job": 0,
                "missing_reset_after_peer": 0,
                "peer_assessed": n,
                "peer_positive": hits * rooms,
                "reset_assessed": n if reset else 0,
                "both_positive": hits * rooms if reset else 0,
                "mismatches": 0,
                "pass": True,
                "prep_us_p50_p95_p99_max": [5, 6, rooms * 1000, 6000],
                "worker_us_p50_p95_p99_max": [2, 7, rooms * 250000, 1100000],
            }


def _lines(rows):
    return b"".join(map(encode, rows))


@pytest.mark.parametrize(
    "field,value",
    [
        ("rooms", True),
        ("opportunities", 183),
        ("with_window", 1),
        ("calls", 184),
        ("no_job", 1),
        ("peak_concurrent_reads", 2),
        ("peer_missing_after_job", 1),
        ("missing_reset_after_peer", 1),
        ("peer_assessed", 183),
        ("peer_positive", 8),
        ("reset_assessed", 183),
        ("both_positive", 8),
        ("mismatches", 1),
        ("pass", 1),
        ("extra", "literal"),
        ("prep_us_p50_p95_p99_max", [0, 1, 1001, 2000]),
        ("worker_us_p50_p95_p99_max", [30, 200, 250001, 300000]),
        ("worker_us_p50_p95_p99_max", [1, 2, 1, 3]),
        ("worker_us_p50_p95_p99_max", [True, 2, 3, 4]),
    ],
)
def test_hf20_must_be_complete_and_consistent(field, value):
    rows = list(_reset(9))
    h._check_reset(_lines(rows), 9)
    rows[1][field] = value
    with pytest.raises(Invalid, match="hf22_(timings|reset)"):
        h._check_reset(_lines(rows), 9)


def test_one_arm_or_repeated_room_cannot_stand_in_for_all_four():
    rows = list(_reset(5))
    # Keep every row inside the isolated budget: only identity/order may fail.
    for row in rows:
        for prefix in ("prep", "worker"):
            key = prefix + "_us_p50_p95_p99_max"
            row[key] = rows[0][key]
    h._check_reset(_lines(rows), 5)
    for incomplete in (rows[:-1], rows[:2] * 2, rows[::-1]):
        with pytest.raises(Invalid, match="hf22_reset"):
            h._check_reset(_lines(incomplete), 5)
    with pytest.raises(Invalid, match="hf22_reset"):
        h._check_reset(_lines(rows), 4)


def _metadata():
    for index in range(144):
        yield dict(
            voice=index // 48,
            profile=("near", "far")[index // 6 % 2],
            level=("0.004", "0.012")[index // 3 % 2],
            content=("request", "no_name", "conversation", "mention")[index // 12 % 4],
            group=("main", "first_160", "last_160")[index % 3],
        )
    for family in ("white", "filtered", "mains", "pulsed", "tone", "knocks"):
        for i in range(6):
            yield dict(
                group="control", family=family, take=i // 2, level=h.hf.LEVELS[i % 2]
            )
    for family in ("silence", "dc", "saturated", "tail_16ms"):
        yield dict(group="control", family=family, level="fixed")


def _bank():
    for i, meta in enumerate(_metadata()):
        x = np.tile(np.array([-i - 1, i + 1], "<i2"), 16000)
        if i == 180:
            x.fill(0)
        x.setflags(write=False)
        yield sha(x.tobytes()), x, meta


def _native(bank):
    for order in ("forward", "reverse"):
        for i in range(184) if order == "forward" else reversed(range(184)):
            active = i % 3 == 0 and i < 144
            bits = ([0x3F000000] * 3 if active else [0] * 3) + [0] * 22
            yield dict(
                order=order,
                index=i,
                pcm_sha256=bank[i][0],
                peer=active,
                peaks={k: bits for k in h.ledger.ARMS},
            )


@pytest.fixture
def trial(monkeypatch, tmp_path):
    root = tmp_path.resolve()
    root.chmod(0o700)
    bank = tuple(_bank())
    monkeypatch.setattr(h.hf, "windows", lambda _: bank)
    monkeypatch.setattr(h.pc.phase, "SERIES", h.hf._seal([v[0] for v in bank]))
    monkeypatch.setattr(h.hf, "_source", lambda: {"git": "1" * 40})
    for name, attr, rows in (
        (h.HF19, "LEDGER", _native(bank)),
        (h.HF20, "RESET", _reset(48)),
    ):
        file = root / name
        raw = _lines(rows)
        file.write_bytes(raw)
        file.chmod(0o600)
        monkeypatch.setattr(h, attr, sha(raw))
    return root, bank


def test_round_trip_two_orders_no_model_no_pcm(trial, monkeypatch, capsys):
    root, bank = trial
    monkeypatch.setattr(h.hf, "_engine", lambda *_: pytest.fail("attempted inference"))
    calls = []
    original = h.signal.control

    def record(pcm, j, family):
        assert pcm is bank[3 * j][1]
        calls.append((j, family))
        return original(pcm, j, family)

    monkeypatch.setattr(h.signal, "control", record)
    assert h.main([str(root)]) == 0
    raw = capsys.readouterr().out.encode()
    report = json.loads(raw)
    assert encode(report) == raw
    assert report["windows"] == 328 and report["orders"] == 2
    assert sum(g["n"] for g in report["groups"].values()) == 328
    assert report["groups"]["main"]["cold_positive"] == 48
    assert not report["meets_criteria"]
    for family in h.signal.FAMILIES:
        group = report["groups"][family]
        assert group["n"] == 48 and "cold_positive" not in group
    assert all(
        sum(g["n"] for g in part.values()) == 48 for part in report["main"].values()
    )
    assert all(
        p.encode() not in raw for p in (str(root), bank[0][0], "pcm_sha256", "peaks")
    )
    expected = [(j, f) for f in h.signal.FAMILIES for j in range(48)]
    assert calls == expected + expected[::-1]
    assert h.main([str(root), "--verify", sha(raw)]) == 0
    assert capsys.readouterr().out.encode() == raw
    assert {f.name for f in root.iterdir()} == {h.HF19, h.HF20}


@pytest.mark.parametrize("filename", [h.HF19, h.HF20])
def test_reject_wrong_seal_permissions_or_missing_before_scoring(
    trial, filename, monkeypatch
):
    root, _ = trial
    monkeypatch.setattr(h, "_measure", lambda *_: pytest.fail("unbound inputs"))
    f = root / filename
    f.chmod(0o644)
    with pytest.raises(Invalid, match="ac7_private"):
        h.run(root)
    f.chmod(0o600)
    f.write_bytes(f.read_bytes() + b"\n")
    with pytest.raises(Invalid, match="ac7_seal"):
        h.run(root)
    f.unlink()
    with pytest.raises(Invalid, match="ac7_private"):
        h.run(root)


@pytest.mark.parametrize("kind", ["order", "label", "audio", "repeat"])
def test_reject_inconsistent_grid_or_reference(trial, kind, monkeypatch):
    root, bank = trial
    reason = dict(
        order="hf19_order",
        label="hf22_labels",
        audio="hf22_signals",
        repeat="hf19_repeat",
    )
    if kind == "order":
        monkeypatch.setattr(h.hf, "windows", lambda _: bank[::-1])
    elif kind == "label":
        bank[10][2]["voice"] = False
    elif kind == "audio":
        altered = ((bank[0][0], bank[3][1], bank[0][2]), *bank[1:])
        monkeypatch.setattr(h.hf, "windows", lambda _: altered)
    else:
        rows = list(_native(bank))
        rows[-1]["peaks"]["phase"] = [0] * 25
        raw = _lines(rows)
        (root / h.HF19).write_bytes(raw)
        monkeypatch.setattr(h, "LEDGER", sha(raw))
    with pytest.raises(Invalid, match=reason[kind]):
        h.run(root)


def test_late_drift_or_mismatched_reverse_invalidates_whole_run(monkeypatch):
    monkeypatch.setattr(h, "_inputs", lambda _: ("fixed", b"", b""))
    monkeypatch.setattr(h, "_measure", lambda *args: [args[-1]])
    with pytest.raises(Invalid, match="hf22_reverse"):
        h.run(Path("/unused"))
    calls = iter(("fixed", "different"))
    monkeypatch.setattr(h, "_inputs", lambda _: (next(calls), b"", b""))
    monkeypatch.setattr(h, "_measure", lambda *_: [])
    with pytest.raises(Invalid, match="hf22_drift"):
        h.run(Path("/unused"))


def _rows():
    # Exactly 36 positives (16 and 20), one beyond cold, one missed cold.
    for i, meta in enumerate(_metadata()):
        threshold = (16, 20)[i // 3 % 2]
        positive = meta["group"] == "main" and i // 6 < threshold
        result = "positive" if positive else "weak"
        yield dict(**meta, cold=i == 141 or (positive and i != 0), result=result)
    for f in h.signal.FAMILIES:
        for _ in range(48):
            yield dict(group=f, cold=None, result="negative")


def test_independent_gates_and_compensating_misses():
    rows = list(_rows())
    report = h._summary(rows)
    main = report["groups"]["main"]
    assert report["meets_criteria"]
    assert main["positive"] == main["cold_positive"] == 36
    assert (
        main["cold_only"] == main["structure_only"] == main["cold_only_abstained"] == 1
    )
    for i in (144, 184, 232, 280):
        rows[i]["result"] = "positive"
        assert not h._summary(rows)["checks"]["no_control_hits"]
        rows[i]["result"] = "negative"
    rows[0]["cold"] = True
    rows[1]["result"] = "positive"  # Partial windows cannot rescue a failure.
    assert not h._summary(rows)["checks"]["added_main"]
    rows[0]["cold"] = False
    rows[6]["result"] = "weak"
    rows[123]["result"] = "positive"
    assert h._summary(rows)["checks"] == dict(
        overall=True,
        both_levels=False,
        no_control_hits=True,
        added_main=True,
    )
    rows[6]["result"] = "positive"
    rows[123]["result"] = rows[3]["result"] = "weak"
    assert not h._summary(rows)["checks"]["overall"]


def test_no_payload_in_cli_errors(monkeypatch, capsys):
    monkeypatch.setattr(h, "run", lambda *_: {"sensitive": "never emitted"})
    assert h.main(["test", "--verify", "f" * 64]) == 1
    output = capsys.readouterr()
    assert output.out == "" and output.err == "HF22 rejected hf22_previous\n"

    def failing(_):
        raise ValueError("secret location")

    monkeypatch.setattr(h, "run", failing)
    assert h.main(["test"]) == 1
    output = capsys.readouterr()
    assert output.out == "" and output.err == "HF22 rejected invalid\n"
