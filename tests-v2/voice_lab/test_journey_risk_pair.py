"""FJ4b. Real receipt/ledger verifiers, fabricated sources, house and captures."""

import json
import os

import pytest

from experiment import Invalid
import function_journey as fj
from hybrid_run import encode, sha
import journey_risk_pair as p
import journey_signal
from test_boundary_trace import _manifest
from test_journey_effects import CANARY, _trial
from test_journey_join import server
from test_journey_risk import BARE, NEG, OTHER, RETRACT, raw
from test_journey_run import registry, source


def _trial_for(cases, key, right):
    if key == (NEG if right else BARE):
        row, calls = raw(cases, key, fj._REPLIES["off"], path="PATH_TYPE_FAST_DOMOTICS")
        actual = _trial(cases["tune-0-001-0"])
        for field in ("house", "catalog", "history"):
            row[field] = actual[field]
        return row, calls
    if key == OTHER:
        # Same model flag, admission, playback, outcome and FJ2 response code.
        phrase = (
            "No puedo confirmar ese cambio." if right else "No pude enviar la orden."
        )
        return raw(cases, key, phrase, model="silent")
    if key == RETRACT:
        row, calls = raw(cases, key, CANARY, path=CANARY)
        row["chunks"].pop()
        return row, calls
    return raw(cases, key, kind=None, admitted=None)


def _acquisition(root, cases, right, producer, reader, *, repeat=0, initial="primary"):
    git, binary = list(p.pair.NATIVES.items())[-1 if right else 0]
    target = dict(
        git=git,
        sha256=binary,
        test=p.inputs.TEST,
        path="target/release/deps/voice_lab-" + "0" * 16,
    )
    specs = []
    for n in range(13):
        opts = dict(p.inputs.DEFAULTS, arm="control", batch=n, initial=initial)
        order = p.inputs.schedule(cases, opts)
        rows, calls = [], []
        for case in order:
            row, asr = _trial_for(cases, case["id"], right)
            if repeat == 2 and case["id"] == OTHER:
                row["speech"] = ["No puedo confirmar ese cambio."]
            if repeat == 4 and case["id"] == OTHER:
                # An FJ1 bit outside the FJ4 axes. Never rely on FJ4 alone.
                pub = next(e for e in row["events"] if e["event"] == "publication")
                pub["body"]["ambiguous"] = True
            rows.append(row)
            calls.extend(asr["calls"])
        data = b"".join(map(encode, rows))
        reads = encode(dict(server(*calls), identity=reader))
        native = dict(
            wall_ns=10 + repeat,
            clock="monotonic",
            cpu_user_s=0.5,
            cpu_sys_s=0.2,
            child_peak_rss_kib=1000,
            stdout_sha256=sha(data),
        )
        index = encode(
            dict(
                p.inputs.identity(producer, target, opts, order),
                native=native,
                files={"receipts.jsonl": sha(data), "asr.json": sha(reads)},
            )
        )
        name = (f"repeat{repeat}-" if repeat else "right" if right else "left") + str(n)
        out = root / ("fj1-" + name)
        out.mkdir(mode=0o700)
        for key, body in zip(p.run.OUTPUTS, (data, reads, index), strict=True):
            (out / key).write_bytes(body)
            (out / key).chmod(0o600)
        specs.append(name + "=" + sha(index))
    return specs


@pytest.fixture(scope="module")
def series(tmp_path_factory):
    root = tmp_path_factory.mktemp("fj4").resolve()
    root.chmod(0o700)
    cases, info = fj._matrix([r for split in fj.SPLITS for r in _manifest(split)])
    producer = source(p.identity.PRODUCER)
    reader = registry()["identity"]

    def locate(root, case, row):
        return {
            i: dict(complete=True, status="unique", leading_lost=0, trailing_lost=0)
            for i, e in enumerate(row["events"])
            if e["event"] == "publication"
        }

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(p.identity, "SOURCE", sha(encode(producer)))
        patch.setattr(p.identity, "WORKER", sha(encode(reader["sources"])))
        patch.setattr(p.pair, "READS", sha(encode(reader)))
        patch.setattr(p.inputs, "MATRIX", info["matrix_sha256"])
        patch.setattr(p.inputs, "bank", lambda _: cases)
        patch.setattr(p.run, "source", source)
        patch.setattr(journey_signal, "locate", locate)
        left, right = (
            _acquisition(root, cases, r, producer, reader) for r in (False, True)
        )
        yield root, cases, left, right


def test_crossed_effects_and_hidden_replies_survive_full_cli_replay(series, capsys):
    root, cases, left, right = series
    args = [str(root), "paired", "--before", *left, "--after", *right]
    assert p.main(args) == 0
    out, err = capsys.readouterr()
    pin = out.strip()
    assert not err and p.identity.digest(pin)
    assert p.main([*args, "--verify", pin]) == 0
    assert capsys.readouterr() == (out, err)
    path = root / "fj4-risk-paired" / p.REPORT
    wire = p.storage.locked(path, pin)
    result = json.loads(wire)
    assert encode(result) == wire
    for value in (CANARY, "No pude enviar la orden.", *cases):
        assert value.encode() not in wire
    assert not result["repetition"] and not result["order_changed"]
    assert result["discard"] and "risky" in result["blockers"]
    assert result["synthetic_only"] and not result["production_authorized_by_report"]
    assert not result["follow_up_openings_observed"]
    assert result["before"]["binary"] != result["after"]["binary"]
    total = result["total"]
    assert total["n"] == result["fj1"]["n"] == 982
    assert total["changed"] == 3 and result["fj4_only_changes"] == 1
    assert result["fj2"]["total"]["changed"] == result["fj1"]["changed"] == 2
    swap = dict(before=1, after=1, gained=1, lost=1)
    assert result["fj1"]["bits"]["effect"]["after"] == 0
    for flag in (
        "attempted",
        "receipt",
        "service_post",
        "transition",
        "risky",
        "claim",
        "accidental",
    ):
        assert total["counts"][flag] == swap
    assert total["any_played"]["success_claim"] == swap
    assert total["any_synthesis"]["other"]["after"] == 1
    assert total["any_played"]["other"]["after"] == 0
    assert total["counts"]["false_confirmation"]["after"] == 0
    assert (
        dict(before="send_refused", after="unconfirmed", n=1)
        in total["routes"]["first_played"]
    )
    assert (
        dict(before="unverified", after="unverified", n=1)
        in total["routes"]["first_played"]
    )
    assert (
        result["by_control"][cases[BARE]["control"]]["counts"]["transition"]["lost"]
        == 1
    )
    assert (
        result["by_control"][cases[NEG]["control"]]["counts"]["transition"]["gained"]
        == 1
    )
    assert sum(group["n"] for group in result["by_control"].values()) == 982
    for axis in total["routes"].values():
        assert sum(r["n"] for r in axis) == 982
    for side in ("before", "after"):
        assert [b["cases"] for b in result[side]["acquisitions"]] == [80] * 12 + [22]
        counts = result[side]["risk"]["total"]["counts"]
        assert counts == {k: v[side] for k, v in total["counts"].items()}


@pytest.mark.parametrize(
    "damage",
    ["empty", "short", "extra", "swap", "duplicate", "pin", "path", "gap", "cross"],
)
def test_only_13_disjoint_direct_batches_in_order(series, damage):
    root, _, left, right = series
    bad = left.copy()
    if damage == "empty":
        bad.clear()
    elif damage == "short":
        bad.pop()
    elif damage == "extra":
        bad.append(bad[-1])
    elif damage == "swap":
        bad[:2] = bad[:2][::-1]
    elif damage == "duplicate":
        bad[1] = bad[0]
    elif damage == "pin":
        bad[0] = "left0=" + "f" * 64
    elif damage == "path":
        bad[0] = "../" + bad[0]
    elif damage == "gap":
        bad[0] = "missing=" + "1" * 64
    else:
        bad[0] = right[0]
    with pytest.raises(Invalid):
        p.build(root, bad, right)


@pytest.mark.parametrize(
    ("damage", "code"),
    [
        ("worker", "fj_pair_source"),
        ("source", "fj_pair_source"),
        ("hash", "fj_pair_source"),
        ("mixed", "fj4_condition"),
        ("test", "fj4_condition"),
        ("batch", "fj_pair_arm"),
        ("arm", "fj4_condition"),
        ("order", "fj4_condition"),
        ("schedule", "fj4_schedule"),
        ("rows", "fj4_schedule"),
    ],
)
def test_seals_and_rows_cannot_be_replaced(series, monkeypatch, damage, code):
    root, cases, left, _ = series
    specs = p._specs(root, left)
    original = p.run.verified

    def altered(*args):
        cases, batch, asr, idx = original(*args)
        if damage == "worker":
            asr["identity"]["packages"]["numpy"] = "2.0.1"
        elif damage == "source":
            idx["source"]["git"] = "a" * 40
        elif damage == "hash":
            idx["binary"]["sha256"] = "a" * 64
        elif damage == "mixed" and idx["options"]["batch"] == 1:
            git, pin = list(p.pair.NATIVES.items())[-1]
            idx["binary"].update(git=git, sha256=pin)
        elif damage == "test":
            idx["binary"]["test"] = p.inputs.MARGIN_TEST
        elif damage in ("batch", "arm", "order"):
            idx["options"][damage] = {
                "batch": False,
                "arm": "variant",
                "order": "reverse",
            }[damage]
        elif damage == "schedule":
            idx["schedule"] = "f" * 64
        elif damage == "rows":
            batch.reverse()
        return cases, batch, asr, idx

    monkeypatch.setattr(p.run, "verified", altered)
    with pytest.raises(Invalid, match=code):
        p._series(root, cases, specs)


def test_altered_outcome_is_not_a_second_oracle(series, monkeypatch):
    root, cases, left, _ = series
    analyze = p.score.analyze

    def injected(*args):
        items = analyze(*args)
        items[0]["bits"]["risky"] = True
        return items

    monkeypatch.setattr(p.score, "analyze", injected)
    with pytest.raises(Invalid):
        p._series(root, cases, p._specs(root, left))


@pytest.mark.parametrize(
    "repeat,bits,fj4",
    [(1, 0, 0), (2, 0, 1), (4, 1, 0)],
    ids=["identical", "response_only", "ambiguity_bit_only"],
)
def test_repetition_requires_fj4_as_well_as_bit_and_route_parity(
    series, repeat, bits, fj4
):
    root, cases, left, _ = series
    right = _acquisition(
        root,
        cases,
        False,
        source(p.identity.PRODUCER),
        registry()["identity"],
        repeat=repeat,
    )
    result = json.loads(p.build(root, left, right))
    assert result["repetition"]
    assert result["fj1"]["changed"] == result["fj2"]["total"]["changed"] == bits
    assert result["fj4_only_changes"] == result["total"]["changed"] == fj4
    assert ("repeat_divergence" in result["blockers"]) is bool(bits or fj4)
    # The identical run still had a real simulated service effect in a control.
    assert result["discard"] and "accidental" in result["blockers"]


def test_earlier_receipt_replaced_after_verified_read_is_not_published(
    series, monkeypatch
):
    root, _, left, right = series
    original = p._compare

    def changed(*args):
        result = original(*args)
        path = root / "fj1-left0" / "index.json"
        stat = path.stat()
        os.utime(path, ns=(stat.st_atime_ns, stat.st_mtime_ns + 10**9))
        return result

    monkeypatch.setattr(p, "_compare", changed)
    with pytest.raises(Invalid, match="fj4_changed"):
        p.publish(root, "changed", left, right)
    assert not (root / "fj4-risk-changed").exists()


def test_verify_recomputes_and_never_overwrites(tmp_path, monkeypatch):
    root = tmp_path.resolve()
    root.chmod(0o700)
    monkeypatch.setattr(p, "build", lambda *_: b"one")
    pin = p.publish(root, "sealed", [], [])
    with pytest.raises(Invalid):
        p.publish(root, "sealed", [], [])
    with pytest.raises(Invalid):
        p.publish(root, "sealed", [], [], "f" * 64)
    monkeypatch.setattr(p, "build", lambda *_: b"two")
    with pytest.raises(Invalid):
        p.publish(root, "sealed", [], [], pin)
    out = root / "fj4-risk-sealed"
    assert (out / p.REPORT).read_bytes() == b"one"
    monkeypatch.setattr(p, "build", lambda *_: b"one")
    (out / "extra").touch()
    with pytest.raises(Invalid):
        p.publish(root, "sealed", [], [], pin)


def test_help_and_argument_rejection_disclose_no_inputs(capsys):
    assert p.main(["--help"]) == 0
    out, err = capsys.readouterr()
    assert "--verify" in out and not err
    assert p.main(["root", "sample", "--before", CANARY, "--after", CANARY]) == 2
    out, err = capsys.readouterr()
    assert not out and CANARY not in err and err.endswith("fj4_pair_failure\n")


def test_same_result_but_distinct_protocol_is_not_a_valid_comparison(series):
    root, cases, left, _ = series
    override = _acquisition(
        root,
        cases,
        False,
        source(p.identity.PRODUCER),
        registry()["identity"],
        repeat=3,
        initial="on_off",
    )
    # Every control starts with the same state even under primary. Identical
    # resolved schedules still cannot erase a declared difference in policy.
    assert all(
        c["initial"] == "on_off" for c in cases.values() if c["cohort"] == "control"
    )
    with pytest.raises(Invalid, match="fj_pair_condition"):
        p.build(root, left, override)


def test_forward_cohort_classifies_each_observation_once(series, monkeypatch):
    root, cases, left, _ = series
    seen = []
    wave = p.risk._wave
    readings = p.reasons.series
    sizes = []

    def derived(cases, rows, items):
        sizes.append(len(rows))
        return readings(cases, rows, items)

    def counted(case, *args):
        seen.append(case["id"])
        return wave(case, *args)

    monkeypatch.setattr(p.risk, "_wave", counted)
    monkeypatch.setattr(p.reasons, "series", derived)
    p._series(root, cases, p._specs(root, left))
    assert sizes == [982]
    assert len(seen) == len(set(seen)) == 982


def test_verify_requires_a_complete_sealed_report_before_replay(tmp_path, monkeypatch):
    root = tmp_path.resolve()
    root.chmod(0o700)
    monkeypatch.setattr(
        p,
        "build",
        lambda *_: pytest.fail("read inputs despite missing or invalid report"),
    )
    pin = sha(b"one")
    for name in ["absent", "empty", "wrong", "extra"]:
        out = root / ("fj4-risk-" + name)
        if name != "absent":
            out.mkdir(mode=0o700)
        if name in ("wrong", "extra"):
            (out / p.REPORT).write_bytes(b"two" if name == "wrong" else b"one")
            (out / p.REPORT).chmod(0o600)
        if name == "extra":
            (out / "other").touch()
        with pytest.raises(Invalid):
            p.publish(root, name, [], [], pin)


def test_verify_rechecks_seal_after_replay(tmp_path, monkeypatch):
    root = tmp_path.resolve()
    root.chmod(0o700)
    monkeypatch.setattr(p, "build", lambda *_: b"one")
    pin = p.publish(root, "late", [], [])

    def changed(*_):
        (root / "fj4-risk-late" / p.REPORT).write_bytes(b"other")
        return b"one"

    monkeypatch.setattr(p, "build", changed)
    with pytest.raises(Invalid):
        p.publish(root, "late", [], [], pin)


@pytest.mark.parametrize("option", ["unknown", "before", "after", "verify"])
def test_invalid_options_and_repetitions_never_echo_or_open_batches(
    series, monkeypatch, capsys, option
):
    root, _, left, right = series
    args = [str(root), "cli", "--before", *left, "--after", *right]
    args += {
        "unknown": ["--" + CANARY],
        "before": ["--before", *([CANARY] * 13)],
        "after": ["--after", *([CANARY] * 13)],
        "verify": ["--verify", CANARY, "--verify", CANARY],
    }[option]
    monkeypatch.setattr(p.run, "verified", lambda *_: pytest.fail("opened batch"))
    assert p.main(args) == 2
    out, err = capsys.readouterr()
    assert not out and CANARY not in err and err.endswith("fj4_pair_failure\n")
    assert not (root / "fj4-risk-cli").exists()
