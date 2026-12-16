"""QD2. Deterministic doubles only. No model files or recorded speech."""

import json
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

import quiet_memory as q
from experiment import Invalid
from test_quiet_floor import Front, Oracle, heads

F = q.FRAME
P = 34


def trial(head="primary", highs=(), prefix=False):
    data = np.zeros((P + q.TAIL) * F, dtype=np.float32)
    row = q.scan(data, Front(), heads())
    for k, window in q.WINDOWS.items():
        row.scores[k][window - 1 :] = [0.0] * (row.frames - window + 1)
    if prefix:
        row.scores[head][P - 1] = 1.0
    for n in highs:
        row.scores[head][P + n - 1] = q.qf.GATES[head]
    return row


@pytest.mark.parametrize("stage", q.BOUND)
def test_exact_binary_bound_never_allows_even_a_later_single_divergence(stage):
    control, other = trial(), trial()
    bound = q.BOUND[stage]

    def change(n):
        # Numeric equality hides a signed zero bit flip.
        if stage == "vector":
            other.vectors[P + n - 1, 0] = -0.0
        else:
            other.scores[stage][P + n - 1] = -0.0

    change(bound - 1)
    rows = q.compare(control, other)
    assert rows[bound - 2][stage + "_diff"] == 1
    assert rows[bound - 1][stage + "_diff"] == 0
    change(40)
    with pytest.raises(Invalid, match=stage + "_bound"):
        q.compare(control, other)
    other = trial()
    change(bound)
    with pytest.raises(Invalid, match=stage + "_bound"):
        q.compare(control, other)


def test_last_possible_embedding_propagates_through_each_actual_head_width():
    def delay(pcm):
        result = np.zeros((len(pcm) // F, 96), dtype=np.float32)
        result[10:, 0] = pcm[: -10 * F : F]
        return result

    h = heads()
    for x in h.values():
        x.run = lambda _, args: [next(iter(args.values()))[0, 0, :1]]
    a = np.zeros((P + q.TAIL) * F, dtype=np.float32)
    b = a.copy()
    b[(P - 1) * F] = 1.0
    rows = q.compare(q.scan(a, delay, h), q.scan(b, delay, h))
    for stage, last in (("vector", 10), ("probe", 21), ("primary", 25)):
        assert [i for i, r in enumerate(rows, 1) if r[stage + "_diff"]] == [last]
        if stage != "vector":
            assert rows[last - 1][stage + "_direct"] == 1
    assert rows[25]["primary_diff"] == 0
    summary = q.Summary()
    summary.add(rows)
    stable = summary.report()["stable_from"]
    assert stable["primary"]["15"] == stable["probe"]["15"] == 0
    assert (
        stable["vector"]["11"] == stable["primary"]["26"] == stable["probe"]["22"] == 1
    )


@pytest.mark.parametrize("j,direct", [(1, 0), (14, 0), (15, 1), (25, 1)])
def test_criterion_inclusive_tail_frames_and_both_directions(j, direct):
    control, changed = trial(), trial(highs=[j])
    result = q.Summary()
    for first, second in ((control, changed), (changed, control)):
        result.add(q.compare(first, second))
    report = result.report()
    assert report["n"] == 2
    assert report["pairs_15_25"]["primary_direct"] == direct
    assert report["pairs_15_25"]["primary_reverse"] == direct
    assert report["last_diff"]["primary"] == {str(j): 2}
    assert report["by_frame"][j - 1]["primary_max_delta"] == q.qf.GATES["primary"]
    assert report["by_frame"][j - 1]["primary_changed_rise"] == 1


def test_previous_peak_in_either_arm_and_carry_never_count_as_first():
    a, b = trial(highs=[15]), trial(highs=[1, 15, 16, 17, 20], prefix=True)
    rows = q.compare(a, b)
    assert rows[0]["primary_changed_carry"] == 1
    assert rows[0]["primary_changed_rise"] == 0
    assert rows[14]["primary_both"] == 1
    assert rows[14]["primary_control_first"] == 1
    assert rows[15]["primary_changed_only_prior"] == 1
    assert not any(r["primary_direct"] or r["primary_reverse"] for r in rows)
    report = q.Summary()
    report.add(rows)
    assert report.pairs["primary_changed_only"] == 1
    assert report.pairs["primary_changed_carry"] == 1
    rows = q.compare(trial(prefix=True), trial(highs=[15]))
    assert rows[14]["primary_changed_first"] == 1
    assert rows[14]["primary_direct"] == 0


def test_numeric_difference_just_below_gate_is_not_a_crossing():
    c = trial()
    c.scores["primary"][P + 14] = float(np.nextafter(np.float32(0.4), np.float32(0.0)))
    row = q.compare(trial(), c)[14]
    assert row["primary_diff"] == row["primary_neither"] == 1
    assert not row["primary_direct"]


@pytest.mark.parametrize("field,value", [("frames", 76), ("tail_sha256", "a" * 64)])
def test_comparison_requires_equal_duration_and_tail_identity(field, value):
    a = trial()
    with pytest.raises(Invalid, match="misaligned"):
        q.compare(a, replace(a, **{field: value}))


@pytest.mark.parametrize(
    "failure",
    ("short", "partial", "shape", "nan", "s16", "window", "changed", "bad_head"),
)
def test_scan_fails_closed(failure):
    x = np.zeros((P + q.TAIL) * F, dtype=np.float32)
    front, h = Front(), heads()
    if failure == "short":
        x = x[:-F]
    elif failure == "partial":
        x = x[1:]
    elif failure == "shape":
        x = x[None, :]
    elif failure == "nan":
        x[0] = np.nan
    elif failure == "s16":
        x = x.astype("<i2")
    elif failure == "window":
        h["primary"].window = 15
    elif failure == "changed":

        def front(y):
            y.setflags(write=True)
            y[0] = 0.5
            return Front()(y)
    else:
        h["probe"].run = lambda *_: [np.array([np.nan], dtype=np.float32)]
    with pytest.raises(Invalid):
        q.scan(x, front, h)


def test_control_matches_full_history_and_all_tail_bounds():
    pcm, stats = q.scene("white", 90)
    controls, verification = q.certify(pcm, Oracle(), Front(), heads())
    assert verification["matched_frames"] == 120
    assert "replay_s" not in verification
    assert {row.tail_sha256 for row in controls.values()} == {stats["tail_sha256"]}
    assert [c.frames for c in controls.values()] == [74, 77, 81]
    assert 0 < stats["max_frame_rms"] <= 0.004
    with pytest.raises(Invalid, match="not_low"):
        q.scene("white", 512)


def test_valid_shorter_control_cannot_mask_a_different_embedding():
    def corrupt(x):
        v = Front()(x)
        if len(v) == P + q.TAIL:
            v[-1, 95] = 1
        return v

    pcm, _ = q.scene("zero", 0)
    with pytest.raises(Invalid, match="control_vectors"):
        q.certify(pcm, Oracle(), corrupt, heads())


def test_tune_only_and_pinned_manifest(monkeypatch, tmp_path):
    def invalid(*_):
        pytest.fail("non-tune bank was opened")

    monkeypatch.setattr(q.qf.signal.frozen, "bank", invalid)
    with pytest.raises(Invalid, match="qd2_bank"):
        q.validate(tmp_path / "blind")
    monkeypatch.setattr(
        q.qf.signal.frozen,
        "bank",
        lambda _: ({}, dict(split="tune", cases=348, manifest_sha256="1" * 64)),
    )
    with pytest.raises(Invalid, match="qd2_grid"):
        q.validate(tmp_path / "tune")


def test_full_locked_grid_with_generated_prefixes_and_in_memory_heads(monkeypatch):
    cases = {}
    for v in range(3):
        for i in (0, 1, 17, 18):
            for p in range(2):
                key = f"tune-{v}-{i:03}-{p}"
                cases[key] = dict(
                    id=key,
                    split="tune",
                    onset=30 * F + p * 320,
                    named=i < 2,
                    request=i < 2,
                )

    def generated(_, case):
        signal = np.zeros(87 * F, dtype=np.float32)
        signal[case["onset"] : case["onset"] + 8 * F] = 0.5
        return signal

    monkeypatch.setattr(q.qf.signal, "reference", generated)
    prefixes = q.prefixes(None, cases)
    checks = []
    for _ in range(2):
        front = Front()
        result = q.measure(prefixes, Oracle(), front, heads())
        assert len(front.calls) == 504 + 6 * (3 + 2)
        assert result["overall"]["n"] == 504
        assert result["overall"]["last_diff"]["primary"] == {"0": 504}
        assert result["by"]["prefix"]["named"]["n"] == 216
        assert result["by"]["prefix"]["unnamed"]["n"] == 216
        assert result["by"]["prefix"]["background"]["n"] == 72
        assert result["settings"]["comparisons"] == 20160
        assert not result["criterion"]["reproduced_in_matrix"]
        assert len(result["overall"]["by_frame"]) == 40
        for row in result["overall"]["by_frame"]:
            for head in q.WINDOWS:
                assert (
                    sum(
                        row[head + "_" + k]
                        for k in ("both", "control_only", "changed_only", "neither")
                    )
                    == 504
                )
        checks.append(result["measurements_sha256"])
        wire = json.dumps(result, allow_nan=False)
        assert "tune-0" not in wire and '"scores": [' not in wire
    assert checks[0] == checks[1]
    cases["tune-0-000-0"]["onset"] = 31 * F
    with pytest.raises(Invalid, match="qd2_case"):
        q.prefixes(None, cases)


@pytest.fixture
def cli(tmp_path, monkeypatch):
    root = tmp_path.resolve()
    args = SimpleNamespace(
        assets=root / "assets", bank=root / "tune", output=root / "report.json"
    )
    args.assets.mkdir()
    args.bank.mkdir()
    asset = args.assets / "toy-model"
    asset.write_bytes(b"generated")
    files = {"toy": asset}
    monkeypatch.setattr(q, "validate", lambda _: {})
    monkeypatch.setattr(q, "prefixes", lambda *_: [])
    monkeypatch.setattr(q, "source", lambda: dict(git="1" * 40))
    monkeypatch.setattr(
        q.qf,
        "load_models",
        lambda _: (
            Oracle(),
            Front(),
            heads(),
            files,
            q.exp.stamps(files),
            dict(sha256=dict(toy=q.exp.digest(asset))),
        ),
    )
    monkeypatch.setattr(
        q,
        "measure",
        lambda *_: dict(timings={}, criterion={}, measurements_sha256="a" * 64),
    )
    return args


def test_new_external_output_only(cli):
    payload = q.run(cli)
    assert json.loads(cli.output.read_text()) == payload
    assert cli.output.stat().st_mode & 0o777 == 0o600
    assert payload["synthetic_only"] and not payload["vad_measured"]
    assert not payload["production_authorized_by_report"]
    with pytest.raises(Invalid, match="qf1_paths"):
        q.run(cli)


@pytest.mark.parametrize(
    "fault", ("linked", "reserved", "inside_bank", "model", "bank", "source")
)
def test_untrusted_or_mutated_inputs_never_publish(cli, monkeypatch, fault):
    if fault == "linked":
        link = cli.assets.parent / "link"
        link.symlink_to(cli.bank, target_is_directory=True)
        cli.bank = link
    if fault == "reserved":
        cli.bank = cli.assets.parent / "holdout"
        cli.bank.mkdir()
    if fault == "inside_bank":
        cli.output = cli.bank / "bad.json"

    def changed(*_):
        if fault == "model":
            (cli.assets / "toy-model").write_bytes(b"replacement")
        if fault == "bank":
            monkeypatch.setattr(q, "validate", lambda _: {"other": 1})
        if fault == "source":
            monkeypatch.setattr(q, "source", lambda: dict(git="2" * 40))
        return dict(timings={})

    monkeypatch.setattr(q, "measure", changed)
    with pytest.raises(Invalid):
        q.run(cli)
    assert not cli.output.exists()
