"""HF32-D. Generated WAVs, real cache and capture checks, no recognition."""

import json

import pytest

import after_cut_receipts as proof
import after_cut_score as hf31
from experiment import Invalid
from hybrid_run import encode, sha
import test_after_cut_score as original
from test_live_cache import write

lab = original.lab
pair = original.pair
MODE = "cut-proof"
PILOT = "cut-proof-pilot"
CANARY = "synthetic shadow Ñ"
ORDER = ("a", "b", "b2", "a2")


def _read(folder, mode=MODE):
    return list(map(json.loads, (folder / f"{mode}.jsonl").read_bytes().splitlines()))


def _seal(folder, rows, side, mode=MODE):
    raw = b"".join(map(encode, rows))
    write(folder / f"{mode}.jsonl", raw)
    write(
        folder / f"{mode}.jsonl.cache.json",
        encode(side | dict(capture_sha256=sha(raw))),
    )


def _change(folder, edit):
    rows = _read(folder)
    side = json.loads((folder / f"{MODE}.jsonl.cache.json").read_bytes())
    edit(rows)
    _seal(folder, rows, side)


@pytest.fixture
def captures(pair):
    for arm in ORDER:
        source = pair / arm
        folder = pair / ("proof-" + arm)
        folder.mkdir(mode=0o700)
        revision = proof.A if arm.startswith("a") else proof.B
        write(folder / "revision", (revision + "\n").encode())
        rows = _read(source, "cut")
        for row in rows:
            row.update(mode=MODE, schema="nexa-hf32c-v1")
            obs = row["observation"]
            obs["first"].update(rms=0.125, shadow="", command_tail="quiet")
            for c in obs["clips"]:
                if c["kind"] in hf31.WAKE:
                    second = c["kind"] == "MultiRateWake"
                    c.update(
                        rms=0.0625,
                        shadow=CANARY if second else "",
                        command_tail="continued" if second else "unknown",
                    )
        side = json.loads((source / "cut.jsonl.cache.json").read_bytes())
        _seal(folder, rows, side)
    return pair


def _get(root, *, repeat=True, mode=MODE):
    a, b, b2, a2 = [root / ("proof-" + arm) for arm in ORDER]
    return proof.acquire(root, mode, a, b, (b2, a2) if repeat else None)


def test_reports_separate_both_identities_and_preserve_raw_rows(captures):
    historical = original._compare(captures, True)
    report, (a, b) = _get(captures)
    once, rows = _get(captures, repeat=False)
    assert (a, b) == rows
    assert report["schema"] == "nexa-hf32d-v1"
    assert report["synthetic_only"] is True
    for flag in (
        "production_authorized_by_report",
        "physical_actions_measured",
        "independent_validation",
    ):
        assert report[flag] is False
    assert report["waves"] == report["verified_waves"] == 2
    assert report["legacy_observation_sha256"] == historical["observation_sha256"]
    assert report["observation_sha256"] == once["observation_sha256"]
    assert report["observation_sha256"] != report["legacy_observation_sha256"]
    assert report["revisions"] == [proof.A, proof.B]
    assert [r["revision"] for r in report["evidence"]] == [
        proof.A,
        proof.B,
        proof.B,
        proof.A,
    ]
    assert report["evidence"][:2] == once["evidence"]
    for i, arm in enumerate(ORDER):
        folder = captures / ("proof-" + arm)
        pin = report["evidence"][i]
        assert pin["capture_sha256"] == sha((folder / f"{MODE}.jsonl").read_bytes())
        assert pin["sidecar_sha256"] == sha(
            (folder / f"{MODE}.jsonl.cache.json").read_bytes()
        )
        if i < 2:
            assert encode(rows[i]) == encode(_read(folder))
    assert b"synthetic shadow" not in encode(report)
    assert b'"observation"' not in encode(report)
    identity = dict(
        mode=MODE,
        revisions=[proof.A, proof.B],
        manifest_sha256=hf31.ba.MANIFEST,
        cache_sha256=hf31.CACHE,
    )

    def facts(row):
        return {k: v for k, v in row["observation"].items() if k != "elapsed_ms"}

    expected = [
        (i, facts(left), facts(right))
        for i, (left, right) in enumerate(zip(a, b, strict=True))
    ]
    assert report["observation_sha256"] == sha(encode([identity, expected]))
    assert b[1]["observation"]["clips"][0]["shadow"] == CANARY


@pytest.mark.parametrize(
    ("arm", "index", "target", "field", "value"),
    [
        ("a", 0, "first", "rms", 0.0625),
        ("b", 1, "first", "command_tail", "unknown"),
        ("b", 0, "clips_1", "command_tail", "quiet"),
        ("b", 1, "clips_1", "rms", 0.25),
        ("b", 1, "clips_1", "shadow", "replacement"),
        ("a", 1, "clips_1", "leading_speech_cut", True),
    ],
)
def test_replica_failure_names_only_arm_wave_and_field(
    captures, arm, index, target, field, value
):
    def edit(rows):
        obs = rows[index]["observation"]
        c = obs["first"] if target == "first" else obs["clips"][0]
        c[field] = value

    _change(captures / ("proof-" + arm + "2"), edit)
    with pytest.raises(
        Invalid, match=f"^replica_disagreement_{arm}_{index}_{target}_{field}$"
    ):
        _get(captures)


@pytest.mark.parametrize(
    ("field", "value"),
    [("rms", 0.25), ("shadow", "different"), ("command_tail", "quiet")],
)
def test_each_extra_changes_the_proof_without_changing_hf31(captures, field, value):
    before, _ = _get(captures, repeat=False)
    _change(
        captures / "proof-b",
        lambda rows: rows[1]["observation"]["clips"][0].update({field: value}),
    )
    after, _ = _get(captures, repeat=False)
    assert after["legacy_observation_sha256"] == before["legacy_observation_sha256"]
    assert after["observation_sha256"] != before["observation_sha256"]
    assert after["evidence"] != before["evidence"]


@pytest.mark.parametrize(
    "edit",
    [
        lambda r: r[0].update(schema="nexa-hf31c-v1"),
        lambda r: r[0].update(mode="cut"),
        lambda r: r[1].update(index=True),
        lambda r: r[0]["observation"]["first"].update(kind=1),
        lambda r: r[0]["observation"]["first"].pop("command_tail"),
        lambda r: r[0]["observation"]["first"].update(shadow=CANARY),
        lambda r: r[0]["observation"]["first"].update(extra=True),
        lambda r: r[0]["observation"]["clips"][0].update(kind="RecoveredCommand"),
        lambda r: r[0]["observation"]["clips"][0].update(after_snapshot=True),
        lambda r: r[0]["observation"]["clips"][0].update(pcm_sha256="0" * 64),
        lambda r: r[1]["observation"].update(elapsed_ms=[599, 2200, 2300]),
    ],
)
def test_legacy_checks_and_closed_shape_survive_projection(captures, edit):
    _change(captures / "proof-b", edit)
    with pytest.raises(Invalid):
        _get(captures, repeat=False)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("rms", 0),
        ("rms", True),
        ("rms", -0.1),
        ("rms", 1.1),
        ("shadow", None),
        ("shadow", "\u3000\t"),
        ("shadow", "ñ" * 2049),
        ("shadow", "\ud800"),
        ("command_tail", None),
        ("command_tail", "Quiet"),
    ],
)
def test_invalid_multirate_proof_is_rejected_even_if_resealed(captures, field, value):
    _change(
        captures / "proof-b",
        lambda r: r[1]["observation"]["clips"][0].update({field: value}),
    )
    with pytest.raises(Invalid, match="_b_1_clips_1$"):
        _get(captures, repeat=False)


@pytest.mark.parametrize("kind", ["Ambient", "FollowUp"])
def test_non_wakes_never_consume_any_proof_fields(kind):
    c = dict(kind=kind)
    assert proof._clip(c, "here") == c
    for key in proof.EXTRA:
        with pytest.raises(Invalid, match="^non_wake_proof_here$"):
            proof._clip(c | {key: None}, "here")


def test_mode_revision_unique_folders_and_reverse_order(captures):
    a, b, b2, a2 = [captures / ("proof-" + k) for k in ORDER]
    for repeat in ([], [b2], [b, a2], [a2, b2], [b2, a2, a]):
        with pytest.raises(Invalid):
            proof.acquire(captures, MODE, a, b, repeat)
    for mode in ("cut", "intact", "intact-proof", "cut-pilot", "../cut-proof"):
        with pytest.raises(Invalid, match="^comparison$"):
            proof.acquire(captures, mode, a, b)
    write(b / "revision", (hf31.B + "\n").encode())
    with pytest.raises(Invalid, match="^revision$"):
        _get(captures)


def test_only_valid_elapsed_times_are_ignored(captures):
    def update(rows):
        rows[0]["observation"]["elapsed_ms"] = [601, 2200, 2200]

    original_report, _ = _get(captures)
    _change(captures / "proof-a", update)
    report, (a, _) = _get(captures)
    assert a[0]["observation"]["elapsed_ms"] == [601, 2200, 2200]
    assert report["observation_sha256"] == original_report["observation_sha256"]
    assert report["evidence"] != original_report["evidence"]
    _change(
        captures / "proof-b2",
        lambda r: r[1]["observation"].update(elapsed_ms=[720, 2200, 11000]),
    )
    with pytest.raises(Invalid, match="^cadence_b2_1$"):
        _get(captures)


@pytest.mark.parametrize("replacement", [b"1e999", b"NaN", b'0.125,"rms":0.125'])
def test_nonfinite_or_duplicate_proof_keys_fail_before_projection(
    captures, replacement
):
    folder = captures / "proof-a"
    path = folder / f"{MODE}.jsonl"
    raw = path.read_bytes().replace(b'"rms":0.125', b'"rms":' + replacement, 1)
    side = folder / f"{MODE}.jsonl.cache.json"
    write(path, raw)
    write(side, encode(json.loads(side.read_bytes()) | dict(capture_sha256=sha(raw))))
    with pytest.raises(Invalid, match="^capture_json$"):
        _get(captures)


def test_cli_keeps_transcripts_out_of_success_and_failure(captures, capsys):
    paths = [str(captures / ("proof-" + k)) for k in ORDER]
    args = [
        str(captures),
        "--mode",
        MODE,
        "--a",
        paths[0],
        "--b",
        paths[1],
        "--repeat",
        *paths[2:],
    ]
    report, _ = _get(captures)
    assert proof.main(args) == 0
    output = capsys.readouterr()
    assert output.out.encode() == encode(report) and not output.err
    _change(
        captures / "proof-b2",
        lambda r: r[1]["observation"]["clips"][0].update(
            shadow="other synthetic secret"
        ),
    )
    assert proof.main(args) == 2
    output = capsys.readouterr()
    assert (
        not output.out
        and output.err == "HF32-D invalid: replica_disagreement_b_1_clips_1_shadow\n"
    )


def test_pilot_keeps_all_rows_checks_skips_and_matches_cut_pilot(captures, monkeypatch):
    # Repeat the tiny fixture's first signal in memory to cover the real pilot
    # schedule. The other tests exercise on-disk input, cache and file seals.
    cases, _, events = hf31._inputs(captures)
    base = next(iter(cases.values()))
    event = events[base["id"]]
    wav = (captures / hf31.ba.BANK / (base["id"] + ".wav")).read_bytes()
    grid = {c["id"]: base | dict(id=c["id"]) for c in hf31.ba.bank.grid()}
    inventory = (grid, dict(key={}, waves=list(grid)), {k: event for k in grid})
    checked = []
    monkeypatch.setattr(hf31.ba, "CASES", 1152)
    monkeypatch.setattr(hf31, "_inputs", lambda _: inventory)
    monkeypatch.setattr(hf31.cache, "read", lambda *_: wav)
    monkeypatch.setattr(hf31.ba.evidence, "signal", lambda k, *_: checked.append(k))

    def capture(folder, rev, mode, *_):
        row = _read(folder, MODE if mode == PILOT else "cut")[0]
        rows = [
            row
            | dict(
                id=k,
                index=i,
                mode=mode,
                observation=row["observation"] if hf31._pilot(i) else None,
            )
            for i, k in enumerate(grid)
        ]
        return rows, dict(revision=rev)

    monkeypatch.setattr(hf31, "_capture", capture)
    historical = hf31.compare(captures, "cut-pilot", captures / "a", captures / "b")
    checked.clear()
    report, (a, b) = _get(captures, mode=PILOT)
    assert checked == list(grid)
    assert len(a) == len(b) == report["verified_waves"] == 1152
    assert report["waves"] == sum(r["observation"] is not None for r in b) == 24
    assert a[1]["observation"] is b[1]["observation"] is None
    assert report["legacy_observation_sha256"] == historical["observation_sha256"]
    assert report["mode"] == PILOT

    def leak(*args):
        rows, seal = capture(*args)
        rows[1]["observation"] = rows[0]["observation"]
        return rows, seal

    monkeypatch.setattr(hf31, "_capture", leak)
    with pytest.raises(Invalid, match="^pilot_leak_a_1$"):
        _get(captures, mode=PILOT)


def test_limits_and_no_second_publication_still_require_the_waveform(captures):
    def change(rows):
        rows[0]["observation"].update(clips=[], selected=1, detected=1)
        obs = rows[1]["observation"]
        obs["first"]["rms"] = 0.0
        obs["clips"][0].update(shadow="ñ" * 2048, rms=1.0)

    _change(captures / "proof-b", change)
    _, (_, b) = _get(captures, repeat=False)
    assert b[0]["observation"]["clips"] == []
    assert len(b[1]["observation"]["clips"][0]["shadow"].encode()) == 4096
    path = captures / hf31.ba.BANK / (b[0]["id"] + ".wav")
    write(path, path.read_bytes()[:-2])
    with pytest.raises(Invalid):
        _get(captures, repeat=False)
