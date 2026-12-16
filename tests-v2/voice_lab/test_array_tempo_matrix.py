"""Synthetic, fully in-memory PR5-B event and scoring tests with a fake CLI producer."""

import copy
import json
from pathlib import Path

import pytest

import array_lab as lab
import array_tempo as cache
import array_tempo_matrix as run
import array_tempo_matrix_score as score
import experiment as exp
import test_array_tempo as producer


def event(plan, links, index=0, rotation=0, reverse=False, arm="desk"):
    trial = plan["trials"][index]
    order = [(role + rotation) % 4 for role in trial["order"]]
    keys = links[index]["pcm_sha256"]
    rooms = [
        dict.fromkeys(run.COUNTERS, 0)
        | dict(
            pcm=keys[(r - rotation) % 4],
            tempo=(r == 0 or arm.startswith("all_")),
            opens=[],
            drops=[],
        )
        for r in range(4)
    ]
    return dict(
        index=index,
        rotation=rotation,
        reverse=reverse,
        arm=arm,
        order=order[::-1] if reverse else order,
        rooms=rooms,
        calls=[],
        published=[],
    )


def send(row, room=0, tempo=True, ambiguous=False, start=0):
    score_bits = producer.bits(0.62 if tempo else 0.8)
    r = row["rooms"][room]
    r.update(
        selected=1,
        detected=1,
        published=1,
        opens=[dict(frame=4 if tempo else 2, score=score_bits, tempo=tempo)],
    )
    clip = dict(
        room=room,
        kind="tempo" if tempo else "primary",
        start=start,
        end=31 * lab.FRAME,
        solo=not ambiguous,
        ambiguous=ambiguous,
        cut=False,
        score=score_bits,
        pcm="d" * 64,
    )
    row["published"].append(clip)
    if tempo:
        starts = [start if other["pcm"] == r["pcm"] else None for other in row["rooms"]]
        row["calls"].append(
            dict(pcm=clip["pcm"], samples=clip["end"] - start, starts=starts)
        )
    return row


@pytest.fixture
def data():
    plan = cache.plan(producer.grid())
    plan["trials"] = plan["trials"][:4]
    raw, links = producer.rows(plan)
    return plan, links, raw


def verify(row, data):
    expected = tuple(row[k] for k in ("index", "rotation", "reverse", "arm"))
    return run._checked(row, expected, *data)


def test_roles_round_trip_and_true_primary_remains_primary(data):
    plan, links, _ = data
    base = send(event(plan, links, 1, 3, True), 0, False)
    assert verify(base, data) is base
    row = send(event(plan, links, 2, 3, True, "all_pr3"), 3)
    assert row["calls"][0]["starts"] == [0] * 4
    assert verify(row, data) is row
    row["order"].reverse()
    with pytest.raises(exp.Invalid, match="trial_order"):
        verify(row, data)


@pytest.mark.parametrize(
    "path,value",
    [
        (("rooms", 0, "pcm"), "b" * 64),
        (("rooms", 0, "tempo"), False),
        (("rooms", 0, "opens", 0, "score"), producer.bits(0.61)),
        (("rooms", 0, "opens", 0, "frame"), 3),
        (("rooms", 0, "opens", 0, "frame"), 12),
        (("rooms", 0, "opens", 0, "tempo"), False),
        (("rooms", 0, "selected"), True),
        (("rooms", 0, "pending_capture"), 1),
        (("rooms", 0, "pending_send"), 1),
        (("rooms", 0, "guard"), -1),
        (("rooms", 0, "published"), 0),
        (("calls",), []),
        (("calls", 0, "starts"), [None, 0, None, None]),
        (("calls", 0, "pcm"), "c" * 64),
        (("calls", 0, "samples"), 0),
        (("published", 0, "end"), 29 * lab.FRAME),
        (("published", 0, "room"), True),
        (("published", 0, "solo"), "yes"),
        (("published", 0, "kind"), "primary"),
        (("published", 0, "start"), 1),
        (("published", 0, "text"), "unexpected"),
    ],
)
def test_mutations_rejected(data, path, value):
    row = send(event(*data[:2]))
    assert verify(row, data) is row
    ptr = row
    for key in path[:-1]:
        ptr = ptr[key]
    ptr[path[-1]] = value
    with pytest.raises(exp.Invalid):
        verify(row, data)


def test_rejection_after_verification_cannot_be_misclassified_as_pending(data):
    row = send(event(*data[:2], arm="all_pr4"))
    room = row["rooms"][0]
    room.update(
        dropped=1,
        published=0,
        drops=[dict(stage="secondary_publication", cause="lab_secondary_yield")],
    )
    row["published"].clear()
    assert verify(row, data) is row
    row["calls"].clear()
    with pytest.raises(exp.Invalid, match="verifier_count"):
        verify(row, data)
    room.update(
        selected=0, drops=[dict(stage="provisional", cause="quiet_proof_invalid")]
    )
    assert verify(row, data) is row
    room["drops"][0]["cause"] = "invented"
    with pytest.raises(exp.Invalid, match="unexpected_drop"):
        verify(row, data)


def test_tied_competitors_require_separate_calls_and_count_duplicates(data):
    plan, links, _ = data
    both = send(send(event(plan, links, 2, arm="all_pr3"), 0), 2)
    verify(both, data)
    ctx = score.context(plan["samples"][0], plan["trials"][2], both)
    result = score.outcome(plan["samples"][0], ctx, both)
    assert ctx["target"] == "tie" and result["duplicate"] and result["wrong_clear"]
    assert not result["success"]
    both["calls"].pop()
    with pytest.raises(exp.Invalid, match="unverified_tempo"):
        verify(both, data)


def test_duplicated_clip_cannot_reuse_the_same_opening(data):
    row = send(event(*data[:2]))
    row["calls"] *= 2
    row["published"] *= 2
    room = row["rooms"][0]
    room.update(detected=2, selected=2, published=2)
    room["opens"].append(dict(frame=11, tempo=True, score=producer.bits(0.62)))
    # Drop the second opening from the published range in both copies.
    for c in row["calls"]:
        c["samples"] = 10 * lab.FRAME
    for c in row["published"]:
        c["end"] = 10 * lab.FRAME
    with pytest.raises(exp.Invalid, match="unopened_clip"):
        verify(row, data)


def test_pending_is_a_failure_and_never_a_miss_or_silent_success(data):
    plan, links, _ = data
    row = send(event(plan, links))
    ctx = score.context(plan["samples"][0], plan["trials"][0], row)

    def result():
        return score.outcome(plan["samples"][0], ctx, verify(row, data))

    assert result()["success_solo"]
    row["published"][0]["cut"] = True
    assert not result()["success"]
    row["published"].clear()
    room = row["rooms"][0]
    room.update(pending_send=1, published=0)
    assert result()["pending"] and not result()["miss"]
    room.update(pending_send=0, selected=0, pending_capture=1)
    row["calls"].clear()
    assert result()["pending"] and not result()["miss"]


def test_wrong_inherited_primary_is_distinct_from_new_secondary_or_ambiguous(data):
    plan, links, _ = data
    s, t = plan["samples"][0], plan["trials"][1]
    primary = send(event(plan, links, 1), 1, False)
    ctx = score.context(s, t, primary)

    def compare(other):
        return score.compare(
            ctx,
            primary,
            other,
            score.outcome(s, ctx, primary),
            score.outcome(s, ctx, other),
        )

    inherited = compare(primary)
    assert inherited["wrong_first_inherited"] and not inherited["wrong_first_new_tempo"]
    tempo = send(event(plan, links, 1, arm="all_pr3"), 1)
    assert compare(tempo)["wrong_first_new_tempo"]
    veto = copy.deepcopy(primary)
    veto["published"][0].update(ambiguous=True, solo=False)
    delta = compare(veto)
    assert (
        delta["wrong_resolved"]
        and delta["primary_degraded"]
        and not delta["primary_changed"]
    )
    assert not score.outcome(s, ctx, veto)["first_wrong"]
    moved = send(event(plan, links, 1), 0, False, True)
    order = score._orders(veto, moved)
    assert order["first_room_changes"] and not order["first_clear_changes"]


def test_whole_scene_success_accounts_for_delay_and_controls(data):
    plan, links, _ = data
    row = send(event(plan, links, 1), 1, False)
    s = plan["samples"][0]
    ctx = score.context(s, plan["trials"][1], row)
    row["published"][0]["end"] = s["end"]
    assert not score.outcome(s, ctx, row)["first_intact"]
    for number, label in [(17, "unnamed"), (54, "mention"), (57, "negated")]:
        control = score.context(
            s | {"id": f"tune-0-{number:03}-0"}, plan["trials"][1], row
        )
        result = score.outcome(s, control, row)
        assert (
            control["label"] == label
            and result["exposure"]
            and not result["wrong_clear"]
        )


def fake_rows(plan, links):
    for i, t in enumerate(plan["trials"]):
        for rotation in (0, 3):
            for reverse in (False, True):
                for arm in score.ARMS:
                    row = event(plan, links, i, rotation, reverse, arm)
                    # A gain, a loss and a new exposure cannot cancel one another.
                    if i == 0 and rotation == 0 and arm == "desk":
                        send(row)
                    if i == 4 and rotation == 3 and arm == "all_pr3":
                        send(row, 3)
                    if i == 17 * 4 and rotation == 3 and arm == "all_pr3":
                        send(row, 3)
                    if t["profile"] == "gain" and arm != "all_pr4":
                        send(row, (rotation + 1) % 4, False)
                    yield row


@pytest.fixture
def synthetic(tmp_path, monkeypatch):
    root = tmp_path.resolve()
    parent = root / "rc40pr5a2"
    out = root / "rc40pr5b1"
    source = {"git": "1" * 40, "files": {"producer": "2" * 64}}
    monkeypatch.setattr(cache.engine, "verify", lambda *_: (producer.grid(), {}, {}))
    monkeypatch.setattr(cache, "_source", lambda: source)
    monkeypatch.setattr(run, "_source", lambda: {"git": "3" * 40})
    parent.mkdir(mode=0o700)
    state = cache._environment(root)
    plan = state[0]
    raw, links = producer.rows(plan)
    cache._write(parent / "plan.json", plan)
    producer._jsonl(parent / "links.jsonl", links)
    producer._jsonl(parent / "trace.jsonl", raw.values())
    cache._write(
        parent / "proof.json",
        {
            **{
                n + "_sha256": exp.digest(parent / f)
                for n, f in (
                    ("plan", "plan.json"),
                    ("trace", "trace.jsonl"),
                    ("links", "links.jsonl"),
                )
            },
            "scenes": len(links),
            "distinct": len(raw),
            "frames": sum(
                len(raw[k]["vad"]) for row in links for k in row["pcm_sha256"]
            ),
        },
    )
    report = cache._inspect(parent, state, False)[3]
    cache._write(parent / "run.json", report)
    seal = exp.digest(parent / "run.json")
    calls = []

    def native(cmd, env):
        assert (
            run.TEST in cmd
            and "voice-lab" in cmd
            and all("hardware" not in p for p in cmd)
        )
        assert (
            "--ignored" in cmd
            and "--exact" in cmd
            and env["CUDA_VISIBLE_DEVICES"] == ""
        )
        assert (
            Path(env["NEXA_TEMPO_CACHE"]) == parent
            and Path(env["NEXA_TEMPO_OUT"]) == out
        )
        assert env["NEXA_TEMPO_ROOT"] == str(root)
        assert env["NEXA_TEMPO_TRACE_SHA256"] == report["files"]["trace.jsonl"]
        assert env["NEXA_TEMPO_LINKS_SHA256"] == report["files"]["links.jsonl"]
        assert env["NEXA_TEMPO_PLAN_SHA256"] == report["files"]["plan.json"]
        calls.append("native")
        producer._jsonl(out / "observed.jsonl", fake_rows(plan, links))
        return 0

    monkeypatch.setattr(exp, "invoke", native)
    return [str(root), str(out), "--input", parent.name, seal], out, calls


def test_cli_all_4608_observations_paired_and_reverified_offline(synthetic, capsys):
    argv, out, calls = synthetic
    assert run.main([*argv[:-1], "0" * 64]) == 2
    assert not out.exists() and not calls
    assert run.main(argv) == 0
    seal = capsys.readouterr().out.strip()
    assert seal == exp.digest(out / "run.json")
    assert run.main([*argv, "--verify", seal]) == 0
    assert calls == ["native"]
    report = json.loads((out / "run.json").read_bytes())
    assert not report["asr_measured"] and not report["rollout_eligible"]
    assert report["producer"]["sha256"] == argv[-1]
    assert report["source"]["git"] != report["producer"]["git"]
    summary = report["summary"]
    for arm in score.ARMS:
        overall = summary["groups"]["overall"][arm]
        assert (
            overall["trials"],
            overall["directed"],
            overall["ties"],
            overall["controls"],
        ) == (1152, 408, 204, 540)
        assert summary["orders"][arm]["pairs"] == 576
    totals = summary["pairs"]["desk_to_all_pr3"]
    assert totals["gain"] == totals["loss"] == totals["new_exposure"] == 2
    assert totals["wrong_first_inherited"] == 204
    assert "desk_loss" in summary["blockers"]["all_pr3"]
    assert "desk_added_control" in summary["blockers"]["all_pr3"]
    assert len((out / "paired.jsonl").read_text().splitlines()) == 1152
    assert run.main(argv) == 2
    assert run.main([*argv, "--verify", "a" * 64]) == 2
    assert calls == ["native"]


def test_offline_rejects_extras_missing_and_resealing_mutated_comparison(synthetic):
    argv, out, calls = synthetic
    assert run.main(argv) == 0
    path = out / "run.json"
    seal = exp.digest(path)
    check = [*argv, "--verify", seal]
    extra = out / "extra"
    extra.write_bytes(b"x")
    assert run.main(check) == 2
    extra.unlink()
    paired = out / "paired.jsonl"
    original = paired.read_bytes()
    paired.write_bytes(original.replace(b'"success":true', b'"success":false', 1))
    assert run.main(check) == 2
    paired.write_bytes(original)
    raw = out / "observed.jsonl"
    raw.write_bytes(raw.read_bytes().split(b"\n", 1)[1])
    assert run.main(check) == 2
    assert calls == ["native"]
