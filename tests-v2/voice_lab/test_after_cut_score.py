"""HF31-D on the tiny BA15 synthetic fixture. No service, model or microphone."""

import json

import numpy as np
import pytest

import after_cut_score as score
from experiment import Invalid
from hybrid_run import encode, sha
from name_cover import native_score as f32
import test_addressed_inputs as tiny
from test_live_cache import archive, write
from test_live_inputs import _side
from test_rearm_proof import bits

lab = tiny.lab
N = score.FRAME


def _clip(pcm, kind, start, end, *, first=False, parent=None):
    raw = pcm[start * N : end * N]
    c = dict(
        ordinal=int(not first),
        kind=kind,
        parent=parent,
        has_parent=parent is not None,
        after_snapshot=False,
        continues_segment=False,
        leading_speech_cut=first,
        ambiguous_source=False,
        uncontested_wake=kind in score.WAKE,
        interrupted=None,
        capped=None,
        clipped_samples=0,
        pcm_sha256=sha(raw.tobytes()),
        samples=raw.size,
        start=start * N,
        end=end * N,
        shadow_nonempty=kind == "MultiRateWake",
        wake_score=f32(
            0.55 if first else {"Command": 0.60, "MultiRateWake": 0.80}.get(kind, 0.0)
        ),
    )
    return c


def _record(root, case, i, arm):
    raw = (root / score.ba.BANK / (case["id"] + ".wav")).read_bytes()[44:]
    pcm = np.frombuffer(raw, "<i2").astype("<f4") / np.float32(32768)
    prefix = np.frombuffer(score._prefix(True), "<i2").astype("<f4") / np.float32(32768)
    first = _clip(prefix, "Command", 17, 47, first=True)
    if arm == "a":
        clip = _clip(pcm, "FollowUp", 28, 46, parent=0)
    elif i:
        clip = _clip(pcm, "MultiRateWake", 32, 52)
    else:
        clip = _clip(pcm, "Command", 28, 52)
    covered = min(clip["end"], case["end"]) - max(clip["start"], case["onset"])
    clip.update(
        covered_samples=covered, full_span=covered == case["end"] - case["onset"]
    )
    n = 1 if arm == "a" else 2
    obs = dict(
        first=first,
        clips=[clip],
        primary=f32(0.15 if i else 0.60),
        bank=f32(0.80 if i else 0.25),
        elapsed_ms=[720, 2280, 2300],
        detected=n,
        selected=n,
        dropped=0,
        no_speech=0,
        incomplete=0,
        guard=0,
    )
    return {k: case[k] for k in score.FIELDS} | dict(
        schema="nexa-hf31c-v1",
        index=i,
        frames=pcm.size // N,
        mode="cut",
        observation=obs,
    )


@pytest.fixture
def pair(lab, monkeypatch):
    lab.bank["waves"][0]["scores"][34]["primary"] = bits(0.60)
    lab.bank["waves"][1]["scores"][39]["bank"] = bits(0.80)
    pin = write(
        lab.root / score.ba.NATIVE / (score.ba.BANK + ".json"), archive(lab.bank)
    )
    monkeypatch.setattr(score, "CACHE", pin)
    for name in ("a", "b", "b2", "a2"):
        d = lab.root / name
        d.mkdir(mode=0o700)
        write(
            d / "revision", ((score.A if name[0] == "a" else score.B) + "\n").encode()
        )
        rows = [
            _record(lab.root, c, i, name[0]) for i, c in enumerate(lab.cases.values())
        ]
        if name.endswith("2"):
            rows[0]["observation"]["elapsed_ms"][2] += 10
        body = b"".join(map(encode, rows))
        write(d / "cut.jsonl", body)
        side = _side("current")
        side.update(
            schema=score.binder.CACHE,
            cache_sha256=pin,
            capture_sha256=sha(body),
            stored=lab.bank["key"],
            requested=lab.bank["key"] | {"probe": None},
            cases=score.ba.CASES,
            frames=score.ba.FRAMES,
            parakeet="live",
            recorded_wake_sum_ms=1.25 * score.ba.FRAMES,
            pipeline_wall_sum_ms=5000.0,
        )
        side["policy"].update(
            threshold=score.binder.THRESHOLD, probe_delay_ms=0, probe_min=None
        )
        write(d / "cut.jsonl.cache.json", encode(side))
    return lab.root


def _mutate(folder, change):
    rows = list(map(json.loads, (folder / "cut.jsonl").read_bytes().splitlines()))
    side = json.loads((folder / "cut.jsonl.cache.json").read_bytes())
    change(rows, side)
    raw = b"".join(map(encode, rows))
    write(folder / "cut.jsonl", raw)
    side["capture_sha256"] = sha(raw)
    write(folder / "cut.jsonl.cache.json", encode(side))


def _compare(root, repeat=False):
    return score.compare(
        root,
        "cut",
        root / "a",
        root / "b",
        [root / "b2", root / "a2"] if repeat else None,
    )


def test_complete_request_and_partial_new_control_are_separate(pair):
    out = _compare(pair)
    assert _compare(pair, True)["observation_sha256"] == out["observation_sha256"]
    assert encode(out) == encode(_compare(pair))
    assert out["groups"]["off_literal"]["complete"] == dict(a=0, b=1, gained=1, lost=0)
    assert out["groups"]["controls"]["complete"]["b"] == 0
    assert out["groups"]["negated"]["multi_rate"]["gained"] == 1
    assert out["changed_indices"]["parent"] == [0, 1]
    (new,) = out["new_control_clips"]
    assert new["first_independent_wave"] and not new["full_span"]
    assert (new["index"], new["start"], new["end"]) == (1, 32 * N, 52 * N)
    assert out["lost_control_clips"] == []


@pytest.mark.parametrize(
    "field,value",
    [
        ("start", False),
        ("start", N),
        ("end", 52 * N + 1),
        ("end", 99 * N),
        ("end", None),
        ("samples", 1),
        ("kind", "Command"),
        ("kind", "Unrecognized"),
        ("ordinal", True),
        ("has_parent", True),
        ("parent", 0),
        ("clipped_samples", True),
        ("shadow_nonempty", False),
        ("pcm_sha256", "f" * 64),
        ("covered_samples", 0),
        ("full_span", True),
        ("wake_score", 0.59),
        ("leading_speech_cut", 0),
        ("extra", "bad"),
    ],
)
def test_corrupt_resealed_clip(pair, field, value):
    _mutate(
        pair / "b", lambda r, s: r[1]["observation"]["clips"][0].update({field: value})
    )
    with pytest.raises(Invalid):
        _compare(pair)


@pytest.mark.parametrize(
    "change",
    [
        lambda r, s: r.reverse(),
        lambda r, s: r.pop(),
        lambda r, s: r[0].update(index=False),
        lambda r, s: r[1].update(sha256=r[0]["sha256"]),
        lambda r, s: r[1].update(request=0),
        lambda r, s: r[1].update(observation=None),
        lambda r, s: r[0].update(mode="intact"),
        lambda r, s: r[0]["observation"].update(primary=0.0),
        lambda r, s: r[0]["observation"].update(bank=0.6),
        lambda r, s: r[1]["observation"].update(elapsed_ms=[600, 2000, 2300]),
        lambda r, s: r[0]["observation"].update(detected=True),
        lambda r, s: r[0]["observation"]["first"].update(leading_speech_cut=False),
        lambda r, s: r[0]["observation"]["first"].update(pcm_sha256="0" * 64),
        lambda r, s: s.update(cache_sha256="a" * 64),
        lambda r, s: s["stored"].update(probe=None),
        lambda r, s: s["requested"].update(bank=False),
        lambda r, s: s["policy"].update(threshold=0.39),
        lambda r, s: s.update(unknown=True),
    ],
)
def test_reject_bad_metadata_order_clock_pins_and_pulse(pair, change):
    _mutate(pair / "b", change)
    with pytest.raises(Invalid):
        _compare(pair)


def test_reverse_requires_new_files_correct_order_and_no_non_time_drift(pair):
    for repeat in ([pair / "a2", pair / "b2"], [pair / "b", pair / "a"]):
        with pytest.raises(Invalid):
            score.compare(pair, "cut", pair / "a", pair / "b", repeat)
    _mutate(
        pair / "b2",
        lambda r, s: r[1]["observation"]["clips"][0].update(leading_speech_cut=True),
    )
    with pytest.raises(Invalid, match="replica"):
        _compare(pair, True)


def test_no_publication_does_not_excuse_truncated_pcm(pair):
    def blank(rows, side):
        rows[1]["observation"].update(clips=[], selected=1, detected=1)

    for name in ("a", "b"):
        _mutate(pair / name, blank)
    assert _compare(pair)["groups"]["controls"]["no_publication"]["b"] == 1
    path = pair / score.ba.BANK / "blind-40-012-1.wav"
    write(path, path.read_bytes()[:-2])
    with pytest.raises(Invalid):
        _compare(pair)


def test_pilot_and_skipped_rows():
    cases = list(score.ba.bank.grid())
    chosen = [c for i, c in enumerate(cases) if score._pilot(i)]
    assert len(chosen) == 24
    assert len({(c["category"], c["profile"]) for c in chosen}) == 24
    assert len({(c["category"], c["voice_index"]) for c in chosen}) == 24
    c = cases[1] | dict(sha256="a" * 64, onset=N, end=2 * N)
    row = {k: c[k] for k in score.FIELDS} | dict(
        schema="nexa-hf31c-v1", mode="cut-pilot", index=1, frames=1, observation=None
    )
    assert score._observation(1, c, row, "cut-pilot", [[0.0, 0.0]], b"") is None
    row["observation"] = {}
    with pytest.raises(Invalid):
        score._observation(1, c, row, "cut-pilot", [[0.0, 0.0]], b"")


def test_mixed_clip_is_verified_but_never_exported_as_offsets():
    joined = (
        score._prefix(True) + np.repeat(np.arange(100, 105, dtype="<i2"), N).tobytes()
    )
    data = np.frombuffer(joined, "<i2").astype("<f4") / np.float32(32768)
    c = _clip(data, "Command", 54, 59) | dict(start=None, end=None)
    assert score._bounds(c, joined) == (54 * N, 59 * N)
    assert not next(
        score._additions(
            0,
            {"id": "fixture", "sha256": "x", "category": "quoted"},
            [],
            [c | dict(covered_samples=2 * N, full_span=True)],
        )
    )["wav_slice"]
    with pytest.raises(Invalid):
        score._bounds(c | dict(pcm_sha256="a" * 64), joined)


def test_command_released_from_parent_and_an_extra_clip_are_not_double_counted(pair):
    def release(rows, side):
        b = json.loads((pair / "b" / "cut.jsonl").read_bytes().splitlines()[0])
        obs = b["observation"]
        obs["clips"][0].update(parent=0, has_parent=True)
        rows[0]["observation"] = obs

    _mutate(pair / "a", release)
    report = _compare(pair)
    assert report["groups"]["off_literal"]["command"]["gained"] == 1
    assert report["transitions"]["command"]["gained"] == [0]
    linked = json.loads((pair / "a" / "cut.jsonl").read_bytes().splitlines()[0])[
        "observation"
    ]["clips"][0]
    single = linked | dict(parent=None, has_parent=False)
    case = dict(
        id="synthetic", sha256="fixture", category="quoted", request=False, named=False
    )
    one, two = list(
        score._additions(0, case, [linked], [single, single | dict(ordinal=2)])
    )
    assert one["previously_linked"] and one["first_independent_wave"]
    assert two["ordinal"] == 2
    (extra,) = score._additions(0, case, [single], [single, single | dict(ordinal=2)])
    assert not extra["first_independent_wave"]


def test_reversing_outcomes_exposes_regressions(pair):
    a, b = [(pair / arm / "cut.jsonl").read_bytes() for arm in ("a", "b")]
    for arm, data in (("a", b), ("b", a)):
        _mutate(
            pair / arm,
            lambda rows, side: rows.__setitem__(
                slice(None), list(map(json.loads, data.splitlines()))
            ),
        )
    out = _compare(pair)
    assert out["groups"]["off_literal"]["complete"]["lost"] == 1
    assert out["transitions"]["independent"] == {"gained": [], "lost": [0, 1]}
    assert len(out["lost_control_clips"]) == 1
    assert not out["new_control_clips"]


def test_cli_outputs_no_rows_after_bad_cache_or_raw_bytes(pair, capsys):
    args = [str(pair), "--mode", "cut", "--a", str(pair / "a"), "--b", str(pair / "b")]
    assert score.main(args) == 0
    assert json.loads(capsys.readouterr().out)["waves"] == 2
    path = pair / "b" / "cut.jsonl"
    write(path, path.read_bytes().replace(b'"index":1', b'"index":0', 1))
    assert score.main(args) == 2
    output = capsys.readouterr()
    assert not output.out and str(pair) not in output.err
    raw = pair / score.ba.NATIVE / (score.ba.BANK + ".json")
    write(raw, raw.read_bytes()[:-1])
    assert score.main(args) == 2 and not capsys.readouterr().out
