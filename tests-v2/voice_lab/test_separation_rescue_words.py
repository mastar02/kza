"""SS132. No model, real in-process service/socket with a synthetic backend."""

import asyncio
from copy import deepcopy

import numpy as np
import pytest

from experiment import Invalid
from hybrid_run import encode, sha
import separation_rescue_words as words
import test_separation_rescue_echo as echo
import test_separation_words as tape

book, setup, harness, lab = tape.book, tape.setup, tape.harness, tape.lab_fixture
cases = echo.cases
ARM = "noisy"
STAMP = b"synthetic-only"
ANCHOR = sha(STAMP)


def data(cases, arm=ARM, n=4):
    keys = list(cases)[:n]
    clips, _ = echo._trial(cases, keys)
    flags = {k: dict(publications=0) for k in cases}
    jobs = []
    for i, (k, clip) in enumerate(clips.items()):
        wave = tape._pcm(clip["end"] - clip["start"], value=0.08 + i / 20)
        jobs.append((k, arm, wave))
    waves = {k: sha(x) for k, _, x in jobs}
    inv = dict(
        suite="vd86",
        arm=arm,
        anchor=ANCHOR,
        baseline=words.BASE,
        synthetic_only=True,
        independent_validation=False,
        production_authorized_by_report=False,
        baseline_flags=flags,
        additional=keys,
        multiple=keys[:1],
        vetoed=keys[-1:],
        no_crossing=keys,
        no_crossing_unmarked=keys[:-1],
        counts=dict(
            readable=1528,
            additional=n,
            multiple=1,
            vetoed=1,
            no_crossing=n,
            no_crossing_unmarked=n - 1,
        ),
        cases_sha256=sha(encode(list(cases.items()))),
        first_clips_sha256=sha(encode(list(clips.items()))),
        wave_sha256=waves,
        schedule_sha256=sha(encode([(k, a, waves[k], x.size) for k, a, x in jobs])),
    )
    return cases, clips, jobs, inv


@pytest.fixture
def fixture(setup, cases, monkeypatch):
    h = setup
    h.samples = data(deepcopy(cases))
    monkeypatch.setitem(words.REFERENCES, ARM, (ANCHOR, 4))
    monkeypatch.setattr(words.src, "load", lambda *args: h.samples)
    monkeypatch.setattr(words, "WIDTH", 3)
    words.store.store_new(
        h.root, h.root / "ss98-vd86-noisy-measure", {"summary.json": STAMP}
    )
    h.args = (h.root, ARM, ANCHOR)
    return h


def run(h, **opts):
    return asyncio.run(words.process(*h.args, **opts))


def test_preflight_then_two_orders_across_shards(fixture, monkeypatch):
    h = fixture
    plan, grid = run(h)
    assert not h.loads and grid is None
    with pytest.raises(Invalid):
        run(h, acquire=sha(b"bad"))
    assert not h.loads
    seal, result = run(h, acquire=plan)
    warm = sha(bytes(64000))
    a, b, c, d = [sha(x) for k, arm, x in h.samples[2]]
    assert [item[0] for item in h.decodes] == [
        warm,
        a,
        b,
        c,
        warm,
        d,
        warm,
        d,
        c,
        b,
        warm,
        a,
    ]
    assert h.loads == h.unloads == 4
    assert list(result[2]["reverse"]) == list(result[1])
    monkeypatch.setattr(words.runs.probe, "_capture_jobs", pytest.fail)
    assert run(h, verify=seal) == (seal, result)
    with pytest.raises(Invalid):
        run(h, acquire=plan)
    with pytest.raises(Invalid):
        run(h, verify=plan)
    with pytest.raises(Invalid):
        run(h, verify=seal, acquire=plan)
    folder = h.root / "ss132-noisy-asr"
    path = folder / "forward-0.json"
    path.write_bytes((folder / "reverse-0.json").read_bytes())
    with pytest.raises(Invalid):
        run(h, verify=seal)


@pytest.mark.parametrize(
    "name",
    [
        "anchor",
        "arm",
        "source",
        "cases",
        "job",
        "wave",
        "veto",
        "order",
        "published",
        "clip",
        "schedule",
    ],
)
def test_drift_never_opens_a_lane(fixture, name):
    h = fixture
    plan, _ = run(h)
    cases, clips, jobs, inv = h.samples
    key = next(iter(clips))
    if name == "anchor":
        h.args = h.root, ARM, sha(b"other")
    elif name == "arm":
        inv["arm"] = "clean"
    elif name == "source":
        h.source[1]["extra.py"] = sha(b"new")
    elif name == "cases":
        cases = deepcopy(cases)
        cases[key]["slot"] = 800
        h.samples = cases, clips, jobs, inv
    elif name == "job":
        jobs[0] = (key, "clean", jobs[0][2])
    elif name == "wave":
        jobs[0] = (key, ARM, tape._pcm(jobs[0][2].size))
    elif name == "veto":
        inv["vetoed"] = []
    elif name == "order":
        jobs.reverse()
    elif name == "published":
        inv["baseline_flags"][key]["publications"] = 1
    elif name == "clip":
        clips[key]["end"] -= 1
    else:
        inv["schedule_sha256"] = sha(b"other")
    with pytest.raises(Invalid):
        run(h, acquire=plan)
    assert not h.loads and not (h.root / "ss132-noisy-asr").exists()


@pytest.mark.parametrize("arm", words.ARMS)
def test_shape_and_immutable_subset(arm, cases):
    full = data(cases, arm)
    _, clips, jobs, inv = full
    check = words._jobs_for(arm, jobs, list(clips), inv["wave_sha256"])
    assert check(jobs) == [(k, a, x.base) for k, a, x in jobs]
    name, _, wave = jobs[0]
    for other in (
        wave.copy(),
        wave[:-1],
        wave.reshape(2, -1),
        wave.view("<f8"),
        tape._pcm(3, np.nan),
        tape._pcm(2, np.inf),
        tape._pcm(5, 1.1),
    ):
        with pytest.raises(Invalid):
            check([(name, arm, other), *jobs[1:]])
    with pytest.raises(Invalid):
        check(jobs[1:])
    with pytest.raises(Invalid):
        check(jobs[::-1])


def test_block_edges():
    ids = list(range(625))
    seq = list(words._blocks(ids))
    assert len(seq) == 6
    assert [len(b) for _, _, b in seq] == [312, 312, 1] * 2
    assert [k for _, o, b in seq if o == "reverse" for k in b] == ids[::-1]


def test_three_upstream_branches_are_closed_before_reading(tmp_path, cases):
    assert list(words.REFERENCES) == list(words.ARMS)
    assert [n for _, n in words.REFERENCES.values()] == [245, 211, 56]
    assert len({v[0] for v in words.REFERENCES.values()}) == 3
    for arm, (anchor, n) in words.REFERENCES.items():
        assert words.runs.provenance.digest(anchor)
        with pytest.raises(Invalid, match="ss132_arm"):
            words.context(tmp_path.resolve(), arm, sha(b"substitute"))
        with pytest.raises(Invalid, match="ss132_population"):
            words.header(arm, anchor, data(cases, arm), {}, {})


def test_acquisition_seals_direct_and_transitive_dependencies(fixture):
    _, source, _ = words.context(*fixture.args)
    assert set(source["files"]) >= {
        "separation_rescue_words.py",
        "separation_cross.py",
        "fresh_mix.py",
        "sherpa_score.py",
        "delivery_signal_words.py",
        "voice_design_capture.py",
        "separation_rescue_run.py",
        "separation_rescue_inputs.py",
        "separation_rescue_score.py",
        "separation_rescue_echo.py",
        "journey_inputs.py",
    }
    for name, digest in source["files"].items():
        if name != "module.py":
            assert digest == words.exp.digest(words.exp.LAB / name)


def test_conflicting_descriptions_of_the_same_module_rejected(fixture):
    fixture.source[1]["separation_cross.py"] = sha(b"other")
    with pytest.raises(Invalid, match="ss132_dependency_change"):
        run(fixture)
    assert fixture.loads == 0


def test_header_rejects_malformed_branches_and_invalid_service_width(
    fixture, monkeypatch
):
    for arm in (None, [], "unsupported"):
        with pytest.raises(Invalid, match="ss132_population"):
            words.header(arm, ANCHOR, fixture.samples, {}, {})
    for n in (0, True, 313):
        monkeypatch.setattr(words, "WIDTH", n)
        with pytest.raises(Invalid, match="ss132_population"):
            run(fixture)
    assert not fixture.loads
