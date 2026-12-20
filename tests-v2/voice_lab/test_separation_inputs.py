"""SS120 uses generated BA1 annotations and short artificial PCM only."""

from copy import deepcopy
import numpy as np
import pytest

from experiment import Invalid
from hybrid_run import encode, sha
import separation_inputs as lab
import test_separation_cross as fixture
import test_separation_repeat as repeated

ba1 = fixture.ba1
prepare = repeated.prepare
F = fixture.F


@pytest.fixture
def grid(ba1, monkeypatch):
    slots, native, waves, captured, _ = ba1
    slots = deepcopy(list(slots))
    signals = list(waves)
    native = deepcopy(native)
    hits = deepcopy(list(captured.values()))
    # Two disjoint first/second windows with different levels, kinds and
    # synthetic text. Only the first is eligible for the replay.
    x = np.full(128 * F, 0.125, dtype="<f4")
    case = dict(slots[3][0], samples=x.size, sha256=fixture._digest(x))
    slots[3] = (case, x.copy(), case)
    native[3] = fixture.idle(case)
    x[89 * F :] = 0.25
    x.setflags(write=False)
    signals[3] = x
    fixture._reset(hits, signals, 3)
    fixture._clip(hits[3], x, first=29, last=58)
    single = deepcopy(hits[3])
    second = fixture.publish(hits[3], kind=5, first=89, last=121, tick=99)
    second["rms"] = 0.25
    cases = {case["id"]: case for case, _, _ in slots}
    monkeypatch.setattr(lab.inputs, "bank", lambda root: cases)

    def arm(root, kind, pin):
        assert pin == lab.ANCHORS[lab.ARMS.index(kind) - 1]
        rows = deepcopy(hits)
        if kind != "noisy":
            rows[3] = deepcopy(single)
        return slots, deepcopy(native), signals, rows

    monkeypatch.setattr(lab, "_arm", arm)
    monkeypatch.setattr(lab, "_stamps", lambda root: 1)
    monkeypatch.setattr(lab, "SIZES", (1, 3, 3, 3))
    return slots, cases, signals, hits


def test_first_only_and_fixed_case_order(grid, tmp_path, capsys):
    slots, original, waves, hits = grid
    before = [(sha(x), sha(y)) for (_, x, _), y in zip(slots, waves, strict=True)]
    _, cases, clips, extra, jobs, inventory = lab.load(tmp_path)
    assert len(cases) == inventory["all_positions"] == 1204
    assert inventory["anchors"] == list(lab.ANCHORS)
    assert inventory["deliveries"] == dict(zip(lab.ARMS, (1, 3, 3, 3), strict=True))
    assert inventory["multiple"] == dict(native=0, noisy=1, clean=0, enhance=0)
    assert extra["noisy"] == [slots[3][0]["id"]]
    assert [(k, a) for k, a, _ in jobs] == [
        (k, a) for k in original for a in lab.ARMS if k in clips[a]
    ]
    native = jobs[0]
    assert native[:2] == (slots[2][0]["id"], "native")
    assert sha(native[2]) == sha(slots[2][1][16 * F : 64 * F])
    assert len(jobs) == 10 and all(
        not p.flags.writeable and type(p.base) is bytes and len(p.base) == p.nbytes
        for _, _, p in jobs
    )
    key = slots[3][0]["id"]
    first, second = hits[3]["clips"]
    assert clips["noisy"][key] == first != second
    [chosen] = [pcm for k, arm, pcm in jobs if (k, arm) == (key, "noisy")]
    assert (
        sha(chosen) == sha(waves[3][29 * F : 58 * F]) != sha(waves[3][89 * F : 121 * F])
    )
    with pytest.raises(ValueError, match="read-only"):
        chosen[0] = 0
    assert before == [
        (sha(x), sha(y)) for (_, x, _), y in zip(slots, waves, strict=True)
    ]
    assert not list(tmp_path.iterdir()) and capsys.readouterr() == ("", "")
    assert all(k not in encode(inventory) for k in (b"tune-", b"sentinel", b"shadow"))
    assert lab._inventory(cases, clips, extra, jobs) == inventory
    assert inventory["schedule_sha256"] == sha(
        encode([(k, arm, sha(x), x.size) for k, arm, x in jobs])
    )
    assert (
        lab._inventory(cases, clips, extra, jobs[::-1])["schedule_sha256"]
        != inventory["schedule_sha256"]
    )


@pytest.mark.parametrize(
    ("mutation", "reason"),
    [
        ("position", "ss120_position"),
        ("pcm", "ss120_position"),
        ("alias", "ss120_position"),
        ("wav", "ss120_position"),
        ("native", "ss120_position"),
        ("writable", "ss120_position"),
        ("dtype", "ss120_position"),
        ("ndim", "ss120_position"),
        ("truncated", "ss120_slots"),
        ("wrong_size", "ss120_population"),
        ("missing_second", "ss120_population"),
        ("late", "ss120_change"),
    ],
)
def test_untouched_cases_and_cropped_signals_are_bound(
    grid, tmp_path, mutation, reason, monkeypatch
):
    slots, _, waves, hits = grid
    if mutation == "position":
        slots[0], slots[1] = slots[1], slots[0]
    if mutation == "pcm":
        waves[2] = np.zeros_like(waves[2])
        waves[2].setflags(write=False)
    if mutation == "alias":
        hits[2]["id"] = hits[0]["id"]
    if mutation == "wav":
        hits[3]["sha256"] = "0" * 64
    if mutation == "native":
        slots[2][1][0] = 0
    if mutation == "writable":
        waves[8] = waves[8].copy()
    if mutation == "dtype":
        waves[8] = waves[8].astype("<f8")
        waves[8].setflags(write=False)
    if mutation == "ndim":
        waves[8] = waves[8].reshape(2, -1)
    if mutation == "truncated":
        hits.pop()
    if mutation == "wrong_size":
        monkeypatch.setattr(lab, "SIZES", (1, 2, 3, 3))
    if mutation == "missing_second":
        hits[3]["clips"].pop()
    if mutation == "late":
        stamps = iter((1, 2))
        monkeypatch.setattr(lab, "_stamps", lambda p: next(stamps))
    with pytest.raises(Invalid, match=f"^{reason}$"):
        lab.load(tmp_path)


@pytest.mark.parametrize("bad", [None, False, 0, "", {}, (), (1,), [None] * 3])
def test_only_a_bounded_list_represents_arrivals(grid, tmp_path, bad):
    _, _, _, hits = grid
    hits[0]["clips"] = bad
    with pytest.raises(Invalid, match="^ss120_arrivals$"):
        lab.load(tmp_path)


@pytest.mark.parametrize("index", [0, 1])
@pytest.mark.parametrize(
    ("change", "reason"),
    [
        (dict(start=False), "ss120_interval"),
        (dict(start=-F), "ss120_interval"),
        (dict(start=1), "ss120_interval"),
        (dict(end=58 * F - 1), "ss120_interval"),
        (dict(start=0, end=129 * F), "ss120_interval"),
        (dict(start=0, end=88 * F), "ss120_interval"),
        (dict(start=4 * F, end=4 * F), "ss120_interval"),
        (dict(start=6 * F, end=5 * F), "ss120_interval"),
        (dict(start=0, end=F), "ss120_interval"),
        (dict(rms=0.61), "vd54f_rms"),
    ],
)
def test_each_interval_must_be_backed(grid, tmp_path, index, change, reason):
    _, _, _, hits = grid
    hits[3]["clips"][index].update(change)
    with pytest.raises(Invalid, match=f"^{reason}$"):
        lab.load(tmp_path)


def test_malformed_second_clip_is_not_a_missing_delivery(grid, tmp_path):
    _, _, _, hits = grid
    del hits[3]["clips"][1]["rms"]
    with pytest.raises(Invalid, match="^ss120_clip$"):
        lab.load(tmp_path)


def test_native_bytes_need_the_case_digest_even_with_rebound_event(grid):
    slots, cases, _, _ = grid
    original = [x for _, x, _ in slots]
    baseline = [fixture.idle(c) for c in cases.values()]
    original[2][0] = 0
    baseline[2]["sha256"] = fixture._digest(original[2])
    with pytest.raises(Invalid, match="^ss120_position$"):
        lab._select(cases, slots, original, baseline, "native")


@pytest.mark.parametrize("mutation", ["cut", "tail", "wave", "score", "order"])
def test_original_is_the_same_across_methods(grid, tmp_path, monkeypatch, mutation):
    read = lab._arm

    def changed(root, arm, anchor):
        slots, events, waves, rows = read(root, arm, anchor)
        if arm == "enhance":
            if mutation == "order":
                events[0], events[1] = events[1], events[0]
            if mutation == "wave":
                events[0]["sha256"] = "a" * 64
            if mutation == "cut":
                events[2]["clips"][0]["leading_speech_cut"] = True
            if mutation == "tail":
                events[2]["clips"][0]["command_tail"] = "continued"
            if mutation == "score":
                events[7]["trace"][0][0] = 0.5
        return slots, events, waves, rows

    monkeypatch.setattr(lab, "_arm", changed)
    with pytest.raises(Invalid, match="^ss120_original$"):
        lab.load(tmp_path)


def test_plan_and_all_three_capture_and_proof_stamps(tmp_path, monkeypatch):
    root = tmp_path.resolve()
    root.chmod(0o700)
    paths = {}
    for arm in ("noisy", "clean", "enhance"):
        proof = root / f"ss114-ba1-{arm}"
        proof.mkdir(mode=0o700)
        paths[arm] = proof / "summary.json"
        lab.s.store.publish(paths[arm], b"{}\n")

    calls = []

    def snapshot(base, pin, source, folder):
        calls.append((base, pin, source, folder))
        return source.name

    monkeypatch.setattr(lab.repeat, "_snapshot", snapshot)
    before = lab._stamps(root)
    assert calls == [
        (root, lab.BASE, root / f"ss98-ba1-{arm}", root / f"ss98-ba1-{arm}-capture")
        for arm in paths
    ]
    assert before == tuple(
        (f"ss98-ba1-{arm}", lab.s.bank._snapshot(path.parent))
        for arm, path in paths.items()
    )
    paths["clean"].write_bytes(b"changed")
    after = lab._stamps(root)
    assert [left != right for left, right in zip(before, after, strict=True)] == [
        False,
        True,
        False,
    ]
    monkeypatch.setattr(lab, "PLAN", "0" * 64)
    with pytest.raises(Invalid, match="^ss120_plan$"):
        lab._stamps(root)


def test_sealed_supplement_replays_both_candidates_and_nine_controls(
    prepare, monkeypatch
):
    # Use the SS114 synthetic fixture. The adapter supplies generated PCM.
    # Read real sealed JSONL and the real two-order SS98 report twice.
    args = prepare()
    root, arm, base, _, _ = args
    monkeypatch.setattr(lab, "BASE", base)
    pin = lab.repeat.evaluate(*args)
    proof = root / f"ss114-ba1-{arm}"
    before = lab.s.bank._snapshot(proof)
    slots, events, views, rows = lab._arm(root, arm, pin)
    assert len(slots) == len(events) == len(views) == len(rows) == 1204
    assert lab.s._identity(events, rows) == 1204
    assert lab.s.bank._snapshot(proof) == before
    with pytest.raises(Invalid, match="^ac7_seal$"):
        lab._arm(root, arm, "0" * 64)
    # The upstream verifier additionally binds the other diagnostic flags.
    summary = proof / lab.s.onset.SUMMARY
    raw = summary.read_bytes()
    forged = encode(
        dict(lab.s.store.record(raw, "fixture"), independent_validation=True)
    )
    summary.write_bytes(forged)
    with pytest.raises(Invalid, match="^ss114_verify$"):
        lab._arm(root, arm, sha(forged))
    summary.write_bytes(raw)
    path = root / lab.repeat.CONTROLS["reverse"] / "guard.jsonl"
    path.write_bytes(b"other")
    with pytest.raises(Invalid, match="^ss98_capture$"):
        lab._arm(root, arm, pin)


@pytest.fixture
def summary(tmp_path, monkeypatch):
    root = tmp_path.resolve()
    root.chmod(0o700)
    arm = "noisy"
    proof = root / "ss114-ba1-noisy"
    proof.mkdir(mode=0o700)
    path = proof / "summary.json"
    pins = [sha(encode(i)) for i in range(11)]
    data = dict(
        arm=arm,
        suite="ba1",
        synthetic_only=True,
        diagnostic_only=True,
        initial_trial_eligible=False,
        production_authorized_by_report=False,
        inputs=dict(
            baseline=lab.BASE, filtered="e" * 64, streams=lab.repeat._plan(pins)
        ),
        decisions=dict(candidates=1),
        result=dict(credits=0),
        identical_wave_positions=0,
    )
    lab.s.store.publish(path, encode(data))

    def rebuild(changes):
        body = encode(data | changes)
        path.write_bytes(body)
        return lab._arm(root, arm, sha(body))

    # First pass over the sealed summary. Inject independent reconstruction
    # results below to localize mismatches *after* the producer's verifier.
    def verified(base, name, baseline, filtered, streams, *, verify):
        assert (base, name, baseline, filtered, streams) == (
            root,
            arm,
            lab.BASE,
            "e" * 64,
            pins,
        )
        assert verify == sha(path.read_bytes())

    monkeypatch.setattr(lab.repeat, "verified", verified)
    return rebuild, path


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("arm", "native"),
        ("suite", "vd86"),
        ("synthetic_only", 1),
        ("diagnostic_only", 1),
        ("initial_trial_eligible", 0),
        ("production_authorized_by_report", 0),
        ("synthetic_only", False),
        ("diagnostic_only", False),
        ("initial_trial_eligible", True),
        ("production_authorized_by_report", True),
        ("inputs", dict(baseline="b" * 64)),
    ],
)
def test_invalid_reference_fails_before_reconstruction(
    summary, field, value, monkeypatch
):
    rebuild, _ = summary
    monkeypatch.setattr(lab.repeat, "verified", pytest.fail)
    with pytest.raises(Invalid, match="^ss120_reference$"):
        rebuild({field: value})


def test_independent_rebuild_binds_counts_report_identity_and_proof(
    summary, monkeypatch
):
    rebuild, path = summary

    def adapter(root, suite, arm, base, pin):
        assert (root, suite, arm, base, pin) == (
            path.parent.parent,
            "ba1",
            "noisy",
            lab.BASE,
            "e" * 64,
        )
        return [], [], [], dict(counts=dict(candidates=1))

    def stream(folder, name, pin):
        assert folder == path.parent.parent / "ss98-ba1-noisy-capture"
        assert pin == sha(encode(lab.repeat.ORDERS.index(name)))
        return name.encode()

    def cross(suite, slots, events, waves, forward, reverse):
        assert (suite, forward, reverse) == ("ba1", b"forward", b"reverse")
        return [], dict(credits=0)

    monkeypatch.setattr(lab.s.adapter, "verified", adapter)
    monkeypatch.setattr(lab.s, "_stream", stream)
    monkeypatch.setattr(lab.s.cross, "validated", cross)
    assert rebuild({}) == ([], [], [], [])
    for change in (
        dict(result=dict(credits=1)),
        dict(decisions=dict(candidates=2)),
        dict(decisions=dict(candidates=True)),
        dict(identical_wave_positions=1),
        dict(identical_wave_positions=False),
    ):
        with pytest.raises(Invalid, match="^ss120_rebuilt$"):
            rebuild(change)

    def drift(*args):
        path.write_bytes(b"changed")
        return cross(*args)

    monkeypatch.setattr(lab.s.cross, "validated", drift)
    with pytest.raises(Invalid, match="^ss120_rebuilt$"):
        rebuild({})


def test_external_read_errors_remain_opaque(tmp_path, monkeypatch, capsys):
    def blocked(root):
        raise OSError("synthetic-sentinel")

    monkeypatch.setattr(lab, "_stamps", blocked)
    with pytest.raises(Invalid, match="^ss120_inputs$") as failure:
        lab.load(tmp_path)
    assert failure.value.__suppress_context__
    assert capsys.readouterr() == ("", "")
