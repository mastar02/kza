"""PR8-B. No audio files, model, detector or devices."""

import os
from collections import Counter
from itertools import permutations

import numpy as np
import pytest

import arrival_stress as app
import arrival_stress_probe as probe
import arrival_stress_signals as s
import sherpa_inputs
from experiment import Invalid
from verifier_io import encode, sha


def test_design_and_protocol_are_frozen_and_distinct(monkeypatch):
    scenes = s.scenes()
    assert len(set(scenes)) == 140
    assert Counter(c.family for c in scenes) == dict(
        edge=12, polarity=32, control=6, clock=90
    )
    assert [c.delays[-1] for c in scenes[:12]] == [*range(795, 806), 1280]
    assert probe.ORDERS == tuple(permutations(range(4)))
    assert all(app.exp.digest(app.exp.LAB / k) == v for k, v in app.FROZEN.items())
    monkeypatch.setattr(app.exp, "digest", lambda _: "bad")
    with pytest.raises(Invalid, match="pr8b_protocol"):
        app.plan()


@pytest.mark.parametrize("d,alias", [(802, 798), (803, 799)])
def test_real_sidelobe_closes_triangles_but_cannot_keep_its_vote(d, alias):
    scene = s.Scene("edge", (0, 64, 799, d))
    waves = s.channels(scene)
    observed = probe.evaluate(waves, 0)
    assert observed["base"] == dict(
        winner=0,
        reason="winner",
        pairs=[64, 799, alias, 735, d - 64, d - 799],
        residual=4,
    )
    assert observed["guard"] == dict(
        winner=None,
        reason="weak_pair",
        pairs=[64, 799, None, 735, d - 64, d - 799],
        residual=None,
    )
    assert observed["vetoes"][2] & probe.OUTSIDE
    reverse = tuple(reversed(waves))
    candidate, raw, codes = probe.guarded(reverse)
    assert (
        raw[2] == -alias and candidate["pairs"][2] is None and codes[2] & probe.OUTSIDE
    )


@pytest.mark.parametrize("d", [799, 800, 801])
def test_signed_edge_is_rejected_by_the_primary_before_the_veto(d):
    scene = s.Scene("edge", (0, 64, 799, d))
    assert scene.truth()["unsupported"] == (None if d == 799 else "outside")
    waves = s.channels(scene)
    row = probe.evaluate(waves, 0)
    assert row["guard"] == row["base"]
    assert row["base"]["reason"] == ("winner" if d == 799 else "weak_pair")
    for sign, channels in ((1, waves), (-1, tuple(reversed(waves)))):
        guard, raw, flags = probe.guarded(channels)
        assert guard["pairs"][2] == raw[2] == (sign * d if d == 799 else None)
        assert flags[2] == 0


@pytest.mark.parametrize("sign", [-1, 1])
def test_endpoint_and_first_exterior_peak_have_distinct_roles(sign):
    x = np.zeros(4096)
    x[0] = 0.1
    x[sign * 800] = 0.3
    assert probe.original._peak(np.r_[x[-800:], x[:801]]) is None
    # Test the veto's interval in isolation. This is not a valid primary vote.
    assert probe.veto(x, 0) == 0
    x[sign * 800] = 0
    x[sign * 801] = 0.1
    assert probe.original._peak(np.r_[x[-800:], x[:801]]) == 0
    assert probe.veto(x, 0) == probe.OUTSIDE


def test_global_rule_is_only_a_veto_and_handles_signed_bounds():
    x = np.zeros(4096)
    x[-799] = 0.1
    x[-800] = -0.1
    assert probe.veto(x, -799) == 0
    for k in (801, -801, 2048):
        x[k] = 0.1
        assert probe.veto(x, -799) == probe.OUTSIDE
        x[k] = 0
    x[100] = np.nextafter(-0.1, -1)
    assert probe.veto(x, -799) == probe.NEGATIVE
    x[1000] = 1
    assert probe.veto(x, -799) == probe.NEGATIVE | probe.OUTSIDE
    assert probe.veto(x, None) == 0


def test_all_polarities_and_presentations_including_a_perfectly_closed_false_lag():
    for i, scene in enumerate(s.scenes()[12:44]):
        row = probe.evaluate(s.channels(scene), i)
        if scene.signs in (0, 15):
            assert row["base"] == row["guard"] and row["guard"]["winner"] == 0
        else:
            assert row["guard"]["winner"] is None
        if scene.echo and scene.signs == 1:
            assert row["base"]["pairs"] == [110, 270, 430, 160, 320, 160]
            assert (row["base"]["residual"], row["base"]["winner"]) == (0, 0)
            assert row["vetoes"] == [2, 2, 2, 0, 0, 0]


def test_support_controls_and_exact_64_sample_margin():
    for scene in s.scenes()[44:50]:
        row = probe.evaluate(s.channels(scene), 0)
        assert row["guard"] == row["base"]
        assert row["guard"]["winner"] == (0 if scene.control == "margin" else None)


@pytest.mark.parametrize("ppm", [-1000, -100, 0, 100, 1000])
def test_inverse_clock_matches_scalar_interpolation_including_zero_extension(ppm):
    x = np.array([2300, -4000, 116, -2999, 2700], np.int64)
    y = s._sample(x, 500, ppm)
    assert y.dtype == np.float32
    for n in range(497, 509):
        t = (n - 500) / (1 + ppm / 1e6)
        expected = np.interp(t, np.arange(-1, 6), [0, *x, 0]) / 32768
        assert y[n] == np.float32(expected)
    assert not y[:499].any() and not y[506:].any()


def test_misaligned_clock_can_be_consistent_about_the_wrong_origin_in_every_order():
    actual = s.Scene("clock", period=113, seed=17, shift=192)
    truth = actual.truth()
    assert (truth["origin"], truth["initial"], truth["final"]) == (0, 1, 1)
    row = probe.evaluate(s.channels(actual), 1)
    assert (
        row["guard"]
        == row["base"]
        == dict(
            winner=1,
            reason="winner",
            pairs=[-80, 80, 240, 160, 320, 160],
            residual=0,
        )
    )
    group = app.score.group([dict(scene=app.asdict(actual), truth=truth, **row)])
    assert group["guard"]["origin"]["error"] == group["guard"]["initial"]["hit"] == 1
    assert group["guard"]["cost_ns"]["calls"] == 24
    for q, p, first, last in (
        (96, 1000, 0, 1),
        (112, 0, None, None),
        (128, -1000, 1, 0),
    ):
        test = s.Scene("clock", period=149, seed=29, shift=q, ppm=p)
        assert (test.arrival(0), test.arrival(s.END)) == (first, last)
        if p:
            row = probe.evaluate(s.channels(test), 1)
            assert row["guard"] == row["base"]
            assert row["guard"]["reason"] == "weak_pair"
            assert row["guard"]["pairs"] == [None, None, None, 160, 320, 160]


def test_summary_rejects_origin_errors_unsupported_votes_and_any_loss(monkeypatch):
    # A subset with every stratum. Only the first ordering is needed to test
    # accounting. The signed-edge and drift tests exercise all 24 orderings.
    monkeypatch.setattr(probe, "ORDERS", probe.ORDERS[:1])
    monkeypatch.setattr(app.score, "ORDERS", probe.ORDERS)

    def measure(scene):
        result = probe.evaluate(s.channels(scene), 0)
        return dict(scene=app.asdict(scene), truth=scene.truth(), **result)

    safe = [
        measure(s.Scene("edge", (0, 64, 799, 799))),
        *(measure(s.Scene("polarity", echo=echo)) for echo in (False, True)),
        measure(s.Scene("control", (0, 64, 272, 432), control="margin")),
        *(
            measure(s.Scene("clock", period=113, seed=17, shift=q, ppm=p))
            for q in (-64, 0)
            for p in (0, 100)
        ),
    ]
    assert app.score.summarize(safe)["reject_guard"] is False

    outside = measure(s.Scene("edge", (0, 64, 799, 802)))
    shifted = measure(s.Scene("clock", period=113, seed=17, shift=192))
    # Counterfactual controls for the scorer only. Keeping the alias avoids
    # a coverage loss, but is an unsupported vote. Both kinds of loss reject
    # via lost_votes. lost_supported is a diagnostic subset of that count.
    kept = dict(outside, guard=outside["base"], vetoes=[0] * 6)
    lost = measure(s.Scene("edge", (0, 64, 799, 798)))
    lost["guard"] = probe.original._decision([None, *lost["base"]["pairs"][1:]])
    lost["vetoes"][0] = probe.NEGATIVE
    for extra, losses, supported, errors, votes in (
        (outside, 1, 0, 0, {}),
        (kept, 0, 0, 0, {"outside": 1}),
        (lost, 1, 1, 0, {}),
        (shifted, 0, 0, 1, {}),
    ):
        result = app.score.summarize([*safe, extra])
        total = result["all"]
        assert result["reject_guard"] is True
        assert (total["lost_votes"], total["lost_supported"]) == (losses, supported)
        assert total["guard"]["origin"]["error"] == errors
        assert total["guard"]["unsupported_votes"] == votes


def test_only_first_clock_moves_and_input_shape_or_nonfinite_never_gets_a_vote():
    a, b = [
        s.channels(s.Scene("clock", period=113, seed=17, shift=q, ppm=p))
        for q, p in [(0, 0), (128, 1000)]
    ]
    assert s.hashes(a)[0] != s.hashes(b)[0] and s.hashes(a)[1:] == s.hashes(b)[1:]
    assert all(not v.flags.writeable for v in a)
    for bad in (None, a[0][::-1], a[0].astype(">f4"), np.full_like(a[0], -np.inf)):
        with pytest.raises(ValueError, match="^channels$"):
            probe.guarded((bad, *a[1:]))


def test_disagreement_before_veto_or_after_reordering_invalidates_estimate(monkeypatch):
    waves = s.channels(s.Scene("control"))
    real = probe.guarded

    def changed(inputs):
        guarded, raw, flags = real(inputs)
        if inputs[0] is waves[1]:
            flags[0] = 2
        return guarded, raw, flags

    monkeypatch.setattr(probe, "guarded", changed)
    with pytest.raises(Invalid, match="pr8b_order"):
        probe.evaluate(waves, 0)
    monkeypatch.setattr(probe.original, "estimate", lambda inputs: {})
    with pytest.raises(Invalid, match="pr8b_baseline"):
        probe.evaluate(waves, 0)


@pytest.mark.parametrize(
    ("scene", "field", "code"),
    [
        (s.Scene("control"), "winner", "pr8b_new_vote"),
        (s.Scene("control", None, control="silence"), "winner", "pr8b_new_vote"),
        (s.Scene("control"), "residual", "pr8b_sign"),
    ],
)
def test_guard_cannot_switch_the_winner_or_falsify_the_restored_decision(
    monkeypatch, scene, field, code
):
    real = probe.guarded

    def changed(inputs):
        guarded, raw, flags = real(inputs)
        guarded[field] = 1
        return guarded, raw, flags

    monkeypatch.setattr(probe, "guarded", changed)
    with pytest.raises(Invalid, match=f"^{code}$"):
        probe.evaluate(s.channels(scene), 0)


def test_short_cli_fixture_rechecks_seal_input_result_and_cost_without_retiming(
    monkeypatch, tmp_path, capsys
):
    # Generate the registered input fingerprints, then shrink both axes
    # only for the file-integrity test. Permutations are tested above.
    monkeypatch.setattr(app.exp, "source", lambda: {"git": "a" * 40})
    frozen = app.plan()
    selection = [7, 13, 29, 44, 49, 52, 53, 67, 68]
    cases = tuple(s.scenes()[i] for i in selection)
    frozen["scenes"] = [frozen["scenes"][i] for i in selection]
    frozen["orders"] = (probe.ORDERS[0], probe.ORDERS[-1])
    monkeypatch.setattr(s, "scenes", lambda: cases)
    monkeypatch.setattr(app, "plan", lambda: frozen)
    monkeypatch.setattr(probe, "ORDERS", frozen["orders"])
    monkeypatch.setattr(app.score, "ORDERS", frozen["orders"])
    out = tmp_path.resolve() / "short.json"
    assert app.run(out, preflight=True) == sha(encode(frozen)) and not out.exists()
    assert app.main([str(out)]) == 0
    raw = out.read_bytes()
    pin = sha(raw)
    assert capsys.readouterr() == (
        pin + "\n",
        "PR8B_PLAN " + sha(encode(frozen)) + "\n",
    )
    assert out.stat().st_mode & 0o777 == 0o600
    assert not app.parse(raw)["production_authorized_by_report"]
    monkeypatch.setattr(probe, "perf_counter_ns", lambda: pytest.fail("retimed"))
    assert app.main([str(out), "--verify", pin]) == 0
    assert capsys.readouterr() == (pin + "\n", "")
    with pytest.raises(Invalid, match="^pr8b_seal$"):
        app.run(out, verify="0" * 64)
    with pytest.raises(Invalid, match="^pr8b_location$"):
        app.run(out)
    for attack in (
        "identity",
        "result",
        "cost",
        "timing_count",
        "summary",
        "extra",
        "duplicate",
    ):
        doc = app.parse(raw)
        row = doc["rows"][0]
        if attack == "identity":
            row["sha256"][0] = "1" * 64
        elif attack == "result":
            row["guard"]["winner"] = False
        elif attack == "cost":
            row["elapsed_ns"]["base"][0] = True
        elif attack == "timing_count":
            row["elapsed_ns"]["guard"].pop()
        elif attack == "summary":
            doc["summary"]["all"]["guard"]["cost_ns"]["total"] += 1
        elif attack == "duplicate":
            doc["rows"][1] = row
        else:
            row["text"] = "synthetic"
        changed = encode(doc)
        out.write_bytes(changed)
        code = "pr8b_cost" if attack in ("cost", "timing_count") else "pr8b_replay"
        with pytest.raises(Invalid, match=f"^{code}$"):
            app.run(out, verify=sha(changed))


@pytest.fixture
def target(tmp_path, monkeypatch):
    monkeypatch.setattr(app, "plan", lambda: {"scenes": []})
    return tmp_path.resolve() / "canary-private.json"


@pytest.mark.parametrize("args", [[], ["--preflight"], ["--verify", "0" * 64]])
def test_git_boundary_precedes_any_leaf_existence_probe(
    target, monkeypatch, capsys, args
):
    repo = target.parent / "synthetic"
    repo.mkdir()
    (repo / ".git").mkdir()
    (repo / "existing.json").write_bytes(b"{}")
    (repo / "link.json").symlink_to(target)
    monkeypatch.setattr(app.os.path, "lexists", lambda _: pytest.fail("leaf probed"))
    for name in ("existing.json", "missing.json", "link.json"):
        assert app.main([str(repo / name), *args]) == 1
        assert capsys.readouterr() == ("", "PR8B path_inside_git\n")


@pytest.mark.parametrize("options", [{}, {"preflight": True}, {"verify": "0" * 64}])
def test_aliases_and_embedded_nul_are_invalid_locations_in_every_mode(target, options):
    alias = target.parent / "alias"
    alias.symlink_to(target.parent, target_is_directory=True)
    folder = target.parent / "subdir"
    folder.mkdir()
    for directory in (
        alias,
        folder / "..",
        target.parent / "a\x00b",
    ):
        with pytest.raises(Invalid, match="^pr8b_location$"):
            app.run(directory / target.name, **options)


def test_verify_needs_one_regular_private_file_and_an_exact_pin(target):
    def reject(pin, code="pr8b_seal"):
        with pytest.raises(Invalid, match=f"^{code}$"):
            app.run(target, verify=pin)

    pin = sha(b"{}")
    reject(pin)  # missing
    target.mkdir()
    target.chmod(0o600)
    try:
        reject(pin)
    finally:
        target.chmod(0o700)
        target.rmdir()
    os.mkfifo(target, 0o600)
    reject(pin)
    target.unlink()
    target.write_bytes(b"{}")
    target.chmod(0o640)
    reject(pin)
    target.chmod(0o600)
    for malformed in (True, 1, pin.encode(), pin.upper(), pin[:-1], pin + "\n"):
        reject(malformed)
    reject(pin, "pr8b_plan")  # Same bytes now pass the seal, but lack a plan.
    alias = target.with_name("alias.json")
    alias.hardlink_to(target)
    reject(pin)
    target.unlink()
    target.symlink_to(alias)
    reject(pin)


@pytest.mark.parametrize(
    "raw", [b"null", b"[]", b'{"rows":', b'{"a":1,"a":2}', b'{"a":1e999}', b"\xff"]
)
def test_malformed_json_with_a_matching_seal_is_rejected(target, raw):
    target.write_bytes(raw)
    target.chmod(0o600)
    with pytest.raises(Invalid, match="^pr8b_json$"):
        app.run(target, verify=sha(raw))


@pytest.mark.parametrize(
    ("patch", "code"),
    [
        (None, "pr8b_plan"),
        ({"plan_sha256": 1, "rows": [{}]}, "pr8b_plan"),
        ({"plan_sha256": "0" * 64, "rows": [{}]}, "pr8b_plan"),
        ({}, "pr8b_plan"),
        ({"rows": None}, "pr8b_plan"),
        ({"rows": []}, "pr8b_inventory"),
        ({"rows": [{}, {}]}, "pr8b_inventory"),
        ({"rows": [None]}, "pr8b_inventory"),
        ({"rows": [{}]}, "pr8b_inventory"),
        ({"rows": [{"elapsed_ns": False}]}, "pr8b_cost"),
    ],
)
def test_missing_or_malformed_inventory_is_rejected_before_replay(
    target, monkeypatch, patch, code
):
    scene = s.Scene("control")
    monkeypatch.setattr(s, "scenes", lambda: (scene,))
    monkeypatch.setattr(
        app, "plan", lambda: {"scenes": [{"sha256": s.hashes(s.channels(scene))}]}
    )
    monkeypatch.setattr(
        probe, "evaluate", lambda *args, **kwargs: pytest.fail("replayed")
    )
    doc = (
        {"rows": [{}]}
        if patch is None
        else {"plan_sha256": sha(encode(app.plan())), **patch}
    )
    raw = encode(doc)
    target.write_bytes(raw)
    target.chmod(0o600)
    with pytest.raises(Invalid, match=f"^{code}$"):
        app.run(target, verify=sha(raw))


@pytest.mark.parametrize("phase", ["open", "replay"])
@pytest.mark.parametrize("change", ["inode", "permissions", "link"])
def test_no_replacement_or_private_mode_change_even_with_identical_contents(
    target, monkeypatch, phase, change
):
    doc = dict(plan_sha256=sha(encode(app.plan())), rows=[])
    raw = encode(doc)
    other = target.with_name("swap.json")
    target.write_bytes(raw)
    target.chmod(0o600)
    real_read = app._Files.read
    changed = False
    if change != "inode":
        # Simulate metadata changes within one ctime tick. Permissions and
        # link count must be enforced even when the stamp cannot distinguish them.
        stamp = sherpa_inputs._stamp
        monkeypatch.setattr(sherpa_inputs, "_stamp", lambda st: stamp(st)[:-1])

    def mutate():
        nonlocal changed
        if change == "inode":
            other.write_bytes(raw)
            other.chmod(0o600)
            other.replace(target)
        elif change == "permissions":
            target.chmod(0o644)
        else:
            other.hardlink_to(target)
        changed = True

    def read(self, path, pin):
        if phase == "open" and not changed:
            mutate()
        return real_read(self, path, pin)

    def replay(*args):
        if phase == "replay":
            mutate()
        return doc

    monkeypatch.setattr(app._Files, "read", read)
    monkeypatch.setattr(app, "report", replay)
    with pytest.raises(Invalid, match="^pr8b_seal$"):
        app.run(target, verify=sha(raw))
    assert changed


def test_changed_plan_never_publishes_and_modes_are_exclusive(target, monkeypatch):
    for opts in (
        dict(preflight=True, verify="0" * 64),
        dict(preflight=1),
        dict(preflight=None),
    ):
        with pytest.raises(Invalid, match="^pr8b_mode$"):
            app.run(target, **opts)
    plans = iter(({"scenes": []}, {"scenes": [{}]}))
    monkeypatch.setattr(app, "plan", lambda: next(plans))
    monkeypatch.setattr(app, "report", lambda bound: {})
    with pytest.raises(Invalid, match="^pr8b_changed$"):
        app.run(target)
    assert not target.exists()


def test_changed_plan_also_fails_after_an_exact_replay(target, monkeypatch):
    first = app.plan()
    doc = dict(plan_sha256=sha(encode(first)), rows=[])
    raw = encode(doc)
    target.write_bytes(raw)
    target.chmod(0o600)
    plans = iter((first, {"scenes": [{}]}))
    monkeypatch.setattr(app, "plan", lambda: next(plans))
    monkeypatch.setattr(app, "report", lambda *args: doc)
    with pytest.raises(Invalid, match="^pr8b_changed$"):
        app.run(target, verify=sha(raw))


@pytest.mark.parametrize("code", ["dirty_checkout", "unknown_checkout"])
def test_checkout_error_during_replay_is_not_a_seal_failure(
    target, monkeypatch, capsys, code
):
    raw = encode({})
    target.write_bytes(raw)
    target.chmod(0o600)

    def checkout_failure():
        raise Invalid(code)

    monkeypatch.setattr(app, "plan", checkout_failure)
    assert app.main([str(target), "--verify", sha(raw)]) == 1
    assert capsys.readouterr() == ("", f"PR8B {code}\n")


def test_cli_shows_only_digests_or_closed_reason_codes(target, monkeypatch, capsys):
    path = str(target)
    assert app.main([path, "--preflight"]) == 0
    assert capsys.readouterr() == (sha(encode(app.plan())) + "\n", "")
    assert app.main([path, "--verify", "0" * 64]) == 1
    assert capsys.readouterr() == ("", "PR8B pr8b_seal\n")
    target.write_bytes(b'{"canary-private":')
    target.chmod(0o600)
    assert app.main([path, "--verify", sha(target.read_bytes())]) == 1
    assert capsys.readouterr() == ("", "PR8B pr8b_json\n")
    monkeypatch.setattr(app.sys, "argv", [path])
    for args in (
        [],
        [path, "--canary-private"],
        [path, "--preflight", "--verify", path],
    ):
        with pytest.raises(SystemExit) as exit_code:
            app.main(args)
        assert exit_code.value.code == 2
        output = capsys.readouterr()
        assert not output.out and output.err and "canary-private" not in output.err
    with pytest.raises(SystemExit) as exit_code:
        app.main([path, "--help"])
    assert exit_code.value.code == 0
    output = capsys.readouterr()
    assert (
        not output.err
        and "--verify" in output.out
        and "canary-private" not in output.out
    )

    for error in (
        Invalid("pr8b_plan " + path),
        Invalid("pr8b_cost", path),
        OSError(path),
    ):

        def fail(**kwargs):
            raise error

        monkeypatch.setattr(app, "run", fail)
        assert app.main([path]) == 1
        assert capsys.readouterr() == ("", "PR8B invalid\n")
