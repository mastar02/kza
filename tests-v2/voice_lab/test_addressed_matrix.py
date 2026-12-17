"""BA15-M. Real bindings and private files, synthetic inputs, no Cargo or audio."""

from copy import deepcopy
import json
from types import SimpleNamespace

import pytest

import addressed_matrix as lab
from experiment import Invalid
from hybrid_run import encode, sha
from test_addressed_effects import _batch


@pytest.fixture(scope="module")
def example():
    # Current has one full off, both candidates add another formula.
    def plan(arm, c):
        if (
            not c["voice_index"]
            and c["profile"] == "near"
            and (c["item"] == 0 or c["item"] == 1 and arm != "current")
        ):
            return dict(secondary=bool(c["item"]))

    return _batch(plan)


@pytest.fixture
def house(monkeypatch, tmp_path, example):
    root = tmp_path.resolve() / "lab"
    root.mkdir(mode=0o700)
    state = SimpleNamespace(
        root=root,
        brain=root / "checkout",
        version="50",
        batch=tuple(example[k] for k in ("cases", "events", "reads")),
        source=dict(checked=True, pins={"manifest": "a" * 64}),
        prior=["capture_veto"],
        calls=[],
        checked=[],
        real_score=lab.effects.summarize,
    )

    def check(path, commit):
        assert path == state.brain and commit == lab.base.BRAIN[state.version]
        state.checked.append(commit)

    def trial(brain, src, dest, initial, mode):
        assert brain == state.brain
        label, _, _, arm = dest.stem.split("-")
        assert dest.name == f"{label}-{initial}-{mode}-{arm}.jsonl"
        assert src.name == f"input-{arm}.jsonl"
        assert not dest.exists() and dest.parent == src.parent
        assert src.read_bytes() == lab.base._content(example["reads"][arm])
        state.calls.append(dest.name)
        rows = deepcopy(example["receipts"][arm])
        light, cosmos = initial.split("_")
        for row in rows:
            row["suggestion"] = lab.base.proof.MODES[mode]
            row["observation_ms"] = 20 if label == "forward" else 25
            row["reply"] = "synthetic-canary"
            before = row["transition"]["before"]
            before.update(light_on=light == "on", cosmos=cosmos == "on")
            row["transition"]["after"] = dict(before, light_on=False)
        state.mutate(label, initial, mode, arm, rows)
        lab.publish(dest, lab.base._content(rows))

    def run(*, verify=None):
        return lab.run(
            root,
            state.version,
            state.batch,
            state.source,
            state.prior,
            **({"brain": state.brain} if verify is None else {"verify": verify}),
        )

    state.mutate = lambda *args: None
    state.run = run
    state.index = root / "ba15-house-50" / "index.json"
    monkeypatch.setattr(lab.base, "_brain", check)
    monkeypatch.setattr(lab.executor, "trial", trial)
    # Publication and tamper tests exercise real addressed_consistency for
    # each file. Only the full-grid effects calculation is shortened there.
    monkeypatch.setattr(lab.effects, "summarize", _score)
    return state


def _score(cases, events, reads, rows, *, initial, profile):
    assert all(len(rows[arm]) == len(reads[arm]) for arm in lab.ARMS)
    return dict(
        schema="nexa-synthetic-addressed-effects-v1",
        initial=initial,
        profile=profile,
        waves=len(cases),
        synthetic_only=True,
        independent_validation=False,
        production_authorized_by_report=False,
        physical_actions_measured=False,
        internal_checks_measured=False,
        arms={
            a: {
                g: dict(n=n, first_full_hit=len(rows[a]))
                for g, n in (("requests", 192), ("local_off", 64))
            }
            for a in lab.ARMS
        },
        paired={a + "_vs_current": dict(blocked_by=[]) for a in lab.CANDIDATES},
    )


def test_exact_mirror_and_full_primary_house_replay_without_redispatch(
    house, monkeypatch, capsys
):
    def score(*args, initial, profile):
        evaluator = (
            house.real_score if (initial, profile) == ("on_off", "silent") else _score
        )
        return evaluator(*args, initial=initial, profile=profile)

    monkeypatch.setattr(lab.effects, "summarize", score)
    pin = house.run()
    raw = house.index.read_bytes()
    assert sha(raw) == pin and len(raw) < 16 << 20
    assert all(
        s not in raw
        for s in (b"synthetic-canary", b"blind-", b"Nexa", b"light.fixture")
    )
    index = json.loads(raw)
    assert index["source"] == house.source and index["brain"] == lab.base.BRAIN["50"]
    assert index["suite"] == "ba15" and index["version"] == "50"
    assert index["synthetic_only"] and not index["physical_actions_measured"]
    assert (
        not index["production_authorized_by_report"]
        and not index["independent_validation"]
    )
    assert index["blockers"] == index["prior_blockers"] == house.prior
    before = [
        (i, m, a)
        for i in ("off_off", "off_on", "on_off", "on_on")
        for m in ("silent", "turn_on", "turn_off")
        for a in ("current", "observe", "veto")
    ]
    before.sort(key=lambda k: k[:2] != ("on_off", "silent"))
    expected = [f"forward-{i}-{m}-{a}.jsonl" for i, m, a in before] + [
        f"reverse-{i}-{m}-{a}.jsonl" for i, m, a in reversed(before)
    ]
    assert index["schedule"] == house.calls == expected
    assert len(set(house.calls)) == 72 and len(house.checked) >= 73
    files = index["input_sha256"] | index["output_sha256"]
    assert set(files) | {"index.json"} == {p.name for p in house.index.parent.iterdir()}
    assert len(files) == 75
    for name, seal in files.items():
        assert sha(lab.stage.locked(house.index.parent / name)) == seal
    outcome = index["outcome"]
    assert outcome["blocked_by_candidate"] == {"observe": [], "veto": []}
    assert outcome["blocked_by"] == [] and outcome["divergent"] == 0
    assert outcome["reverse_null_means_identical"]
    measurements = outcome["measurements"]
    assert all(measurements[i][m]["reverse"] is None for i, m, _ in before)
    main = measurements["on_off"]["silent"]["forward"]
    assert main["arms"]["veto"]["local_off"]["first_full_hit"] == 2
    assert main["paired"]["observe_vs_current"]["added"]["local_off"]["n"] == 1
    clocks = outcome["repeated"]["on_off"]["silent"]["observe"]
    assert clocks["n"] == 2 and clocks["forward"]["observation_ms"]["p99"] == 20
    assert clocks["reverse"]["observation_ms"]["p99"] == 25
    checks = len(house.checked)
    assert house.run(verify=pin) == pin and house.calls == expected
    assert len(house.checked) == checks and not capsys.readouterr().out
    with pytest.raises(Invalid, match="^ba15m_existing$"):
        house.run()
    assert house.calls == expected


def test_both_directions_and_noncentral_conditions_contribute_independent_vetoes(
    house, monkeypatch
):
    def change(label, initial, mode, arm, rows):
        if (initial, mode) != ("off_on", "turn_off"):
            return
        if label == "reverse" and arm == "observe":
            rows[-1]["transition"]["after"]["cosmos"] = False
        if label == "forward" and arm == "veto":
            rows[-1].update(reads_used=0, reads_requested=0)

    def score(*args, initial, profile):
        evaluator = (
            house.real_score if (initial, profile) == ("off_on", "turn_off") else _score
        )
        return evaluator(*args, initial=initial, profile=profile)

    house.version = "49"
    house.mutate = change
    monkeypatch.setattr(lab.effects, "summarize", score)
    pin = house.run()
    path = house.root / "ba15-house-49" / "index.json"
    report = json.loads(path.read_bytes())
    assert report["brain"] == lab.base.BRAIN["49"] and sha(path.read_bytes()) == pin
    outcome = report["outcome"]
    assert outcome["divergent"] == 2
    pair = outcome["measurements"]["off_on"]["turn_off"]
    assert pair["forward"]["arms"]["veto"]["local_off"]["first_full_hit"] == 1
    assert pair["reverse"]["arms"]["observe"]["local_off"]["first_full_hit"] == 1
    obs, veto = (set(outcome["blocked_by_candidate"][a]) for a in lab.CANDIDATES)
    assert {
        "repeat_receipt",
        "repeat_score",
        "no_full_gain_requests",
        "no_full_gain_local_off",
    } <= obs & veto
    assert "risk_unread_admission" in veto - obs
    assert "risk_confirmed_mismatch" in obs - veto
    assert sorted(obs | veto) == outcome["blocked_by"]
    assert report["blockers"] == sorted(obs | veto | set(house.prior))


def test_equal_totals_do_not_hide_receipt_drift_or_charge_the_other_candidate(house):
    def change(label, initial, mode, arm, rows):
        if label == "reverse" and (initial, mode, arm) == (
            "on_on",
            "silent",
            "observe",
        ):
            rows[-1]["reply"] = "different synthetic canary"

    house.mutate = change
    house.run()
    outcome = json.loads(house.index.read_bytes())["outcome"]
    assert outcome["divergent"] == 1
    assert outcome["blocked_by_candidate"] == {
        "veto": [],
        "observe": ["repeat_receipt"],
    }
    both = outcome["measurements"]["on_on"]["silent"]
    assert both["forward"] == both["reverse"]


def test_current_drift_blocks_both_comparisons(house):
    def change(label, initial, mode, arm, rows):
        if label == "reverse" and (initial, mode, arm) == (
            "on_off",
            "silent",
            "current",
        ):
            rows[0]["reason"] = "changed"

    house.mutate = change
    house.run()
    outcome = json.loads(house.index.read_bytes())["outcome"]
    assert outcome["divergent"] == 1
    assert outcome["blocked_by_candidate"] == {
        a: ["repeat_receipt"] for a in lab.CANDIDATES
    }


def test_replay_requires_exact_provenance_and_all_seals_even_after_resigning(
    house, monkeypatch
):
    pin = house.run()
    original = house.index.read_bytes()

    def forbidden(*args):
        pytest.fail("verification cannot consult a checkout or dispatch")

    monkeypatch.setattr(lab.base, "_brain", forbidden)
    monkeypatch.setattr(lab.executor, "trial", forbidden)
    with pytest.raises(Invalid, match="^ac7_seal$"):
        house.run(verify="f" * 64)
    for fault, reason in [
        ("source", "ba15m_provenance"),
        ("prior", "ba15m_provenance"),
        ("brain", "ba15m_replay"),
        ("digest", "ba15m_files"),
        ("missing", "ba15m_files"),
        ("veto", "ba15m_replay"),
        ("schedule", "ba15m_replay"),
    ]:
        index = json.loads(original)
        name = index["schedule"][4]
        match fault:
            case "source":
                index["source"]["checked"] = 1
            case "prior":
                index["prior_blockers"] = []
            case "brain":
                index["brain"] = lab.base.BRAIN["49"]
            case "digest":
                index["output_sha256"][name] = None
            case "missing":
                del index["output_sha256"][name]
            case "veto":
                index["blockers"] = []
            case "schedule":
                index["schedule"].reverse()
            case _:
                raise AssertionError
        forged = encode(index)
        house.index.write_bytes(forged)
        with pytest.raises(Invalid, match=f"^{reason}$"):
            house.run(verify=sha(forged))
    house.index.write_bytes(original)
    assert house.run(verify=pin) == pin and len(house.calls) == 72


def test_replay_checks_input_receipt_extra_file_and_hardlink_without_dispatch(house):
    pin = house.run()
    folder = house.index.parent
    column = folder / "input-veto.jsonl"
    output = folder / "reverse-on_on-turn_on-current.jsonl"
    for path, reason in ((column, "ba15m_column"), (output, "ac7_seal")):
        data = path.read_bytes()
        path.write_bytes(b"{}\n")
        with pytest.raises(Invalid, match=f"^{reason}$"):
            house.run(verify=pin)
        path.write_bytes(data)
    unknown = folder / "unused"
    unknown.touch()
    with pytest.raises(Invalid, match="^ba15m_files$"):
        house.run(verify=pin)
    unknown.unlink()
    (house.root / "extra").hardlink_to(column)
    with pytest.raises(Invalid, match="^ac7_private$"):
        house.run(verify=pin)
    assert len(house.calls) == 72


@pytest.mark.parametrize(
    "fault,reason",
    [
        ("late_failure", "fake_timeout"),
        ("edited_after_scoring", "ac7_seal"),
        ("clock", "addressed_receipt"),
        ("change_column", "ba15m_changed"),
        ("change_source", "ba15m_changed"),
        ("oversize", "ba15m_size"),
        ("scope", "ba15m_scope"),
        ("bad_gain", "ba15m_progress"),
        ("foreign", "ba15m_files"),
    ],
)
def test_invalid_outputs_never_publish_a_directory(house, monkeypatch, fault, reason):
    trial = lab.executor.trial

    def invoke(brain, src, dest, initial, mode):
        trial(brain, src, dest, initial, mode)
        if len(house.calls) == 72:
            if fault == "late_failure":
                raise Invalid("fake_timeout")
            if fault == "change_column":
                src.write_bytes(b"bad")
            if fault == "change_source":
                house.source["checked"] = 1
            if fault == "foreign":
                (src.parent / "extra").touch()

    def change(*args):
        # Valid under old BA14. BA15 requires five seconds of actual grace.
        if fault == "clock":
            args[-1][0].update(playback="timeout")

    def score(*args, **kwargs):
        table = _score(*args, **kwargs)
        if fault == "edited_after_scoring" and kwargs["initial"] == "on_on":
            folder = next(house.root.iterdir())
            (folder / house.calls[0]).write_bytes(b"changed")
        if fault == "scope":
            table["production_authorized_by_report"] = True
        if fault == "bad_gain":
            table["arms"]["veto"]["local_off"]["first_full_hit"] = 1
        return table

    if fault == "oversize":
        monkeypatch.setattr(lab.stage, "LIMIT", 8192)
    house.mutate = change
    monkeypatch.setattr(lab.executor, "trial", invoke)
    monkeypatch.setattr(lab.effects, "summarize", score)
    with pytest.raises(Invalid, match=f"^{reason}$"):
        house.run()
    assert len(house.calls) == (1 if fault == "clock" else 72)
    assert list(house.root.iterdir()) == []


def test_entries_are_validated_before_dispatch(house):
    cases, events, reads = house.batch
    key = reads["veto"][-1]["id"]
    duplicate = events["veto"][key]
    bad_events = events | {
        "veto": events["veto"] | {key: duplicate | {"clips": duplicate["clips"] * 2}}
    }
    with pytest.raises(Invalid, match="^ba15m_stream$"):
        lab.run(
            house.root,
            "50",
            (cases, bad_events, reads),
            house.source,
            house.prior,
            brain=house.brain,
        )
    bad_reads = deepcopy(reads)
    bad_reads["veto"][-1]["shadow_ms"] += 1
    with pytest.raises(Invalid, match="^ba15m_column_clock$"):
        lab.run(
            house.root,
            "50",
            (cases, events, bad_reads),
            house.source,
            house.prior,
            brain=house.brain,
        )
    assert not house.calls and not list(house.root.iterdir())


def test_rejects_noncanonical_campaign_or_mode_without_checkout(house):
    for prior in (
        ["a", "a"],
        ["b", "a"],
        ["bad value"],
        [True],
        ["CAPTURE"],
        "not_a_list",
    ):
        with pytest.raises(Invalid, match="^ba15m_source$"):
            lab.run(
                house.root, "50", house.batch, house.source, prior, brain=house.brain
            )
    for version, options in [
        ("48", dict(brain=house.brain)),
        (49, dict(brain=house.brain)),
        ("50", {}),
        ("50", dict(brain=house.brain, verify="a" * 64)),
        ("50", dict(verify="A" * 64)),
        ("50", dict(verify="0" * 64 + "\n")),
    ]:
        with pytest.raises(Invalid, match="^ba15m_(mode|seal)$"):
            lab.run(
                house.root, version, house.batch, house.source, house.prior, **options
            )
    assert not house.calls and not house.checked


def test_inconsistent_score_on_unchanged_receipts_preserves_both_passes(
    house, monkeypatch
):
    scored = 0

    def score(*args, **kwargs):
        nonlocal scored
        table = _score(*args, **kwargs)
        scored += 1
        if scored == 2:
            table["arms"]["current"]["requests"]["admitted"] = 1
        return table

    monkeypatch.setattr(lab.effects, "summarize", score)
    house.run()
    outcome = json.loads(house.index.read_bytes())["outcome"]
    assert scored == 24 and outcome["divergent"] == 0
    assert outcome["blocked_by_candidate"] == {
        a: ["repeat_score"] for a in lab.CANDIDATES
    }
    pair = outcome["measurements"]["on_off"]["silent"]
    assert pair["reverse"] is not None and pair["reverse"] != pair["forward"]
