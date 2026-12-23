"""WLA7-A. Sealed, fabricated data only; no inference or router process."""

from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest

from experiment import Invalid
from hybrid_run import encode, sha
from p12_increment import pass_once
import test_alternate_inputs as vd
from test_alternate_phonetic import NO, YES
import test_delivery_reach_inputs as ba
import whisper_guard_audio as g

bank = ba.bank
sealed = ba.sealed
synthetic = vd.bank
ft = g.ft77


def _current(helper, audio=None):
    if audio is None:
        audio = g.FROZEN
    return dict(git="b" * 40, dirty=False, runners={g.SUPPORT: helper, g.AUDIO: audio})


@pytest.mark.parametrize(
    "helper,audio,basis",
    [
        (g.ORIGINAL, g.FROZEN, g.reach.BASIS),
        (g.WIRE, g.FROZEN, g.WIRE_BASIS),
        (g.TIMED, g.FROZEN, g.TIMED_BASIS),
        (g.TIMED, g.TEMPORAL, g.TEMPORAL_BASIS),
    ],
)
def test_candidate_and_historical_bind_exactly_the_same_ft67_files(
    monkeypatch, helper, audio, basis
):
    runners = {
        p.relative_to(g.exp.ROOT).as_posix(): g.exp.digest(p) for p in g.exp.RUNNERS
    }
    assert (runners[g.SUPPORT], runners[g.AUDIO]) == (g.TIMED, g.TEMPORAL)
    current = dict(
        _current(helper), runners={**runners, g.SUPPORT: helper, g.AUDIO: audio}
    )
    before = deepcopy(current)
    monkeypatch.setattr(g.exp, "source", lambda: current)
    monkeypatch.setattr(g.ipa.ipa, "checked_models", lambda _: {})
    _, plan = g.ipa._source(None)
    assert g._basis(plan) == basis
    original = g._origin(current, g.reach.PRODUCER)
    assert original["runners"][g.SUPPORT] == g.ORIGINAL
    assert original["runners"][g.AUDIO] == g.FROZEN
    assert g._basis(dict(plan, source=original)) == g.reach.BASIS
    assert current == before
    if helper == g.ORIGINAL:
        return  # The unchanged FT75 loader checks the historical basis itself.
    # Rotating known seals between different runner pairs must fail.
    with (
        patch.multiple(
            g,
            WIRE_BASIS=g.TIMED_BASIS,
            TIMED_BASIS=g.TEMPORAL_BASIS,
            TEMPORAL_BASIS=g.WIRE_BASIS,
        ),
        pytest.raises(Invalid, match="wla7a_basis"),
    ):
        g._ba1(None, current)
    current["runners"]["new"] = "0" * 64
    with pytest.raises(Invalid, match="wla7a_basis"):
        g._ba1(None, current)


def test_both_helpers_preserve_every_ft75_vote_and_asr_direction(
    bank, panel, monkeypatch
):
    # Reuse FT73's two sealed IPA files and six synthetic FT57-BR schedules.
    previous = g.exp.source()
    monkeypatch.setattr(g, "IPA", bank.pin)
    monkeypatch.setattr(g, "BA_READERS", bank.pins)
    monkeypatch.setattr(g, "SUPPORT", "trial")
    monkeypatch.setattr(g, "AUDIO", "audio")
    monkeypatch.setattr(g, "FROZEN", previous["runners"]["audio"])
    monkeypatch.setattr(g, "ORIGINAL", previous["runners"]["trial"])
    data, plan, runs, totals = panel
    plan = dict(plan, source=dict(previous, git=g.PRODUCER))
    monkeypatch.setattr(g, "PLAN", sha(encode(plan)))
    monkeypatch.setattr(ft.inputs, "load", lambda *_: data)
    pin = _store(SimpleNamespace(root=bank.root, plan=plan, runs=runs, totals=totals))
    old = g.load(bank.root, pin)
    assert old["ba1"][-1]["q17"][0] != old["ba1"][-1]["q17"][1]
    for helper, audio, seal in (
        (g.WIRE, g.FROZEN, "WIRE_BASIS"),
        (g.TIMED, g.FROZEN, "TIMED_BASIS"),
        (g.TIMED, g.TEMPORAL, "TEMPORAL_BASIS"),
    ):
        current = _current(helper, audio)
        with monkeypatch.context() as bind:
            bind.setattr(g.exp, "source", lambda: deepcopy(current))
            bind.setattr(g, seal, g._basis(g.ipa._source(bank.root)[1]))
            with patch.object(g.ipa, "_restore", wraps=g.ipa._restore) as read:
                result = g.load(bank.root, pin)
            assert [c.args[1] for c in read.call_args_list] == [bank.pin, bank.pin, pin]
            assert result == old
            assert len(result["ba1"][0]) == 1204 and len(result["vd54"][0]) == 240
            bind.setattr(g.reach, "BASIS", "0" * 64)
            with pytest.raises(Invalid, match="wla7a_basis"):
                g._ba1(bank.root, current)


@pytest.fixture(scope="module")
def panel(synthetic):
    slots = synthetic.data[0].slots
    geometry = ft.inputs._geometry(synthetic.data, synthetic.scores)
    pcm, layout = geometry[:2]
    readings = {}
    for name in g.NAMES:
        rows = g.stage.record(synthetic.files[name]["passes.json"], "fixture")["passes"]
        readings[name] = tuple(
            {r["key"]: r["read"] for r in seq} for seq in (rows[0], reversed(rows[1]))
        )
    data = (slots, *geometry, readings)
    with patch.object(ft.inputs, "load", return_value=data):
        _, samples, inventory = ft._inventory(None, g.VD_READERS)

    def engine(_, threads, out):
        out["runtime"] = dict(provider="CPUExecutionProvider", threads=threads)
        return lambda raw: NO if reverse else YES

    runs = []
    with patch.object(g.ipa.phonetic.ipa, "Engine", engine):
        for reverse in (False, True):
            runs.append(pass_once(samples, None, reverse))
    tape = ft.evidence.tape(pcm, layout, runs)
    assert tape["80"]["l6k4"] == (True, False)
    groups = {"all": {"scheduled": 240, "available": 236}}
    table = dict(
        schema="nexa-synthetic-ft77-v1",
        synthetic_only=True,
        production_authorized_by_report=False,
        physical_actions_measured=False,
        independent_validation=False,
        repeats_are_independent=False,
        wake_pulses_measured=False,
        profile="pause",
        scheduled_per_synthesis=240,
        route_count=2,
        groups=groups,
        synthesis_digests=dict.fromkeys(("forward", "reverse"), sha(encode(groups))),
        ballots=sha(encode(list(tape.items()))),
    )
    totals = {k: dict(table, routes=sha(k.encode())) for k in ("ft75", "ft77")}
    # Exercise FT77's real plan constructor. Only executable, model and Git
    # lookups are replaced; no executable or external asset is opened.
    source = dict(_current(g.ORIGINAL), git=g.PRODUCER)
    with (
        patch.object(ft.router, "_target", return_value=(g.PRODUCER, (1,))),
        patch.object(g.exp, "source", return_value=source),
        patch.object(g.ipa.ipa, "checked_models", return_value={}),
    ):
        plan = ft._source(None, Path("unused"), ft.CURRENT, g.VD_READERS)[2]
    return data, dict(plan, inventory=inventory), runs, totals


@pytest.fixture
def lab(panel, tmp_path, monkeypatch):
    root = tmp_path.resolve()
    root.chmod(0o700)
    data, plan, runs, totals = panel
    fake = Mock(return_value=data)
    monkeypatch.setattr(ft.inputs, "load", fake)
    monkeypatch.setattr(g.exp, "source", lambda: _current(g.ORIGINAL))
    monkeypatch.setattr(g, "PLAN", sha(encode(plan)))
    monkeypatch.setattr(ft.router, "inspect", ba._offline)
    monkeypatch.setattr(g.ipa.phonetic.ipa, "Engine", ba._offline)
    monkeypatch.setattr(g.ipa.ipa, "checked_models", ba._offline)
    cases = {str(i): dict(id=str(i)) for i in range(1204)}
    empty = {p: [[] for _ in cases] for p in ("short", "pause")}
    clocks = {p: [None] * len(cases) for p in empty}
    ba1 = cases, {}, dict.fromkeys(cases), empty, clocks, clocks, data[-1]
    ft75 = Mock(return_value=ba1)
    monkeypatch.setattr(g.causal, "load", ft75)
    return SimpleNamespace(
        root=root,
        data=data,
        vd=fake,
        ba=ft75,
        plan=deepcopy(plan),
        runs=deepcopy(runs),
        totals=deepcopy(totals),
    )


def _store(lab):
    files = g.ipa._files(lab.plan, lab.runs, 42, lab.totals)
    g.stage.store_new(lab.root, lab.root / ft.FOLDER, files)
    return sha(files[g.ipa.INDEX])


def test_two_panels_without_labels_or_permissions_as_gate(lab, capsys):
    pin = _store(lab)
    result = g.load(lab.root, pin)
    assert capsys.readouterr() == ("", "")
    assert list(result) == ["ba1", "vd54"]
    lab.ba.assert_called_once_with(lab.root, g.IPA, g.BA_READERS)
    lab.vd.assert_called_once_with(lab.root, g.VD_READERS)
    cases, _, *rest = lab.ba.return_value
    assert result["ba1"] == (list(cases.values()), *rest)
    rows, tape, views, clock, tails, readings = result["vd54"]
    assert len(rows) == 240 and list(tape) == list(map(str, range(240)))
    assert list(views) == list(clock) == list(tails) == ["pause"]
    assert len(views["pause"]) == len(clock["pause"]) == len(tails["pause"]) == 240
    for i, (case, _, profile, _, marks) in enumerate(lab.data[0][:240]):
        assert rows[i] == dict(
            case, profile=profile, onset=marks.get("onset"), end=marks.get("end")
        )
        assert "room" not in rows[i]
    assert [i for i, row in enumerate(rows) if row["end"] is None] == [90, 91, 144, 145]
    assert all(
        tape[str(i)] is None and not views["pause"][i] for i in (90, 91, 144, 145)
    )
    assert tape["80"]["l6k4"] == (True, False)
    assert tape["81"] is tape["82"] is None
    assert len(views["pause"][83]) == 2
    assert tuple(readings) == g.NAMES and readings == lab.data[-1]
    key = views["pause"][80][0]["key"]
    assert [r[key]["status"] for r in readings["q17"]] == ["empty", "truncated"]


@pytest.mark.parametrize("bad", [None, "a", "A" * 64, g.IPA, g.VD_READERS["q17"]])
def test_external_seal_is_required_before_access(lab, bad):
    with pytest.raises(Invalid, match="wla7a_selection"):
        g.load(lab.root, bad)
    lab.ba.assert_not_called()
    lab.vd.assert_not_called()


@pytest.mark.parametrize(
    "field", ["fit", "models", "source", "rule", "readers", "code"]
)
def test_no_other_preflight_even_with_a_new_index(lab, field):
    lab.plan[field] = {}
    with pytest.raises(Invalid, match="wla7a_plan"):
        g.load(lab.root, _store(lab))
    lab.ba.assert_not_called()


@pytest.mark.parametrize("key", ["clips", "edges", "slots", "signals", "asr", "n"])
def test_each_inventory_entry_is_rechecked(lab, key, monkeypatch):
    lab.plan["inventory"][key] = None
    monkeypatch.setattr(g, "PLAN", sha(encode(lab.plan)))
    with pytest.raises(Invalid, match="wla7a_inventory"):
        g.load(lab.root, _store(lab))


@pytest.mark.parametrize("name", ["ft75", "ft77"])
@pytest.mark.parametrize(
    "field", ["ballots", "synthesis_digests", "route_count", "synthetic_only"]
)
def test_both_summaries_must_match_the_restored_tape(lab, name, field):
    lab.totals[name][field] = "0" * 64
    with pytest.raises(Invalid, match="wla7a_votes"):
        g.load(lab.root, _store(lab))


@pytest.mark.parametrize("direction", [0, 1])
def test_tampering_with_either_ipa_pass(lab, direction):
    first = next(iter(lab.runs[direction]["readings"].values()))
    first["pcm"] = "a" * 64
    with pytest.raises(Invalid, match="decision"):
        g.load(lab.root, _store(lab))


def test_interchanged_ipa_orders(lab):
    lab.runs.reverse()
    with pytest.raises(Invalid, match="environment"):
        g.load(lab.root, _store(lab))


def test_unrelated_seal_or_modified_output(lab):
    pin = _store(lab)
    with pytest.raises(Invalid, match="ac7_seal"):
        g.load(lab.root, "1" * 64)
    lab.ba.assert_not_called()
    path = lab.root / ft.FOLDER / g.ipa.REPORT
    path.write_bytes(b"{}")
    with pytest.raises(Invalid, match="ac7_seal"):
        g.load(lab.root, pin)


@pytest.mark.parametrize(
    "helper",
    [
        # Partial support trees at 923260f9 and f0831271 respectively.
        "d448ddd98b0737883c0387edec2d835ed327c97c70d23765333f155b2db854a5",
        "6e99b55f95d88ed8d5a8cd4f8ba02fca3e2e40e0903c4da848dd2e75693bf735",
    ],
)
def test_partial_runner_cannot_reconstruct_a_historical_source(
    helper, lab, monkeypatch
):
    with pytest.raises(Invalid, match="wla7a_runner"):
        g._origin(_current(helper), g.PRODUCER)
    pin = _store(lab)
    monkeypatch.setattr(g.exp, "source", lambda: _current(helper))
    with pytest.raises(Invalid, match="wla7a_runner"):
        g.load(lab.root, pin)
    lab.ba.assert_not_called()
    lab.vd.assert_not_called()


def test_unknown_runner_or_live_checkout_drift(lab, monkeypatch):
    pin = _store(lab)
    monkeypatch.setattr(g.exp, "source", lambda: _current("a" * 64))
    with pytest.raises(Invalid, match="wla7a_runner"):
        g.load(lab.root, pin)
    versions = iter([_current(g.ORIGINAL), _current(g.WIRE)])
    monkeypatch.setattr(g.exp, "source", lambda: next(versions))
    with pytest.raises(Invalid, match="wla7a_drift"):
        g.load(lab.root, pin)


_PAIRS = (
    (g.ORIGINAL, g.FROZEN),
    (g.WIRE, g.FROZEN),
    (g.TIMED, g.FROZEN),
    (g.TIMED, g.TEMPORAL),
)


@pytest.mark.parametrize(
    "before,after",
    [(a, b) for a in _PAIRS for b in _PAIRS if a != b],
)
def test_drift_between_known_pairs_during_panel_replay(lab, monkeypatch, before, after):
    pin = _store(lab)
    source = _current(*before)
    monkeypatch.setattr(g.exp, "source", lambda: deepcopy(source))

    # Isolate the outer receipt from the independent inner FT67 checks.
    def read(root, current):
        assert (root, current) == (lab.root, _current(*before))
        source["runners"][g.SUPPORT], source["runners"][g.AUDIO] = after
        return lab.ba.return_value

    monkeypatch.setattr(g, "_ba1", read)
    with pytest.raises(Invalid, match="^wla7a_drift$"):
        g.load(lab.root, pin)
    assert lab.vd.called


@pytest.mark.parametrize("index", [0, 1, 2, 3, 4])
def test_unpaired_audio_or_ballot_on_second_synthesis(panel, index):
    data, _, runs, _ = panel
    slots, pcm, layout, *_ = data
    tape = ft.evidence.tape(pcm, layout, runs)
    changed = list(slots)
    row = list(slots[320])
    row[index] = (
        {"id": "wrong"},
        "forward",
        "other",
        slots[321][3],
        dict(row[4], onset=1),
    )[index]
    changed[320] = tuple(row)
    with pytest.raises(Invalid, match="wla7a_(slot|repeat)"):
        g._rows(changed, tape)
    tape["320"] = None
    with pytest.raises(Invalid, match="wla7a_repeat"):
        g._rows(slots, tape)


def test_second_pause_and_each_read_direction_are_required(panel):
    slots, _, _, views, clock, tails, readings = panel[0]
    for col in (views, clock, tails):
        half = deepcopy(col)
        half["pause"][320] = None
        with pytest.raises(Invalid, match="wla7a_mirror"):
            g._mirror(half)
    for i in (0, 1):
        changed = deepcopy(readings)
        changed["q17"][i].popitem()
        with pytest.raises(Invalid, match="wla7a_readers"):
            g._readers(views, changed)
