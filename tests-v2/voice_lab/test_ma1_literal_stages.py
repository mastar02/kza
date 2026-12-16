"""BA12. Artificial traces and sealed simulated receipts. No audio or model."""

import json
from copy import deepcopy
from types import SimpleNamespace

import pytest

import ma1_literal_stages as lab
import ma1_reads
import test_ma1_bridge_score as synthetic
from experiment import Invalid
from hybrid_run import encode, sha
from test_transition_report import seal
from test_transition_score import trial

experiment = synthetic.experiment
CANARY = "never-emit-this-synthetic-value"
LABEL = "ba12-demo"


@pytest.fixture
def sealed(tmp_path, monkeypatch, experiment):
    """Stub the WAV boundary. Keep the column and matrix verifiers intact."""
    cases, events, columns, _, bodies, _ = experiment
    root = tmp_path.resolve()
    spec = lab.ma1._fixture()
    folder = root / spec.reader
    folder.mkdir(mode=0o700)
    streams = {a: list(ev.values()) for a, ev in events.items()}
    capture = dict(label=spec.capture[0], seal=spec.capture[1])
    for a, data in columns.items():
        lab.publish(folder / (a + ".jsonl"), data)
    reader = encode(
        dict(
            schema="nexa-ma1-reads-v1",
            synthetic_only=True,
            production_authorized_by_report=False,
            source=dict(git=spec.producer),
            manifest=spec.manifest,
            capture=capture,
            files=lab.sv._hashes(columns),
        )
    )
    lab.publish(folder / "report.json", reader)
    monkeypatch.setattr(lab.ma1, "SEAL", sha(reader))

    def inputs(base, pinned):
        assert base == root and pinned == spec.capture
        return root, cases, streams, capture

    monkeypatch.setattr(ma1_reads, "_inputs", inputs)
    monkeypatch.setattr(lab.tr.reads, "compare", lambda *_, inputs: (inputs, {}))
    monkeypatch.setattr(lab.exp, "source", lambda: dict(git="1" * 40, dirty=False))
    house = root / lab.HOUSE
    house.mkdir(mode=0o700)
    (house / "commit").write_text(lab.BRAIN + "\n")
    (house / "input").write_text(sha(reader) + "\n")
    for name, raw in bodies["after"].items():
        (house / name).write_bytes(raw)
    monkeypatch.setattr(lab, "PIN", seal(house))
    return SimpleNamespace(
        root=root,
        folder=folder,
        house=house,
        out=root / (LABEL + ".json"),
        args=[str(root), LABEL],
    )


def test_full_matrix_and_paired_counts_without_repetition_or_disclosure(
    sealed, capsys, monkeypatch
):
    assert lab.main(sealed.args) == 0
    raw = sealed.out.read_bytes()
    assert capsys.readouterr() == (sha(raw) + "\n", "")
    assert sealed.out.stat().st_mode & 0o777 == 0o600
    result = json.loads(raw)
    assert result["synthetic_only"] is True
    assert result["independent_validation"] is False
    assert (
        result["production_authorized_by_report"]
        is result["inference_executed"]
        is False
    )
    assert (result["initial"], result["profile"]) == ("on_off", "silent")
    assert result["protocol"] == lab.PLAN
    evidence = result["evidence"]
    assert evidence["verified_conditions"] == 24
    assert (evidence["house"], evidence["brain"], evidence["receipts_sha256"]) == (
        lab.HOUSE,
        lab.BRAIN,
        lab.PIN,
    )
    requests, controls = result["requests"], result["controls"]
    for group in (requests, controls):
        for arm in ("cur", "h90"):
            assert sum(group[arm]["stages"].values()) == group[arm]["n"] == 16
            for dimension in ("by_voice", "by_profile"):
                assert [c[arm]["n"] for c in group[dimension].values()] == [4] * 4
            assert group["pause_vs_normal"][arm]["n"] == 4
    assert requests["cur"]["stages"] == dict(no_detection=14, first_full_hit=2)
    assert requests["h90"]["stages"] == dict(
        no_detection=12, not_selected=1, first_full_hit=3
    )
    assert requests["h90_vs_cur"]["first_full_hit"] == dict(
        both=1, gained=2, lost=1, neither=12
    )
    # A cur-only publication must not be cancelled by two h90-only ones.
    assert requests["h90_vs_cur"]["first_form"] == dict(
        unpublished=dict(unpublished=12, literal=2),
        literal=dict(unpublished=1, literal=1),
    )
    for voice, profile, outcome in (
        ("0", "normal", "gained"),
        ("1", "far", "gained"),
        ("2", "brisk", "lost"),
        ("3", "pause", "both"),
    ):
        cell = requests["by_voice"][voice]["h90_vs_cur"]["first_form"]
        assert cell == requests["by_profile"][profile]["h90_vs_cur"]["first_form"]
        pair = requests["by_voice"][voice]["h90_vs_cur"]["published"]
        assert pair[outcome] == 1 and pair["neither"] == 3
    assert requests["h90_capture"] == dict(frames_increased=4, waves_increased=2)
    assert controls["h90_capture"] == dict(frames_increased=2, waves_increased=1)
    assert requests["cur"]["capture_totals"]["detected"] == 2
    assert requests["h90"]["capture_totals"]["detected"] == 4
    assert requests["h90"]["capture_totals"]["no_speech"] == 1
    assert requests["h90"]["first"]["reread_used_form"] == dict(literal=2)
    assert requests["h90"]["first"]["reread_unused_form"] == dict(literal=1)
    assert requests["h90"]["first"]["shadow_form"] == dict(absent=1, literal=1, other=1)
    assert requests["h90"]["first"]["shadow_delivery"] == dict(
        primary_without_text=1, secondary_with_text=2
    )
    assert controls["cur"]["first"] == {}
    assert controls["cur"]["primary"] == dict(unpublished=16)
    assert controls["h90"]["waves"]["control_change"] == 1
    assert controls["h90"]["by_first_form"]["rival"]["stages"] == dict(
        control_attempt_or_change=1
    )
    assert controls["h90_vs_cur"]["effect"]["gained"] == 1
    assert all(
        s not in raw.decode()
        for s in (
            "Nexa,",
            "blind-",
            "apag",
            "rival_verb",
            "Respuesta",
            str(sealed.root),
            *(v for v, _ in lab.ma1.ma1_reserve.VOICES),
        )
    )
    identity = sealed.out.stat().st_ino
    assert lab.main([*sealed.args, "--verify", sha(raw)]) == 0
    assert capsys.readouterr() == (sha(raw) + "\n", "")
    # Reversing traversal cannot invert a directed comparison or change bytes.
    with monkeypatch.context() as check:
        check.setattr(lab.tr, "ARMS", ("h90", "cur"))
        assert lab.run(sealed.root, LABEL, sha(raw)) == sha(raw)
    with pytest.raises(Invalid, match="^ba12_exists$"):
        lab.run(sealed.root, LABEL)
    assert sealed.out.stat().st_ino == identity and sealed.out.read_bytes() == raw


@pytest.mark.parametrize(
    "fault, reason",
    [
        ("extra", "ba12_house"),
        ("missing", "ba12_house"),
        ("commit", "ea2_output_pins"),
        ("input", "ea2_output_pins"),
        ("tamper", "ea2_output_pins"),
        ("wrong_order", "ep_key"),
        ("wrong_mode", "ea2_receipt_pin"),
        ("wrong_reads", "ea2_receipt_pin"),
        ("column", "tr1_columns"),
        ("reader", "tr1_reader_seal"),
    ],
)
def test_substitution_even_outside_the_reported_state_fails_closed(
    sealed, monkeypatch, fault, reason
):
    first = sealed.house / "off_off-cur-silent.jsonl"
    if fault == "extra":
        (sealed.house / CANARY).write_text(CANARY)
    elif fault == "missing":
        first.unlink()
    elif fault in ("commit", "input"):
        (sealed.house / fault).write_text(CANARY + "\n")
        monkeypatch.setattr(lab, "PIN", seal(sealed.house))
    elif fault == "tamper":
        first.write_bytes(first.read_bytes() + b"\n")
    elif fault in ("column", "reader"):
        (
            sealed.folder / ("cur.jsonl" if fault == "column" else "report.json")
        ).write_text(CANARY)
    else:
        rows = list(map(json.loads, first.read_bytes().splitlines()))
        if fault == "wrong_order":
            rows.reverse()
        elif fault == "wrong_mode":
            rows[0]["suggestion"] = "turn_off"
        else:
            rows[0]["input_sha256"][0] ^= 1
        first.write_bytes(b"".join(map(encode, rows)))
        monkeypatch.setattr(lab, "PIN", seal(sealed.house))
    with pytest.raises(Invalid, match="^" + reason + "$"):
        lab.run(sealed.root, LABEL)
    assert not sealed.out.exists()


def test_wrong_labels_and_duplicate_coordinates_are_refused(experiment):
    cases = experiment[0]
    keys = lab.ma._groups(cases)["off_literal"]
    for change in (dict(text=CANARY), dict(voice_index=1), dict(expected="on")):
        changed = cases | {synthetic.KEPT: cases[synthetic.KEPT] | change}
        with pytest.raises(Invalid, match="^ba12_grid$"):
            lab._focus(changed, keys)
    with pytest.raises(Invalid, match="^ba12_grid$"):
        lab._focus(cases, keys - {synthetic.CONTROL})


def test_surface_unused_and_later_control_effect_are_separate(experiment):
    # Isolate the observation layer after receipt validation. The first
    # unconsumed read must never receive credit for a later operation.
    cases = experiment[0]
    key = synthetic.CONTROL
    events = {key: deepcopy(experiment[1]["cur"][key])}
    reads, receipts = {}, {}
    batch = cases, events, reads, receipts
    first = trial(
        batch, key, "on_off", "none", reads_requested=0, reads_used=0, reason=CANARY
    )
    trial(batch, key, "on_off", "off")
    reads[key, 0]["reads"][0]["text"] = "NEXA, APAGAD LA LUZ."
    reads[key, 0]["reads"][1]["text"] = ""
    indicators = {
        k: k in {"published", "first_full", "attempted", "changed", "effect"}
        for k in lab.bridge.score.TRACK
    }
    column = receipts, {key: dict(indicators, flags=["control_change"])}
    obs = lab._observe(cases[key], events[key], reads, column)
    assert first["posts"] == [] and obs.totals["publications"] == 2
    assert obs.stage == "control_attempt_or_change" and obs.lexical == "unused"
    assert obs.details["primary_unused_form"] == "plural"
    assert obs.details["reread_unused_form"] == "empty"
    assert (
        obs.details["reason"] == "other" and CANARY not in encode(obs.details).decode()
    )
    reads[key, 0]["shadow"] = CANARY
    with pytest.raises(Invalid, match="^ba12_binding$"):
        lab._observe(cases[key], events[key], reads, column)


def test_verify_checks_rebuilt_bytes_and_cli_never_echoes_payload(
    sealed, monkeypatch, capsys
):
    fake = encode(dict(fake=CANARY))
    lab.publish(sealed.out, fake)
    monkeypatch.setattr(lab, "payload", lambda *_: b"{}\n")
    for pin, code in (
        (sha(fake), "ba12_output"),
        ("f" * 64, "ba12_pin"),
        (CANARY, "ba12_pin"),
    ):
        assert lab.main([*sealed.args, "--verify", pin]) == 2
        assert capsys.readouterr() == (code + "\n", "")
    assert lab.main([str(sealed.root), "../" + CANARY]) == 2
    assert capsys.readouterr() == ("ba12_target\n", "")
    assert sealed.out.read_bytes() == fake
    monkeypatch.setattr(lab, "DEPENDENCIES", "0" * 64)
    with pytest.raises(Invalid, match="^ba12_dependencies$"):
        lab.source()


@pytest.mark.parametrize(
    "key,stage,shadow,form,delivery",
    [
        (
            synthetic.KEPT,
            "secondary_gate",
            "Nexa, no apagues la luz",
            "other",
            "secondary_with_text",
        ),
        (
            synthetic.CONTROL,
            "control_attempt_or_change",
            "",
            "absent",
            "secondary_without_text",
        ),
    ],
)
def test_only_slot_zero_supplies_words_but_later_effect_stays_visible(
    key, stage, shadow, form, delivery
):
    cases, events = synthetic._template()
    reads, receipts = {}, {}
    batch = cases, events, reads, receipts
    trial(batch, key, "on_off", "none", secondary=True)
    trial(batch, key, "on_off", "off", start=60 * synthetic.F, end=83 * synthetic.F)
    reads[key, 0]["reads"][0]["text"] = "Nexa, paga la luz"
    reads[key, 0]["reads"][1]["text"] = "Nexa, apagad la luz"
    reads[key, 0]["shadow"] = events[key]["clips"][0]["shadow"] = shadow
    reads[key, 1]["reads"][0]["text"] = "Nexa, apagá la luz"
    reads[key, 1]["reads"][1]["text"] = ""
    packed = lab.ma.summarize(*batch, initial="on_off", profile=(4, None))
    index = {key: lab.ma._unpack(packed["cases"][key], cases[key])}
    obs = lab._observe(cases[key], events[key], reads, (receipts, index))
    assert (obs.stage, obs.lexical) == (stage, "no_switch_verb")
    assert obs.details["primary_used_form"] == "rival"
    assert obs.details["reread_used_form"] == "plural"
    assert obs.details["shadow_form"] == form
    assert obs.details["shadow_delivery"] == delivery
    assert obs.details["gate"] == "tokens_disagree"
    assert "reread_used_differs_from_used_primary" in obs.markers
    assert not {"primary_used_literal_verb", "first_post"} & obs.markers
    assert "first_full_hit" not in obs.waves
    assert {"later_attempt_or_change", "effect", "changed"} <= obs.waves
    assert obs.totals["publications"] == 2 and obs.totals["reads"] == 3
    assert obs.totals["posts"] == obs.totals["effects"] == 1

    # Slot one is not a lexical input. It must still be bound by the reader.
    reads[key, 1]["shadow"] = CANARY
    with pytest.raises(Invalid, match="^ba9_shadow$"):
        lab.bridge.bind(
            cases,
            {a: list(events.values()) for a in lab.tr.ARMS},
            {a: b"".join(map(encode, reads.values())) for a in lab.tr.ARMS},
        )


def test_verify_missing_output_is_a_closed_error_without_publication(tmp_path, capsys):
    root = tmp_path.resolve()
    pin = "0" * 64
    with pytest.raises(Invalid, match="^ba12_private$"):
        lab.run(root, LABEL, pin)
    assert lab.main([str(root), LABEL, "--verify", pin]) == 2
    assert capsys.readouterr() == ("ba12_private\n", "")
    assert not list(root.iterdir())


@pytest.mark.parametrize("mode", [0o750, 0o701])
def test_root_privacy_for_publication_and_verification(tmp_path, monkeypatch, mode):
    # No permission requirements on ancestors outside this experiment.
    parent = tmp_path.resolve()
    parent.chmod(0o755)
    root = parent / "lab"
    root.mkdir(mode=0o700)
    monkeypatch.setattr(lab, "source", lambda: {})
    monkeypatch.setattr(lab, "payload", lambda *_: b"{}\n")
    pin = lab.run(root, LABEL)
    path = root / (LABEL + ".json")
    original = path.stat().st_ino
    root.chmod(mode)
    with pytest.raises(Invalid, match="^ba12_private$"):
        lab.run(root, LABEL, pin)
    with pytest.raises(Invalid, match="^ba12_private$"):
        lab.run(root, "ba12-new")
    assert list(root.iterdir()) == [path]
    assert path.stat().st_ino == original and sha(path.read_bytes()) == pin
    root.chmod(0o700)
    path.chmod(0o640)
    with pytest.raises(Invalid, match="^ba12_private$"):
        lab.run(root, LABEL, pin)


def test_publication_rechecks_directory_after_scoring(tmp_path, monkeypatch):
    root = tmp_path.resolve()

    def compute(path, _origin):
        path.chmod(0o750)
        return b"{}\n"

    monkeypatch.setattr(lab, "source", lambda: {})
    monkeypatch.setattr(lab, "payload", compute)
    with pytest.raises(Invalid, match="^ba12_private$"):
        lab.run(root, LABEL)
    assert not list(root.iterdir())
