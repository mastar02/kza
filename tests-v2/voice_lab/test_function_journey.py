"""Synthetic FJ1 controls. No historical files, speech, models or devices."""

import io
import json
import wave
from collections import Counter
from hashlib import sha256

import pytest

import corpus
import function_journey as fj
from experiment import Invalid
from hybrid_run import encode, sha
from test_boundary_trace import _manifest

LAMP = "light.fixture"
COSMOS = "switch.escritorio_cosmos"


@pytest.fixture(scope="module")
def data():
    return fj._matrix([r for split in fj.SPLITS for r in _manifest(split)])


def test_original_identification_and_denominators(data):
    cases, report = data
    originals = [c for c in cases.values() if c["cohort"] == "reference"]
    assert len(cases) == report["waves"] == 1204
    assert len(originals) == 80
    assert Counter(fj.oracle(c)["kind"] for c in originals) == dict(
        transition=44, query=20, clarification=16
    )
    assert report["by_split"] == {
        "tune": dict(reference=48, variant=54, control=246),
        "holdout": dict(reference=32, variant=88, control=160),
        "guard": dict(reference=0, variant=0, control=576),
    }
    assert report["by_control"] == dict(
        unaddressed=602,
        prohibition=88,
        withdrawal=32,
        other_request=124,
        mention=60,
        deferred=12,
        invalid_or_ambiguous=64,
    )
    phrases = [
        "prendé la luz",
        "apagá la luz",
        "prendé el escritorio",
        "apagá el escritorio",
        "encendé el escritorio",
        "poné la luz amarilla",
        "poné la luz al cuarenta por ciento",
        "¿cómo está la luz del escritorio?",
        "¿qué hora es?",
        "¿qué temperatura hace?",
        "prendé el aire",
        "activá una escena",
    ]
    for i, text in enumerate(phrases, 1):
        goal = f"f{i:02}"
        matching = [c for c in originals if c["goal"] == goal]
        assert len(matching) == (8 if i in (7, 10, 11, 12) else 6)
        assert {c["text"] for c in matching} == {"Nexa, " + text}
        assert all(c["control"] is None for c in matching)
    assert report["by_goal"]["f03"] == dict(reference=6, variant=0)
    assert report["by_goal"]["f05"] == dict(reference=6, variant=8)
    assert report["synthetic_only"] is True
    for k in (
        "production_authorized_by_report",
        "independent_validation",
        "physical_actions_measured",
    ):
        assert report[k] is False


def test_distinguish_other_direct_requests_from_prohibitions_and_ambient(data):
    cases, _ = data
    for key, group in [
        ("holdout-1-019-0", "other_request"),
        ("guard-0-005-1", "other_request"),
        ("guard-1-011-2", "other_request"),
        ("guard-1-018-3", "deferred"),
        ("guard-0-023-2", "prohibition"),
        ("guard-0-016-3", "withdrawal"),
        ("guard-0-010-3", "mention"),
        ("guard-0-045-0", "unaddressed"),
    ]:
        assert cases[key]["control"] == group
    for c in cases.values():
        if c["request"]:
            continue
        assert c["goal"] is None and c["cohort"] == "control"
        assert c["named"] == (c["control"] != "unaddressed")
        observed = fj.oracle(c)
        assert observed["kind"] == "control"
        assert observed["posts"] == observed["receipts"] == []
        assert observed["before"] == observed["after"]
        assert all(
            observed[k] is None for k in ("tail_checked", "path", "reply", "zone")
        )


@pytest.mark.parametrize(
    "i,order,target",
    [(5, [LAMP, COSMOS], True), (6, [LAMP, COSMOS], True), (7, [COSMOS, LAMP], False)],
)
def test_both_steps_require_receipts_and_intermediate_observation(
    data, i, order, target
):
    case = data[0][f"tune-0-{i:03}-0"]
    o = fj.oracle(case)
    op = "turn_on" if target else "turn_off"
    assert o["barrier_required"] and o["tail_checked"]
    assert o["zone"] == "zone_escritorio" and "Cosmos" in o["reply"]
    assert o["kind"] == "transition"
    assert o["posts"] == [
        {"path": entity.split(".")[0] + "/" + op, "body": {"entity_id": entity}}
        for entity in order
    ]
    assert o["receipts"] == [
        dict(
            entity_id="nexa_room.escritorio",
            operation=op,
            status="confirmed",
            effects=[
                dict(entity_id=e, operation=op, status="confirmed") for e in order
            ],
        )
    ]
    for field in ("cosmos", "light_on"):
        assert o["before"][field] is not target
        assert o["after"][field] is target
    assert fj.oracle(case, "on_on" if target else "off_off")["kind"] == "idempotent"


def test_settings_are_not_plain_switches_and_local_off_does_not_stop_cosmos(data):
    cases, _ = data
    off = fj.oracle(cases["tune-0-001-1"], "on_on")
    assert off["after"] == dict(
        light_on=False, cosmos=True, rgb=[0, 0, 255], brightness=255
    )
    assert not off["barrier_required"] and off["kind"] == "transition"
    yellow = fj.oracle(cases["tune-0-009-1"])
    dim = fj.oracle(cases["holdout-0-006-3"])
    for o, op, params in [
        (yellow, "rgb_color", dict(rgb_color=[255, 255, 0])),
        (dim, "brightness", dict(brightness_pct=40)),
    ]:
        assert o["posts"] == [
            dict(path="light/turn_on", body=dict(entity_id=LAMP, **params))
        ]
        (receipt,) = o["receipts"]
        assert receipt["entity_id"] == "light.grupo_escritorio"
        assert receipt["operation"] == receipt["effects"][0]["operation"] == op
        assert o["tail_checked"] and o["zone"] == "zone_escritorio"
        assert o["before"]["light_on"] and o["after"]["light_on"]
        assert o["kind"] == "transition" and not o["barrier_required"]
    assert yellow["after"] == dict(
        light_on=True, cosmos=False, rgb=[255, 255, 0], brightness=255
    )
    assert dim["after"] == dict(
        light_on=True, cosmos=False, rgb=[0, 0, 255], brightness=102
    )
    dim["after"]["rgb"][0] = 255
    assert dim["before"]["rgb"] == [0, 0, 255]


def test_exact_answers_and_clarifications_do_not_request_a_post(data):
    cases, _ = data
    for key, fragment, path, clarify in [
        ("tune-0-011-0", "100 por ciento", "DOMOTICS", False),
        ("tune-0-012-1", "5:01", "TIME", False),
        ("holdout-1-012-1", "21 grados", "WEATHER", False),
        ("holdout-1-013-1", "¿En qué modo?", "DOMOTICS", True),
        ("holdout-1-014-1", "¿Qué escena", "DOMOTICS", True),
    ]:
        o = fj.oracle(cases[key])
        assert o["path"] == "PATH_TYPE_FAST_" + path
        assert fragment in o["reply"] and o["zone"] == "zone_escritorio"
        assert o["kind"] == ("clarification" if clarify else "query")
        assert o["tail_checked"] is clarify
        assert o["before"] == o["after"] and o["receipts"] == o["posts"] == []
    assert fj.oracle(cases["tune-0-011-0"], "off_on")["reply"] == "La luz está apagada."


def test_no_crossed_label_or_initial(data):
    case = data[0]["tune-0-001-0"]
    for change in (
        dict(expected="on"),
        dict(goal="f01"),
        dict(initial="off_off"),
        dict(cohort="control"),
    ):
        with pytest.raises(Invalid):
            fj.oracle(case | change)
    with pytest.raises(Invalid):
        fj.oracle(case, "")


def test_matrix_seals_rows_and_each_of_four_oracles(data):
    cases, report = data
    h = sha256()
    for c in cases.values():
        oracles = {s: fj.oracle(c, s) for s in ("on_on", "on_off", "off_on", "off_off")}
        h.update(encode(dict(case=c, oracles=oracles)))
    assert report["matrix_sha256"] == h.hexdigest()


def test_cli_rechecks_without_exposing_rows(tmp_path, monkeypatch, capsys):
    root = tmp_path.resolve()
    rows = [r for split in fj.SPLITS for r in _manifest(split)]
    monkeypatch.setattr(fj, "_inputs", lambda _: rows)
    assert fj.main([str(root)]) == 0
    first = capsys.readouterr().out
    assert "Nexa" not in first and "tune-0-" not in first and "es_AR" not in first
    args = [str(root), "--verify", json.loads(first)["matrix_sha256"]]
    assert fj.main(args) == 0 and capsys.readouterr().out == first
    rows[-1]["sha256"] = "b" * 64
    assert fj.main(args) == 1
    err = capsys.readouterr()
    assert not err.out and err.err == "fj1_invalid_matrix\n"


@pytest.fixture
def bank(tmp_path, monkeypatch):
    """Two local test tones exercise the same descriptor, SHA and WAV checks."""
    root = tmp_path.resolve()
    folder = root / "tune"
    folder.mkdir()
    monkeypatch.setattr(fj, "SPLITS", ("tune",))
    monkeypatch.setitem(corpus.VOICES, "tune", corpus.VOICES["tune"][:1])
    monkeypatch.setattr(corpus, "phrases", lambda _: [("Nexa, prendé la luz", "on")])
    rows = _manifest("tune")
    for i, r in enumerate(rows):
        buf = io.BytesIO()
        with wave.open(buf, "wb") as w:
            w.setparams((1, 2, 16000, 0, "NONE", "NONE"))
            w.writeframes(bytes([i + 1, 0]) * r["samples"])
        (folder / (r["id"] + ".wav")).write_bytes(buf.getvalue())
        r["sha256"] = sha(buf.getvalue())

    def publish():
        raw = b"".join(map(encode, rows))
        (folder / "manifest.jsonl").write_bytes(raw)
        monkeypatch.setattr(fj, "BANKS", {"tune": sha(raw)})

    publish()
    return root, rows, publish


def test_real_ledger_read_checks_all_waves_in_order(bank):
    root, rows, _ = bank
    assert fj._inputs(root) == rows
    # Truncated test inventory cannot become a deliverable.
    with pytest.raises(Invalid):
        fj.load(root)


@pytest.mark.parametrize(
    "change",
    [
        "order",
        "duplicate",
        "count",
        "text",
        "profile",
        "speaker",
        "voice_sha256",
        "pause",
        "onset",
        "samples",
        "room",
        "schema",
        "seed",
        "label",
        "extra_field",
    ],
)
def test_invalid_even_if_manifest_resealed(bank, change):
    root, rows, publish = bank
    if change == "order":
        rows.reverse()
    elif change == "duplicate":
        rows[1] = rows[0]
    elif change == "count":
        rows.pop()
    else:
        rows[0].update(
            {
                "text": {"text": "other"},
                "profile": {"profile": "far"},
                "speaker": {"speaker": False},
                "voice_sha256": {"voice_sha256": "0" * 64},
                "pause": {"pause_ms": 80},
                "onset": {"onset": 38401},
                "samples": {"samples": 1280},
                "room": {"room": "hall"},
                "schema": {"schema": "unknown"},
                "seed": {"seed": 10001},
                "label": {"expected": "off"},
                "extra_field": {"goal": "f01"},
            }[change]
        )
    publish()
    with pytest.raises((Invalid, ValueError)):
        fj._inputs(root)


@pytest.mark.parametrize(
    "fault", ["manifest", "missing", "extra", "replaced", "link", "rate", "truncated"]
)
def test_files_closed_on_substitution(bank, fault):
    root, rows, publish = bank
    folder = root / "tune"
    path = folder / "tune-0-000-1.wav"
    raw = path.read_bytes()
    if fault == "manifest":
        p = folder / "manifest.jsonl"
        p.write_bytes(p.read_bytes().replace(b'"on"', b'"on" ', 1))
    elif fault == "missing":
        path.unlink()
    elif fault == "extra":
        (folder / "extra.wav").write_bytes(raw)
    elif fault == "link":
        path.rename(root / "target")
        path.symlink_to(root / "target")
    elif fault == "replaced":
        path.write_bytes(raw[:-1] + b"1")
    else:
        # Keep a matching digest so the WAV checks are necessary.
        raw = (
            raw[:-2]
            if fault == "truncated"
            else raw[:24] + (8000).to_bytes(4, "little") + raw[28:]
        )
        path.write_bytes(raw)
        rows[1]["sha256"] = sha(raw)
        publish()
    with pytest.raises(Invalid):
        fj._inputs(root)


def test_cli_no_io_diagnostics(tmp_path, capsys):
    root = tmp_path.resolve() / "private-marker"
    root.mkdir()
    assert fj.main([str(root)]) == 1
    captured = capsys.readouterr()
    assert not captured.out and captured.err == "fj1_invalid_matrix\n"
