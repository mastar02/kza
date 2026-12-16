"""BA11-C. Real seals, slots and screening. Synthetic rows, no audio or model."""

import json
import sys
from types import SimpleNamespace

import pytest

import ma1_bridge as cli
import ma1_reads
from experiment import Invalid
from hybrid_run import encode, sha
from test_boundary_trace import _event, publish as clip
from test_transition_report import seal

CANARY = "not-public-synthetic-token"
LABEL = "ba11c-demo"
HOUSES = {"before": "rc47ma1tr1", "after": "rc47ma1tr2"}


@pytest.fixture
def lab(tmp_path, monkeypatch):
    root = tmp_path.resolve()
    fixture = cli.ma1._fixture()
    folder = root / fixture.reader
    folder.mkdir(mode=0o700)
    cases = {
        k: dict(id=k, sha256=sha(k.encode()), samples=1280 * 100, text=CANARY)
        for k in ("silent", "published")
    }
    streams, columns = {}, {}
    for arm in cli.tr.ARMS:
        streams[arm] = list(map(_event, cases.values()))
        clip(streams[arm][1])["shadow_ms"] = int(arm == "h90")
        columns[arm] = encode(
            dict(id="published", clip=0, shadow="", arm=arm, text=CANARY)
        )
        cli.publish(folder / (arm + ".jsonl"), columns[arm])
    record = dict(
        schema="nexa-ma1-reads-v1",
        synthetic_only=True,
        production_authorized_by_report=False,
        manifest=fixture.manifest,
        capture=dict(label=fixture.capture[0], seal=fixture.capture[1]),
        source=dict(git=fixture.producer),
        files={k: sha(body) for k, body in columns.items()},
        signals=2,
    )
    raw = encode(record)
    reader = folder / "report.json"
    cli.publish(reader, raw)
    monkeypatch.setattr(cli.ma1, "SEAL", sha(raw))

    def inputs(base, capture):
        assert (base, capture) == (root, fixture.capture)
        return root, cases, streams, record["capture"]

    monkeypatch.setattr(ma1_reads, "_inputs", inputs)
    monkeypatch.setattr(
        cli.tr.reads, "compare", lambda *_, inputs: (inputs, dict(signals=2))
    )
    pins, receipts = {}, {}
    for version, name in HOUSES.items():
        house = root / name
        house.mkdir()
        (house / "commit").write_text(cli.ma1.BRAINS[version] + "\n")
        (house / "input").write_text(sha(raw) + "\n")
        receipts[version] = {}
        for initial in cli.INITIALS:
            for arm in cli.tr.ARMS:
                for mode in cli.tr.proof.MODES:
                    filename = f"{initial}-{arm}-{mode}.jsonl"
                    body = encode([version, filename, CANARY])
                    receipts[version][filename] = body
                    (house / filename).write_bytes(body)
        pins[version] = seal(house)
    monkeypatch.setattr(cli, "PINS", pins)
    monkeypatch.setattr(cli.exp, "source", lambda: dict(git="1" * 40, dirty=False))

    # Only the scorer is a sibling under development. Its contract takes one
    # common screen, both original byte columns and both full receipt matrices.
    scorer = cli.exp.LAB / "ma1_bridge_score.py"
    digest = cli.exp.digest
    monkeypatch.setattr(
        cli.exp, "digest", lambda path: "2" * 64 if path == scorer else digest(path)
    )
    calls = []
    original_screen, original_receipts = cli.score.screen, cli.tr._receipts

    def screen(cur, h90):
        calls.append(cur["id"])
        return original_screen(cur, h90)

    def houses(*args):
        calls.append("houses")
        return original_receipts(*args)

    def aggregate(manifest, events, raw, reads, bodies, plans):
        calls.append("score")
        assert manifest == cases and raw == columns and bodies == receipts
        assert list(plans) == list(cases)
        assert [plan.status for plan in plans.values()] == ["empty", "identical"]
        for arm in cli.tr.ARMS:
            assert list(events[arm].values()) == streams[arm]
            assert reads[arm] == {("published", 0): json.loads(columns[arm])}
        return dict(waves=len(plans))

    monkeypatch.setattr(cli.score, "screen", screen)
    monkeypatch.setattr(cli.tr, "_receipts", houses)
    fake = SimpleNamespace(__file__=str(scorer), aggregate=aggregate)
    monkeypatch.setitem(sys.modules, "ma1_bridge_score", fake)
    return SimpleNamespace(
        root=root,
        out=root / (LABEL + ".json"),
        args=[str(root), LABEL],
        reader=reader,
        streams=streams,
        record=record,
        calls=calls,
        scorer=fake,
    )


def test_private_reproducible_double_screen_before_either_house(lab, capsys):
    assert cli.main(lab.args) == 0
    raw = lab.out.read_bytes()
    assert capsys.readouterr() == (sha(raw) + "\n", "")
    assert lab.out.stat().st_mode & 0o777 == 0o600
    assert CANARY.encode() not in raw and str(lab.root).encode() not in raw
    data = json.loads(raw)
    assert data["schema"] == "nexa-ma1-bridge-v1"
    assert data["synthetic_only"] is True and data["independent_validation"] is False
    assert (
        data["production_authorized_by_report"] is data["inference_executed"] is False
    )
    assert data["protocol"] == cli.PROTOCOL
    assert (
        data["source"]["frozen"]["bridge_courtesy.py"]
        == cli.FROZEN["bridge_courtesy.py"]
    )
    assert data["source"]["ba11"]["ma1_bridge_score.py"] == "2" * 64
    assert data["evidence"] == dict(
        manifest=lab.record["manifest"],
        capture=["rc47ma1b1", cli.ma1.CAPTURE_PIN],
        reader="ma1-rc47ma1r1",
        reader_git=lab.record["source"]["git"],
        reader_sha256=sha(lab.reader.read_bytes()),
        columns=lab.record["files"],
        houses=HOUSES,
        brain=cli.ma1.BRAINS,
        receipts_sha256=cli.PINS,
    )
    assert data["result"] == {"waves": 2}
    order = ["silent", "published", "houses", "score"]
    assert lab.calls == order * 2
    inode = lab.out.stat().st_ino
    assert cli.main(lab.args + ["--verify", sha(raw)]) == 0
    assert capsys.readouterr() == (sha(raw) + "\n", "")
    assert lab.calls == order * 4
    with pytest.raises(Invalid, match="^ba11_exists$"):
        cli.run(lab.root, LABEL)
    assert lab.out.stat().st_ino == inode and lab.out.read_bytes() == raw


@pytest.mark.parametrize(
    "bad", ["", None, "a" * 63, "X" * 64, "same", "extra", "missing"]
)
def test_neither_house_is_optional_or_selectable(lab, bad):
    if bad == "missing":
        del cli.PINS["before"]
    elif bad == "extra":
        cli.PINS["third"] = "a" * 64
    else:
        cli.PINS["after"] = cli.PINS["before"] if bad == "same" else bad
    with pytest.raises(Invalid, match="^ba11_unsealed$"):
        cli.run(lab.root, LABEL)
    assert not lab.calls and not lab.out.exists()


@pytest.mark.parametrize("version", HOUSES)
@pytest.mark.parametrize(
    "fault,reason",
    [
        ("receipt", "ea2_output_pins"),
        ("commit", "ea2_output_pins"),
        ("input", "ea2_output_pins"),
        ("extra", "tr1_inventory"),
        ("pin", "ea2_receipts"),
    ],
)
def test_reject_house_substitution_even_with_resealed_metadata(
    lab, version, fault, reason
):
    house = lab.root / HOUSES[version]
    if fault == "receipt":
        (house / "on_off-cur-silent.jsonl").write_bytes(b"x")
    elif fault in {"input", "commit"}:
        (house / fault).write_text(("0" * (40 if fault == "commit" else 64)) + "\n")
        cli.PINS[version] = seal(house)
    elif fault == "pin":
        cli.PINS[version] = "0" * 64
    else:
        (house / CANARY).touch()
    with pytest.raises(Invalid, match=f"^{reason}$"):
        cli.run(lab.root, LABEL)
    assert lab.calls == ["silent", "published", "houses"] and not lab.out.exists()


@pytest.mark.parametrize(
    "fault,reason",
    [
        ("reader", "tr1_reader_seal"),
        ("column", "tr1_columns"),
        ("shadow", "ba9_shadow"),
        ("order", "tr1_capture"),
        ("source", "tr1_origin"),
        ("private", "tr1_origin"),
    ],
)
def test_frozen_inputs_and_exact_bindings_precede_screen(
    lab, monkeypatch, fault, reason
):
    if fault == "reader":
        lab.reader.write_bytes(b"x")
    elif fault == "column":
        (lab.reader.parent / "cur.jsonl").write_bytes(b"x")
    elif fault == "shadow":
        lab.streams["h90"][1]["clips"][0]["shadow"] = CANARY
    elif fault == "order":
        lab.streams["cur"].reverse()
    else:
        if fault == "source":
            lab.record["source"]["git"] = "0" * 40
        else:
            lab.record["production_authorized_by_report"] = True
        lab.reader.write_bytes(encode(lab.record))
        monkeypatch.setattr(cli.ma1, "SEAL", sha(lab.reader.read_bytes()))
    with pytest.raises(Invalid, match=f"^{reason}$"):
        cli.run(lab.root, LABEL)
    assert not lab.calls and not lab.out.exists()


def test_verify_reconstructs_instead_of_accepting_a_matching_external_sha(lab):
    pin = cli.run(lab.root, LABEL)
    changed = encode(dict(json.loads(lab.out.read_bytes()), result=dict(waves=99)))
    lab.out.write_bytes(changed)
    lab.calls.clear()
    with pytest.raises(Invalid, match="^ba11_pin$"):
        cli.run(lab.root, LABEL, pin)
    assert not lab.calls
    with pytest.raises(Invalid, match="^ba11_output$"):
        cli.run(lab.root, LABEL, sha(changed))
    assert lab.calls.count("score") == 2 and lab.out.read_bytes() == changed
    lab.out.chmod(0o644)
    with pytest.raises(Invalid, match="^ba11_private$"):
        cli.run(lab.root, LABEL, sha(changed))


def test_recheck_late_receipt_drift_without_publication(lab):
    aggregate = lab.scorer.aggregate

    def mutate(*args):
        out = aggregate(*args)
        (lab.root / HOUSES["after"] / "input").write_bytes(b"x")
        return out

    lab.scorer.aggregate = mutate
    with pytest.raises(Invalid, match="^ea2_output_pins$"):
        cli.run(lab.root, LABEL)
    assert lab.calls.count("score") == 1 and not lab.out.exists()


def test_refuse_changed_source_and_unstable_scores(lab, monkeypatch):
    with monkeypatch.context() as patch:
        patch.setitem(cli.FROZEN, "bridge_reserves_score.py", "f" * 64)
        with pytest.raises(Invalid, match="^ba11_frozen$"):
            cli.run(lab.root, LABEL)
    assert not lab.calls
    lab.scorer.aggregate = lambda *_: dict(waves=len(lab.calls))
    with pytest.raises(Invalid, match="^ba11_drift$"):
        cli.run(lab.root, LABEL)
    assert not lab.out.exists()


def test_foreign_scorer_or_late_revision_leaves_no_report(lab, monkeypatch):
    with monkeypatch.context() as patch:
        patch.setattr(lab.scorer, "__file__", str(lab.root / "ma1_bridge_score.py"))
        with pytest.raises(Invalid, match="^ba11_scorer$"):
            cli.run(lab.root, LABEL)
    assert not lab.calls
    commits = iter(("1" * 40, "2" * 40))
    monkeypatch.setattr(cli.exp, "source", lambda: dict(git=next(commits), dirty=False))
    with pytest.raises(Invalid, match="^ba11_drift$"):
        cli.run(lab.root, LABEL)
    assert lab.calls.count("score") == 2 and not lab.out.exists()


@pytest.mark.parametrize("value", [None, {}, [CANARY]])
def test_no_certificate_for_missing_summary(lab, value):
    lab.scorer.aggregate = lambda *_: value
    with pytest.raises(Invalid, match="^ba11_result$"):
        cli.run(lab.root, LABEL)
    assert not lab.out.exists()


def test_only_private_new_output_in_named_root(lab, monkeypatch):
    with pytest.raises(Invalid, match="^ba11_target$"):
        cli.run(lab.root, "ba11c-/../" + CANARY)
    lab.out.symlink_to(lab.reader)
    with pytest.raises(Invalid, match="^ba11_target$"):
        cli.run(lab.root, LABEL)
    lab.out.unlink()
    publish = cli.publish

    def race(path, body):
        path.write_bytes(b"existing")
        publish(path, body)

    monkeypatch.setattr(cli, "publish", race)
    with pytest.raises(FileExistsError):
        cli.run(lab.root, LABEL)
    assert lab.out.read_bytes() == b"existing"


def test_cli_never_echoes_untrusted_paths_or_error_strings(lab, capsys):
    with pytest.raises(SystemExit) as exc:
        cli.main(lab.args + ["--" + CANARY])
    assert exc.value.code == 2
    out, err = capsys.readouterr()
    assert not out and CANARY not in err
    assert cli.main(lab.args + ["--verify", CANARY, "--verify", "0" * 64]) == 2
    assert capsys.readouterr() == ("ba11_pin\n", "")

    def reject(*args):
        raise Invalid("ba11_pin_" + CANARY)

    lab.scorer.aggregate = reject
    assert cli.main(lab.args) == 2
    assert capsys.readouterr() == ("ba11_failed\n", "")
    assert not lab.out.exists()
