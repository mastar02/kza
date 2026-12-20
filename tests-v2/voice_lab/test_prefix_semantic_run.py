"""FT113-I. Rebuild fabricated FT93 artifacts with the real validators."""

import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import pytest

from experiment import Invalid
from hybrid_run import encode, sha
import prefix_semantic_run as lab
import prefix_semantics as metric
import test_prefix_replay as history

# Keep the historical receipts, PCM ordering and model access traps of FT93-R.
build = history.build


@pytest.mark.parametrize("path", [__file__, None, 1])
def test_only_the_local_metric_can_be_sealed(monkeypatch, path):
    remote = SimpleNamespace(__file__=path, report=None)
    monkeypatch.setitem(sys.modules, "prefix_semantics", remote)
    with pytest.raises(Invalid, match="ft113_metric"):
        lab._metric()


@pytest.fixture
def sealed(build, monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("unexpected child process")

    monkeypatch.setattr(subprocess, "Popen", forbidden)
    assert lab._metric() is metric

    def create(suite="vd54", difference=None):
        r = build(suite=suite, extended=True, difference=difference)
        monkeypatch.setattr(lab.exp, "source", lambda: {"git": lab.FT93})
        pin = lab.replay.run(*r.args)
        r.calls.clear()
        monkeypatch.setattr(lab.exp, "source", lambda: {"git": "a" * 40})
        r.metric = metric
        r.prior = r.out
        r.out = r.root / f"ft113-{suite}"
        r.args = (r.root, suite, r.geom, pin, r.specs)
        r.cli = [str(r.root), suite, r.geom, pin, *r.specs]
        return r

    return create


@pytest.mark.parametrize(
    ("suite", "difference", "different"),
    [("ba1", "risk", True), ("vd54", None, False), ("vd54", "tokens", False)],
)
def test_cli_rebuilds_both_orders_without_overwriting_history(
    sealed, suite, difference, different, capsys
):
    r = sealed(suite, difference)
    original = lab._snapshot(r.prior)
    assert lab.main([*r.cli[:4], *reversed(r.specs)]) == 0
    assert r.calls == [suite, suite]
    files = {p.name: lab.store.locked(p) for p in r.out.iterdir()}
    assert set(files) == {"forward.json", "reverse.json", "index.json"}
    for raw in files.values():
        assert encode(json.loads(raw)) == raw
        assert not any(
            t in raw for t in (b"Nexa", b"fictional-script-", str(r.root).encode())
        )
    pin = sha(files["index.json"])
    captured = capsys.readouterr()
    assert captured.err == "" and captured.out == pin + "\n"
    header = json.loads(files.pop("index.json"))
    prior = json.loads(lab.store.locked(r.prior / "index.json"))
    assert header["schema"] == "nexa-synthetic-ft113-v1"
    assert header["source"]["git"] == "a" * 40
    assert header["source"]["metric"] == lab.exp.digest(Path(metric.__file__))
    assert header["source"]["driver"] == lab.exp.digest(Path(lab.__file__))
    assert header["source"]["ft93"] == prior["source"]
    assert header["ft93_sha256"] == r.args[3] != pin
    assert header["ft93_reports_differ"] == prior["reports_differ"]
    assert header["readers"] == prior["readers"]
    assert header["geometry"] == r.geom and header["bank"] == suite
    assert header["slots"] == (1204 if suite == "ba1" else 240)
    assert header["distinct_pcm"] == 3
    assert header["files"] == {k: sha(v) for k, v in files.items()}
    assert header["divergent"] is (difference is not None)
    assert header["reports_differ"] is different
    assert all(header[k] is flag for k, flag in lab.FLAGS.items())
    for i, direction in enumerate(("forward", "reverse")):
        raw = files[direction + ".json"]
        result = json.loads(raw)
        cell = result["groups"]["all"]["rules"]["families_4"]["a"]
        assert cell["objections"]["negative"] == int(i and different)
        assert cell["semantic"]["matched_complete"] == int(not (i and different))
        assert result["positions"]["a"]["families_4"]["semantic"][
            "matched_complete"
        ] == ([] if i and different else [0])
        assert result["order_sha256"] == prior["order_sha256"]
    unchanged = lab._snapshot(r.out)
    assert lab.main([*r.cli, "--verify", pin]) == 0
    assert capsys.readouterr().out == pin + "\n"
    assert r.calls == [suite] * 4
    with pytest.raises(Invalid, match="ft113_exists"):
        lab.run(*r.args)
    assert lab._snapshot(r.prior) == original and lab._snapshot(r.out) == unchanged


def test_exact_seven_reader_identity_and_pins_are_mandatory(sealed, capsys):
    r = sealed()
    head, specs = r.cli[:4], r.specs
    reasons = (
        "ft113_readers",
        "ft93r_count",
        "ft93r_count",
        "ft93r_name",
        "ft93r_name",
        "ft93r_duplicate",
        "vd54d_pin",
        "ac7_seal",
    )
    for reason, bad in zip(
        reasons,
        (
            specs[:5],
            specs[:-1],
            specs + specs[:1],
            [*specs[:-1], specs[0]],
            [*specs[:-1], "unknown=" + "1" * 64],
            [*specs[:-1], "review-cpu=" + specs[0].split("=")[1]],
            [*specs[:-1], "review-cpu=" + "F" * 64],
            [*specs[:-1], "review-cpu=" + "f" * 64],
        ),
        strict=True,
    ):
        with pytest.raises(Invalid, match=f"^{reason}$"):
            lab.run(*r.args[:-1], bad)
        assert lab.main([*head, *bad]) == 2
    assert lab.main([*head, *specs, "--verify", "0" * 64, "--verify", "1" * 64]) == 2
    for i in [2, 3]:
        assert lab.main([*r.cli[:i], "0" * 64, *r.cli[i + 1 :]]) == 2
    with pytest.raises(Invalid, match="ft113_bank"):
        lab.run(r.root, "../vd54", *r.args[2:])
    captured = capsys.readouterr()
    assert not captured.out and captured.err == "FT113-I invalid\n" * 11
    assert not r.out.exists()


@pytest.mark.parametrize(
    "fault",
    [
        "revision",
        "driver",
        "summary",
        "historical_report",
        "reader",
        "extra",
        "mode",
        "source",
    ],
)
def test_resealed_history_never_reaches_the_metric(sealed, monkeypatch, fault):
    r = sealed()
    monkeypatch.setattr(
        r.metric, "report", lambda *_: pytest.fail("unverified history")
    )
    index = r.prior / "index.json"
    doc = json.loads(index.read_bytes())
    if fault == "revision":
        doc["source"]["git"] = "a" * 40
    elif fault == "driver":
        doc["source"]["replay"] = "f" * 64
    elif fault == "summary":
        doc["readers"]["nano"]["divergent"] += 1
    elif fault == "historical_report":
        path = r.prior / "reverse.json"
        path.write_bytes(encode({"counts": 0}))
        doc["files"][path.name] = sha(path.read_bytes())
    elif fault == "reader":
        path = r.dirs["review-cpu"] / "passes.json"
        data = json.loads(path.read_bytes())
        data["passes"][1].reverse()
        path.write_bytes(encode(data))
        reader = path.with_name("index.json")
        body = json.loads(reader.read_bytes())
        body["files"][path.name] = sha(path.read_bytes())
        reader.write_bytes(encode(body))
        r.specs[-1] = "review-cpu=" + sha(reader.read_bytes())
        doc["readers"]["review-cpu"]["index_sha256"] = sha(reader.read_bytes())
    elif fault == "extra":
        lab.store.publish(r.prior / "extra", b"{}")
    elif fault == "mode":
        (r.prior / "forward.json").chmod(0o644)
    else:
        source = lab.replay._sources(True)
        monkeypatch.setattr(
            lab.replay, "_sources", lambda _: dict(source, metric="0" * 64)
        )
    index.write_bytes(encode(doc))
    reason = {
        "reader": "vd54i_order",
        "mode": "ac7_private",
        "source": "ft113_source",
    }.get(fault, "vd54i_index")
    with pytest.raises(Invalid, match=f"^{reason}$"):
        lab.run(*r.args[:3], sha(index.read_bytes()), r.specs)
    assert not r.out.exists()


@pytest.mark.parametrize("fault", ["metric", "history", "order", "reader", "case"])
def test_drift_before_publication_is_rejected(sealed, monkeypatch, fault):
    r = sealed()
    inventory = lab.replay.base._inventory

    def changed(*args):
        slots, runs, pcm = inventory(*args)
        if len(r.calls) == 2:
            if fault == "metric":
                monkeypatch.setattr(r.metric, "__file__", lab.__file__)
            elif fault == "history":
                (r.prior / "index.json").write_bytes(b"{}")
            elif fault == "case":
                slots[0][0]["split"] = "design"
            elif fault == "order":
                pcm = dict(reversed(list(pcm.items())))
            else:
                (r.dirs["nano"] / "forward.json").write_bytes(b"{}")
        return slots, runs, pcm

    monkeypatch.setattr(lab.replay.base, "_inventory", changed)
    with pytest.raises(Invalid, match="ft113_drift"):
        lab.run(*r.args)
    assert not r.out.exists()


@pytest.mark.parametrize(
    "fault", ["pin", "body", "extra", "late", "history", "symlink", "driver"]
)
def test_verify_is_read_only_and_authenticates_the_last_file(
    sealed, fault, monkeypatch
):
    r = sealed()
    pin = lab.run(*r.args)
    path = r.out / "reverse.json"
    if fault == "pin":
        pin = r.args[3]
    elif fault == "driver":
        monkeypatch.setattr(lab.exp, "source", lambda: {"git": "b" * 40})
    elif fault == "body":
        path.write_bytes(b"{}")
    elif fault == "extra":
        lab.store.publish(r.out / "extra", b"{}")
    elif fault == "symlink":
        path.unlink()
        path.symlink_to(r.out / "forward.json")
    else:
        verify = lab.replay.vd._verify

        def changed(folder, *args):
            verify(folder, *args)
            if folder == r.out:
                (path if fault == "late" else r.prior / "reverse.json").write_bytes(
                    b"{}"
                )

        monkeypatch.setattr(lab.replay.vd, "_verify", changed)
    before = lab._snapshot(r.out) if fault not in ("symlink", "late") else None
    reason = {
        "symlink": "ac7_outside",
        "body": "ac7_seal",
        "late": "ft113_changed",
        "history": "ft113_changed",
    }.get(fault, "vd54i_index")
    with pytest.raises(Invalid, match=f"^{reason}$"):
        lab.run(*r.args, pin)
    if before:
        assert lab._snapshot(r.out) == before


@pytest.mark.parametrize(
    "fault",
    [
        "digest",
        "type",
        "family",
        "flag",
        "key",
        "text",
        "position",
        "boolean",
        "budget",
        "paired",
        "lost",
        "huge",
        "duplicate",
        "descending",
        "list_as_count",
        "count_as_positions",
        "empty",
        "class",
        "foreign_rule",
        "swapped",
    ],
)
def test_no_forged_or_free_text_results(sealed, monkeypatch, fault):
    r = sealed()
    original = metric.report

    def wrong(*args):
        data = original(*args)
        side = data["groups"]["all"]["rules"]["families_2"]["a"]
        pos = data["positions"]["a"]["families_2"]["semantic"]
        match fault:
            case "digest":
                data["order_sha256"] = "f" * 64
            case "type":
                data["slots"] = float(data["slots"])
            case "family":
                data["families"]["review-cpu"] = "nemo"
            case "flag":
                data["physical_actions_measured"] = 0
            case "key":
                data["groups"]["inventada"] = 1
            case "text":
                pos["control"] = history.OFF
            case "position":
                pos["control"] = [data["slots"]]
            case "boolean":
                side["semantic"]["exposed"] = True
            case "budget":
                side["objections"]["negative"] = 3
            case "paired":
                side["paired"]["exposed"]["lost"] += 1
            case "lost":
                data["groups"]["all"]["rules"]["families_2"]["paired"]["semantic"][
                    "risk"
                ]["both"] += 1
            case "huge":
                side["typed"] = 10**200
            case "duplicate":
                pos["control"] = [0, 0]
            case "descending":
                pos["control"] = [78, 101, 120, 97]
            case "list_as_count":
                side["semantic"]["control"] = [0]
            case "count_as_positions":
                pos["control"] = 0
            case "empty":
                data["positions"]["b"] = {}
            case "class":
                pos["scheduled"] = pos.pop("control")
            case "foreign_rule":
                side["families_3"] = 1
            case "swapped":
                pos["matched_complete"] = [1]
        return data

    monkeypatch.setattr(metric, "report", wrong)
    with pytest.raises(Invalid, match="^ft113_report$"):
        lab.run(*r.args)
    assert not r.out.exists()


@pytest.mark.parametrize(
    ("fault", "reason"),
    [
        ("families", "ft113_mutation"),
        ("case", "ft113_mutation"),
        ("wave", "ft113_mutation"),
        ("runs", "ft113_mutation"),
        ("read", "ft113_reads"),
        ("rebind", "ft113_reads"),
    ],
)
def test_inputs_cannot_change_between_passes(sealed, monkeypatch, fault, reason):
    r = sealed()
    original = metric.report
    monkeypatch.setattr(
        lab.replay.consensus, "_FAMILY", dict(lab.replay.consensus._FAMILY)
    )
    calls = []

    def changed(slots, runs, reads):
        calls.append(1)
        data = original(slots, runs, reads)
        match fault:
            case "families":
                data["families"] = lab.replay.consensus._FAMILY
                data["families"]["ctces"] = "cohere"
            case "case":
                slots[0][0]["text"] = history.CONTROL
            case "wave":
                slots[0][1][0] = 0
            case "runs":
                runs["bf"][0]["max_wake_ms"] += 1
            case "read":
                next(iter(reads["q17"].values()))["tokens"] = 9
            case "rebind":
                reads["q17"] = {}
        return data

    monkeypatch.setattr(metric, "report", changed)
    with pytest.raises(Invalid, match=f"^{reason}$"):
        lab.run(*r.args)
    assert calls == [1] and not r.out.exists()


@pytest.mark.parametrize("fault", ["flag", "absent", "divergent"])
def test_parent_flags_are_exact_before_any_score(sealed, monkeypatch, fault):
    r = sealed()
    # Mutate the historical producer and its externally pinned output
    # identically. A stale pin must not be the reason the guard fires.
    outputs = lab.replay._outputs
    index = r.prior / "index.json"
    doc = json.loads(index.read_bytes())
    if fault == "flag":
        doc["production_authorized_by_report"] = 0
    elif fault == "absent":
        del doc["synthetic_only"]
    else:
        doc["divergent"] = 1
    forged = encode(doc)
    index.write_bytes(forged)

    def rebuild(*args):
        return {**outputs(*args), "index.json": forged}

    monkeypatch.setattr(lab.replay, "_outputs", rebuild)
    monkeypatch.setattr(
        metric, "report", lambda *_: pytest.fail("parent flags unchecked")
    )
    with pytest.raises(Invalid, match="^ft113_parent$"):
        lab.run(*r.args[:3], sha(forged), r.specs)
    assert not r.out.exists()


@pytest.mark.parametrize("difference", [None, "tokens", "risk"])
def test_check_repeatability_even_after_a_decoder_difference(
    sealed, monkeypatch, difference
):
    r = sealed(difference=difference)
    original = metric.report
    calls = []

    def changed(*args):
        data = original(*args)
        calls.append(1)
        if len(calls) == (2 if difference is None else 3):
            data["groups"]["all"]["rules"]["families_2"]["a"]["blocked_tail"] += 1
        return data

    monkeypatch.setattr(metric, "report", changed)
    with pytest.raises(Invalid, match="^ft113_repeat$"):
        lab.run(*r.args)
    assert not r.out.exists()


@pytest.mark.parametrize(
    "error", [RuntimeError, ImportError, TypeError, AssertionError]
)
def test_metric_faults_have_one_opaque_cli_error_and_a_distinct_api_code(
    sealed, monkeypatch, capsys, error
):
    r = sealed()

    def fail(*_):
        raise error("fictional-transcript")

    monkeypatch.setattr(metric, "report", fail)
    with pytest.raises(Invalid, match="^ft113_metric_error$"):
        lab.run(*r.args)
    assert lab.main(r.cli) == 2
    captured = capsys.readouterr()
    assert not captured.out and captured.err == "FT113-I invalid\n"
    assert not r.out.exists()


@pytest.mark.parametrize(
    ("link", "reason"), [(False, "ac7_private"), (True, "ac7_outside")]
)
def test_verify_cannot_create_output_or_follow_a_link(sealed, link, reason):
    r = sealed()
    if link:
        r.out.symlink_to(r.prior)
    with pytest.raises(Invalid, match=f"^{reason}$"):
        lab.run(*r.args, r.args[3])
    assert r.out.is_symlink() if link else not r.out.exists()


def test_actual_lexical_difference_reaches_the_cli_without_a_transcript(
    sealed, monkeypatch, capsys
):
    original = history._observed
    variants = dict(
        nemo=history.OFF,
        cohere="Nexa, apagame la luz.",
        qwen="Nexa, apagá la luz de acá.",
        whisper="Nexa, por favor, apagá la luz.",
    )

    def observed(name, pcm, difference):
        data = original(name, pcm, difference)
        for rows in data["passes"]:
            for row in rows:
                if row["key"] == next(iter(pcm)):
                    row["read"]["text"] = variants[lab.replay.consensus._FAMILY[name]]
        return data

    monkeypatch.setattr(history, "_observed", observed)
    r = sealed()
    assert lab.main(r.cli) == 0
    captured = capsys.readouterr()
    assert (
        not captured.err
        and captured.out == sha(lab.store.locked(r.out / "index.json")) + "\n"
    )
    for folder in ("forward.json", "reverse.json"):
        raw = lab.store.locked(r.out / folder)
        assert not any(
            k in raw
            for k in (b"Nexa", b"apagame", b"favor", b"luz", b"fictional-script")
        )
        rules = json.loads(raw)["groups"]["off_literal"]["rules"]
        # Only A's native PCM received the paraphrases. B's extended
        # clip is a different key whose seven readings remain empty.
        for rule in rules.values():
            for side in ("a", "b"):
                assert rule[side]["paired"]["matched_complete"] == dict(
                    gained=int(side == "a"), lost=0, both=0
                )
            assert rule["paired"]["semantic"]["matched_complete"] == dict(
                gained=0, lost=1, both=0
            )
