"""Fail at each publication boundary without exposing partial artefacts."""

import json
from pathlib import Path

import experiment as exp
import paired_brain as lab
import pytest


@pytest.fixture
def publication(monkeypatch, tmp_path):
    output = tmp_path / "result"
    monkeypatch.setattr(lab, "arguments", lambda argv: None)

    def reserve(_args):
        output.mkdir(mode=0o700)
        return output

    monkeypatch.setattr(lab.frozen, "prepare", reserve)
    return output


def stage(work):
    (work / "decisions.jsonl").write_text("fixture-only text")
    (work / "receipts.jsonl").write_text("fixture-only text")
    return {"artifacts": {}}


def check_failure(output, code, kind, capsys):
    assert code == 2
    assert [p.name for p in output.iterdir()] == ["run.json"]
    raw = (output / "run.json").read_text()
    log = capsys.readouterr()
    assert all("fixture-only" not in item for item in (raw, log.out, log.err))
    report = json.loads(raw)
    assert report["state"] == "error" and report["error_kind"] == kind
    assert not set(report).intersection({"artifacts", "profiles", "steps", "protocol"})
    assert not report["production_authorized_by_report"]


@pytest.mark.parametrize(
    "cause", [ValueError, KeyError, TypeError, IndexError, AttributeError, exp.Invalid]
)
def test_failure_has_only_an_error_class_not_its_message(
    publication, monkeypatch, cause, capsys
):
    def execute(_args, work):
        stage(work)
        raise cause("fixture-only note")

    monkeypatch.setattr(lab, "execute", execute)
    check_failure(publication, lab.main([]), cause.__name__, capsys)


@pytest.mark.parametrize("cause", [ZeroDivisionError, AssertionError, StopIteration])
def test_unknown_evaluation_errors_keep_the_report_bounded(
    publication, monkeypatch, cause, capsys
):
    def execute(_args, work):
        stage(work)
        raise cause("fixture-only failure")

    monkeypatch.setattr(lab, "execute", execute)
    check_failure(publication, lab.main([]), "Unexpected", capsys)
    report = json.loads((publication / "run.json").read_text())
    assert report["error_stage"] == "evaluation"
    assert report["error"] == "processing_error"


def test_bad_serialization_never_publishes_a_truncated_json(
    publication, monkeypatch, capsys
):
    def execute(_args, work):
        return stage(work) | {"profiles": {"fixture-only": float("nan")}}

    monkeypatch.setattr(lab, "execute", execute)
    check_failure(publication, lab.main([]), "ValueError", capsys)


@pytest.mark.parametrize("fail", [False, True])
def test_publication_is_a_single_directory_move(publication, monkeypatch, fail, capsys):
    seen = []
    original = Path.rename

    def rename(self, destination):
        target = Path(destination)
        if target == publication or target.parent == publication:
            seen.append(target)
            if fail and (
                (self.is_dir() and (self / "decisions.jsonl").exists())
                or len(seen) == 2
                and not self.is_dir()
            ):
                raise OSError("fixture-only note")
            if self.is_dir():
                report = exp.read_json(self / "run.json")
                assert not list(publication.iterdir())
                assert (self / "decisions.jsonl").exists() is (
                    report["state"] == "complete"
                )
        return original(self, destination)

    monkeypatch.setattr(Path, "rename", rename)
    monkeypatch.setattr(lab, "execute", lambda args, work: stage(work))
    code = lab.main([])
    if fail:
        check_failure(publication, code, "OSError", capsys)
        assert seen == [publication, publication]
    else:
        assert code == 0 and seen == [publication]
        assert exp.read_json(publication / "run.json")["state"] == "complete"
    assert list(publication.parent.iterdir()) == [publication]


def test_storage_failure_during_both_publications_never_exposes_files(
    publication, monkeypatch, capsys
):
    def broken(self, destination):
        raise OSError("fixture-only filesystem")

    monkeypatch.setattr(Path, "rename", broken)
    monkeypatch.setattr(lab, "execute", lambda args, work: stage(work))
    assert lab.main([]) == 2
    log = capsys.readouterr()
    assert "fixture-only" not in log.err + log.out
    assert not list(publication.iterdir())
    assert list(publication.parent.iterdir()) == [publication]


def test_do_not_overwrite_a_replaced_output_directory(publication, monkeypatch):
    def execute(args, work):
        publication.rename(publication.with_name("previous"))
        publication.mkdir()
        return stage(work)

    monkeypatch.setattr(lab, "execute", execute)
    assert lab.main([]) == 2
    assert not list(publication.iterdir())
