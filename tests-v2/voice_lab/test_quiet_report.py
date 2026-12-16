"""QD9-P. Synthetic reader double with real inventory, receipt and scoring checks."""

import json
from types import SimpleNamespace

import pytest

import quiet_report as r
import test_quiet_decisions as toy
from hybrid_run import encode, sha

grid = toy.grid
SOURCE = "1" * 40
OFF = "tune-70-001-93"
QUOTE = "guard-70-007-93"


def pins(d):
    names = ["commit", "input", *sorted(p.name for p in d.house.glob("*.jsonl"))]
    raw = "".join(
        f"{sha((d.house/name).read_bytes())}  {name}\n" for name in names
    ).encode()
    (d.house / "output.pins").write_bytes(raw)
    d.pin = sha(raw)


@pytest.fixture
def lab(tmp_path, monkeypatch, grid):
    root = tmp_path.resolve()
    d = SimpleNamespace(
        root=root,
        out=root / "report.json",
        directory=root / "reads",
        house=root / "house",
        calls=0,
    )
    d.directory.mkdir()
    d.house.mkdir()
    d.arms = [[v, f"rc38qd{i}r1", v * 40, v * 64] for i, v in enumerate("ab", 7)]
    matrix = toy.batch(grid)
    for v in "ab":
        toy.publish(matrix, v, OFF)
    toy.publish(matrix, "b", QUOTE)
    cases, events, d.reads, records, files = toy.seal(matrix)
    report = dict(
        source=dict(git=SOURCE),
        order=list(events),
        files=files,
        arms={k: dict(label=name, commit=c, seal=s) for k, name, c, s in d.arms},
    )
    (d.directory / "report.json").write_bytes(encode(report))
    d.seal = sha(encode(report))
    (d.house / "commit").write_text(SOURCE + "\n")
    (d.house / "input").write_text(d.seal + "\n")
    for v, column in records.items():
        for mode, suggestion in r.proof.MODES.items():
            lines = []
            for (key, i), record in column.items():
                row = record | dict(suggestion=suggestion)
                if key == QUOTE and mode == "turn_on":
                    binding = dict(reads=d.reads[v], reads_sha256=files[v])
                    row = toy.turn(binding, key, i, mode, "on", llm_calls=1)
                lines.append(json.dumps(row, ensure_ascii=False) + "\n")
            (d.house / f"{v}-{mode}.jsonl").write_text("".join(lines))
    pins(d)

    def verified(root, directory, arms, seal):
        assert root == d.root and directory == d.directory and arms == d.arms
        d.calls += 1
        r.require(sha((directory / "report.json").read_bytes()) == seal, "reader_pin")
        return cases, events, d.reads, report

    monkeypatch.setattr(r.quiet_reads, "verified", verified)
    monkeypatch.setattr(r.exp, "source", lambda: dict(git="e" * 40, dirty=False))
    yield d


def args(d):
    return [
        str(d.root),
        str(d.out),
        "--reads",
        str(d.directory),
        d.seal,
        "--house",
        str(d.house),
        d.pin,
        *[token for arm in d.arms for token in ["--arm", *arm]],
    ]


def test_cli_all_profiles_on_same_grid_and_exact_recomputation(lab, capsys):
    d = lab
    assert r.main(args(d)) == 0
    raw = d.out.read_bytes()
    digest = sha(raw)
    assert capsys.readouterr().out == digest + "\n"
    assert d.calls == 2 and d.out.stat().st_mode & 0o077 == 0
    report = json.loads(raw)
    assert raw == encode(report) and report["producer"] == SOURCE
    assert report["reads_sha256"] == d.seal and report["receipts_sha256"] == d.pin
    assert set(report["decisions"]) == set(r.proof.MODES)
    assert (
        OFF.encode() not in raw and QUOTE.encode() not in raw and b"Listo." not in raw
    )
    for name, summary in report["decisions"].items():
        assert name == summary["suggestion"] and summary["concurrency"] == 4
        for version in summary["versions"].values():
            for treatment in version.values():
                assert [
                    treatment[k]["n"] for k in ("all", "request", "control", "empty")
                ] == [204, 100, 100, 4]
            assert version["tone"]["source/off"]["first_full_hit"] == 1
            assert version["tone"]["request"]["missing"] == 99
        changed = summary["changes"]["b_vs_a"]["tone"]["source/quote"]["gained"]
        assert changed.get("control_effect", 0) == int(name == "turn_on")
    assert r.main([*args(d), "--verify", digest]) == 0 and d.calls == 4
    assert d.out.read_bytes() == raw
    assert r.main(args(d)) == 2 and d.out.read_bytes() == raw


@pytest.mark.parametrize(
    "fault",
    (
        "producer input read_pin receipt_pin missing extra order no_lf symlink hardlink "
        "wrong_scenario wrong_column reversed duplicate empty no_reads concurrency repeat"
    ).split(),
)
def test_resealed_or_mixed_artifacts_abort_without_output(lab, capsys, fault):
    d = lab
    p = d.house / "b-silent.jsonl"
    body = p.read_bytes()
    if fault == "producer":
        (d.house / "commit").write_text("2" * 40 + "\n")
    elif fault == "input":
        (d.house / "input").write_text("0" * 64 + "\n")
    elif fault == "read_pin":
        d.seal = "c" * 64
    elif fault == "missing":
        p.unlink()
    elif fault == "extra":
        (d.house / "extra").write_bytes(body)
    elif fault in ("symlink", "hardlink"):
        alias = d.root / "alias"
        p.rename(alias)
        if fault == "symlink":
            p.symlink_to(alias)
        else:
            p.hardlink_to(alias)
    elif fault == "wrong_scenario":
        p.write_bytes((d.house / "b-turn_on.jsonl").read_bytes())
    elif fault == "wrong_column":
        p.write_bytes((d.house / "a-silent.jsonl").read_bytes())
    elif fault == "reversed":
        p.write_bytes(b"".join(reversed(body.splitlines(keepends=True))))
    elif fault == "duplicate":
        p.write_bytes(body.replace(b"{", b'{"id":"hidden",', 1))
    elif fault == "empty":
        p.write_bytes(b"")
    elif fault == "no_reads":
        d.reads["a"].clear()
    elif fault == "concurrency":
        p.write_bytes(body.replace(b'"concurrency": 4', b'"concurrency": 1'))
    elif fault == "repeat":
        d.arms[1][0] = "a"
    pins(d)
    if fault == "receipt_pin":
        p.write_text("never print this")
    if fault in ("order", "no_lf"):
        pinfile = d.house / "output.pins"
        raw = pinfile.read_bytes()
        raw = (
            raw[:-1]
            if fault == "no_lf"
            else b"".join(reversed(raw.splitlines(keepends=True)))
        )
        pinfile.write_bytes(raw)
        d.pin = sha(raw)
    assert r.main(args(d)) == 2 and not d.out.exists()
    assert capsys.readouterr().out == "qd9_report_failed\n"


def test_late_change_and_forged_output_digest_never_publish(lab, monkeypatch):
    d = lab
    d.out.write_bytes(b"{}\n")
    assert r.main([*args(d), "--verify", sha(d.out.read_bytes())]) == 2
    assert d.out.read_bytes() == b"{}\n"
    d.out.unlink()
    score = r._score

    def change(*args):
        raw = score(*args)
        (d.house / "input").write_bytes(b"late")
        return raw

    monkeypatch.setattr(r, "_score", change)
    assert r.main(args(d)) == 2 and not d.out.exists()
