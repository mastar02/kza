"""KS2 report binding with programmed doubles, never actual recognizers."""

import json
import sys
from types import SimpleNamespace

import pytest

import speaker_report as report
from experiment import Invalid
from hybrid_run import encode, sha


def seal(folder):
    contents = b""
    for key in ["commit", "input", *sorted(f.name for f in folder.glob("*.jsonl"))]:
        contents += f"{sha((folder/key).read_bytes())}  {key}\n".encode()
    (folder / "output.pins").write_bytes(contents)
    return sha(contents)


@pytest.fixture
def runs(tmp_path, monkeypatch):
    root = tmp_path.resolve()
    pin = "f" * 64
    cases = {"a": {}, "b": {}}
    events = {
        arm: [dict(id="a", clips=[]), dict(id="b", clips=[{}])] for arm in report.ARMS
    }
    columns = {arm: encode(dict(id="b", clip=0, arm=arm)) for arm in report.ARMS}
    context = dict(
        schema="nexa-ks2-reads-v1",
        synthetic_only=True,
        production_authorized_by_report=False,
        files={key: sha(v) for key, v in columns.items()},
        source=dict(git="d" * 40),
    )
    homes = {}
    for k, producer in report.BRAINS.items():
        path = root / ("rc40ks2-" + k)
        path.mkdir()
        (path / "commit").write_text(producer + "\n")
        (path / "input").write_text(pin + "\n")
        for arm, body in columns.items():
            for mode, suggestion in report.proof.MODES.items():
                row = dict(
                    id="b",
                    clip=0,
                    concurrency=4,
                    input_sha256=list(bytes.fromhex(sha(body))),
                    suggestion=suggestion,
                )
                (path / f"{arm}-{mode}.jsonl").write_bytes(encode(row))
        homes[k] = [path.name, seal(path)]

    def verify(base, folder, capture, reference):
        assert (
            base == root
            and folder == root / "ks2-read"
            and capture == ("rc40ks2a1", "e" * 64)
        )
        assert reference == pin
        return cases, events, columns, context

    def validate(manifest, observed, reads, receipts, *, profile):
        assert (
            list(manifest) == list(observed) == ["a", "b"]
            and not observed["a"]["clips"]
        )
        assert list(reads) == list(receipts) == [("b", 0)]
        assert profile == (4, receipts["b", 0]["suggestion"])
        return dict(n=2, arm=reads["b", 0]["arm"], mode=profile[1])

    def compare(groups):
        assert list(groups) == list(report.BRAINS)
        assert all(
            d == dict(n=2, arm=k, mode=report.proof.MODES[m])
            for group in groups.values()
            for k in report.ARMS
            for m, d in group[k].items()
        )
        return dict(verified=True)

    monkeypatch.setattr(report, "source", lambda: context["source"])
    for name, fn in [
        ("speaker_reads", dict(load_verified=verify)),
        ("speaker_score", dict(summarize=validate)),
        ("speaker_diff", dict(compare=compare)),
    ]:
        monkeypatch.setitem(sys.modules, name, SimpleNamespace(**fn))
    return root, "ks2-report-x", ["rc40ks2a1", "e" * 64], ["ks2-read", pin], homes


def test_full_matrix_is_recomputed_and_only_the_seal_is_printed(runs, capsys):
    root, label, capture, reader, homes = runs
    argv = [
        str(root),
        label,
        "--capture",
        *capture,
        "--reader",
        *reader,
        "--before",
        *homes["before"],
        "--after",
        *homes["after"],
    ]
    assert report.main(argv) == 0
    path = root / (label + ".json")
    data = path.read_bytes()
    pin = sha(data)
    assert capsys.readouterr().out == pin + "\n"
    doc = json.loads(data)
    assert (
        len(doc["reports"]) == 2
        and doc["synthetic_only"]
        and not doc["production_authorized_by_report"]
    )
    assert (
        sum(
            len(arms)
            for version in doc["reports"].values()
            for arms in version.values()
        )
        == 12
    )
    assert report.main(argv) == 2 and capsys.readouterr().out == "KS2 rejected\n"
    assert report.main(argv + ["--verify", pin]) == 0
    assert capsys.readouterr().out == pin + "\n"
    path.write_bytes(data + b" ")
    assert report.main(argv + ["--verify", sha(path.read_bytes())]) == 2
    assert capsys.readouterr().out == "KS2 rejected\n"


@pytest.mark.parametrize(
    "fault",
    [
        "version",
        "extra",
        "foreign",
        "suggestion",
        "concurrency",
        "id",
        "index",
        "duplicate",
        "order",
        "alias",
        "link",
        "pin",
    ],
)
def test_inner_mutations_fail_even_with_a_resealed_directory(runs, fault):
    root, label, _, _, homes = runs
    home = homes["after"]
    path = root / home[0]
    f = path / "cur-turn_off.jsonl"
    row = json.loads(f.read_bytes())
    if fault == "version":
        (path / "commit").write_text(report.BRAINS["before"] + "\n")
    elif fault == "extra":
        (path / "unexpected").touch()
    elif fault == "foreign":
        (path / "input").write_text("b" * 64 + "\n")
    elif fault == "duplicate":
        f.write_bytes(f.read_bytes() * 2)
    elif fault == "order":
        f.write_bytes((path / "h90-turn_off.jsonl").read_bytes())
    elif fault == "alias":
        f.rename(root / "old")
        f.symlink_to(root / "old")
    elif fault == "link":
        (root / "copy").hardlink_to(f)
    else:
        key, value = {
            "suggestion": ("suggestion", None),
            "concurrency": ("concurrency", True),
            "id": ("id", "a"),
            "index": ("clip", False),
            "pin": ("input_sha256", [0] * 32),
        }[fault]
        row[key] = value
        f.write_bytes(encode(row))
    home[1] = seal(path)
    with pytest.raises(Invalid):
        report.run(*runs)
    assert not (root / (label + ".json")).exists()


def test_changes_during_adjudication_leave_no_certificate(runs, monkeypatch):
    root, label, _, _, homes = runs

    def change(groups):
        (root / homes["before"][0] / "h90-silent.jsonl").write_bytes(b"{}\n")
        return {}

    monkeypatch.setattr(sys.modules["speaker_diff"], "compare", change)
    with pytest.raises(Invalid):
        report.run(*runs)
    assert not (root / (label + ".json")).exists()


@pytest.mark.parametrize("fault", ["tag", "schema", "synthetic", "authorized"])
def test_rejects_an_unexpected_capture_or_reader_identity(runs, monkeypatch, fault):
    root, label, capture, _, _ = runs
    loader = sys.modules["speaker_reads"]
    original = loader.load_verified

    def changes(*args):
        got = original(*args)
        key, value = {
            "schema": ("schema", "other"),
            "synthetic": ("synthetic_only", 1),
            "authorized": ("production_authorized_by_report", True),
        }[fault]
        got[-1][key] = value
        return got

    if fault == "tag":
        capture[0] = "../rc40ks2a1"
    else:
        monkeypatch.setattr(loader, "load_verified", changes)
    with pytest.raises(Invalid):
        report.run(*runs)
    assert not (root / (label + ".json")).exists()


@pytest.mark.parametrize(
    "error,rc,reason",
    [
        (ImportError, 3, "unavailable"),
        (TypeError, 4, "internal error"),
        (Invalid, 2, "rejected"),
    ],
)
def test_cli_returns_distinct_fixed_failures(
    runs, monkeypatch, capsys, error, rc, reason
):
    root, label, capture, reader, homes = runs

    def fail(groups):
        raise error("do not report me")

    monkeypatch.setattr(sys.modules["speaker_diff"], "compare", fail)
    argv = [
        str(root),
        label,
        "--capture",
        *capture,
        "--reader",
        *reader,
        "--before",
        *homes["before"],
        "--after",
        *homes["after"],
    ]
    assert report.main(argv) == rc
    output = capsys.readouterr()
    assert output.out == f"KS2 {reason}\n" and output.err == ""
    assert not (root / (label + ".json")).exists()
