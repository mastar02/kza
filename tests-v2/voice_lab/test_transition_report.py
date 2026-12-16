"""TR1 bindings with a synthetic empty publication and a stateful one."""

import json
import sys
from types import SimpleNamespace

import pytest

import transition_report as tr
from experiment import Invalid
from hybrid_run import encode, sha
from transition_score import INITIALS


def seal(path):
    files = ["commit", "input", *sorted(f.name for f in path.glob("*.jsonl"))]
    body = "".join(f"{sha((path/n).read_bytes())}  {n}\n" for n in files).encode()
    (path / "output.pins").write_bytes(body)
    return sha(body)


@pytest.fixture
def lab(tmp_path, monkeypatch):
    root = tmp_path.resolve()
    reads = root / tr.READER
    reads.mkdir(mode=0o700)
    columns = {
        arm: encode(dict(id="b", clip=0, arm=arm, text="private-canary"))
        for arm in tr.ARMS
    }
    meta = dict(label=tr.CAPTURE[0], seal=tr.CAPTURE[1])
    context = dict(
        schema="nexa-ks2-reads-v1",
        synthetic_only=True,
        production_authorized_by_report=False,
        capture=meta,
        manifest=tr.ks.MANIFEST,
        source=dict(git=tr.PRODUCER),
        signals=2,
        files={a: sha(body) for a, body in columns.items()},
    )
    for name, body in {
        **{f"{a}.jsonl": v for a, v in columns.items()},
        tr.ks.REPORT: encode(context),
    }.items():
        p = reads / name
        p.write_bytes(body)
        p.chmod(0o600)
    monkeypatch.setattr(tr, "SEAL", sha(encode(context)))
    data = {a: [dict(id="a", clips=[]), dict(id="b", clips=[{}])] for a in tr.ARMS}

    def inputs(base, cap):
        assert (base, cap) == (root, tr.CAPTURE)
        return root, {"a": {}, "b": {}}, data, meta

    monkeypatch.setattr(tr.ks, "_inputs", inputs)
    monkeypatch.setattr(
        tr.reads, "compare", lambda *args, inputs: (inputs, dict(signals=2))
    )
    monkeypatch.setattr(tr, "source", lambda: dict(git="e" * 40))
    homes = {}
    for name, head in zip(tr.VERSIONS, ("a" * 40, "b" * 40), strict=True):
        path = root / ("rc40trks-" + name)
        path.mkdir()
        (path / "commit").write_text(head + "\n")
        (path / "input").write_text(tr.SEAL + "\n")
        for arm, body in columns.items():
            for initial in INITIALS:
                for mode, suggestion in tr.proof.MODES.items():
                    r = dict(
                        id="b",
                        clip=0,
                        concurrency=4,
                        suggestion=suggestion,
                        input_sha256=list(bytes.fromhex(sha(body))),
                        initial=initial,
                    )
                    (path / f"{initial}-{arm}-{mode}.jsonl").write_bytes(encode(r))
        homes[name] = [path.name, head, seal(path)]

    def score(cases, native, reads, receipts, *, initial, profile):
        assert list(cases) == list(native) == ["a", "b"] and native["a"]["clips"] == []
        assert list(receipts) == list(reads) == [("b", 0)]
        row = receipts["b", 0]
        if initial != row["initial"]:
            raise ValueError("wrong state")
        assert profile == (4, row["suggestion"])
        return dict(
            n=len(cases), arm=reads["b", 0]["arm"], initial=initial, mode=profile[1]
        )

    monkeypatch.setitem(
        sys.modules,
        "transition_score",
        SimpleNamespace(INITIALS=INITIALS, summarize=score),
    )
    monkeypatch.setitem(
        sys.modules,
        "transition_diff",
        SimpleNamespace(compare=lambda groups: {"verified": True}),
    )
    return root, "tr1-report-demo", homes


def test_full_product_includes_misses_and_repeats_without_overwriting(lab, capsys):
    root, label, homes = lab
    args = [str(root), label, "--before", *homes["before"], "--after", *homes["after"]]
    assert tr.main(args) == 0
    f = root / (label + ".json")
    data = f.read_bytes()
    assert capsys.readouterr().out == sha(data) + "\n"
    assert f.stat().st_mode & 0o777 == 0o600 and b"private-canary" not in data
    output = json.loads(data)
    assert output["production_authorized_by_report"] is False
    assert output["synthetic_only"] is True
    assert output["differences"] == {"verified": True}
    for version in tr.VERSIONS:
        for arm in tr.ARMS:
            for initial in INITIALS:
                for mode, suggestion in tr.proof.MODES.items():
                    assert output["reports"][version][arm][initial][mode] == dict(
                        n=2, arm=arm, initial=initial, mode=suggestion
                    )
    assert tr.main(args + ["--verify", sha(data)]) == 0
    assert tr.main(args + ["--verify", "a" * 64]) == 2
    assert tr.main(args) == 2
    assert f.read_bytes() == data


@pytest.mark.parametrize(
    "fault",
    [
        "source",
        "column",
        "read_mode",
        "capture",
        "reader",
        "inventory",
        "link",
        "stamp",
        "commit",
        "extra",
        "ordinal",
        "id",
        "suggestion",
        "threads",
        "cross_arm",
        "state",
        "alias",
        "existing",
        "missing",
        "traversal",
    ],
)
def test_reject_even_if_the_outer_receipt_seal_was_refreshed(lab, monkeypatch, fault):
    root, label, homes = lab
    entry = homes["before"]
    folder = root / entry[0]
    path = folder / "on_off-h90-silent.jsonl"
    rd = root / tr.READER
    out = root / (label + ".json")
    if fault == "source":
        (rd / tr.ks.REPORT).write_bytes(b"{}")
    elif fault == "column":
        (rd / "cur.jsonl").write_bytes((rd / "h90.jsonl").read_bytes())
    elif fault == "read_mode":
        (rd / "cur.jsonl").chmod(0o644)
    elif fault == "capture":
        old = tr.ks._inputs
        monkeypatch.setattr(tr.ks, "_inputs", lambda *args: (*old(*args)[:3], {}))
    elif fault == "reader":
        (folder / "input").write_text("c" * 64 + "\n")
    elif fault == "inventory":
        (rd / "extra").touch()
    elif fault == "link":
        (root / "copy").hardlink_to(path)
    elif fault == "stamp":
        entry[2] = "c" * 64
    elif fault == "commit":
        (folder / "commit").write_text("d" * 40 + "\n")
    elif fault == "extra":
        (folder / "extra").touch()
    elif fault == "alias":
        homes["after"] = entry
    elif fault == "existing":
        out.symlink_to(root / "absent")
    elif fault == "missing":
        path.unlink()
    elif fault == "traversal":
        entry[0] = "../candidate"
    else:
        row = json.loads(path.read_bytes())
        key, value = {
            "ordinal": ("clip", 1),
            "id": ("id", "c"),
            "suggestion": ("suggestion", "turn_on"),
            "threads": ("concurrency", 8),
            "cross_arm": ("input_sha256", [0] * 32),
            "state": ("initial", "on_on"),
        }[fault]
        row[key] = value
        path.write_bytes(encode(row))
    if fault != "stamp":
        entry[2] = seal(folder)
    with pytest.raises((Invalid, ValueError)):
        tr.run(*lab)
    assert not out.exists()


def test_mutation_during_comparison_leaves_no_certificate(lab, monkeypatch):
    root, label, homes = lab

    def change(reports):
        (root / homes["after"][0] / "off_on-cur-turn_on.jsonl").write_bytes(b"{}\n")

    monkeypatch.setattr(sys.modules["transition_diff"], "compare", change)
    with pytest.raises(Invalid):
        tr.run(*lab)
    assert not (root / (label + ".json")).exists()


def test_cli_does_not_echo_untrusted_input(lab, monkeypatch, capsys):
    root, label, homes = lab

    def fail(*args):
        raise ValueError("private-canary")

    monkeypatch.setattr(tr, "run", fail)
    assert (
        tr.main(
            [str(root), label, "--before", *homes["before"], "--after", *homes["after"]]
        )
        == 2
    )
    assert capsys.readouterr().out == "TR1 rejected\n"
