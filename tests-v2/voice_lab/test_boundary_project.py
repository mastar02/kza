"""EA2-PG with invented captures and mock receipts. No WAVs or models."""

import json
from copy import deepcopy

import pytest

import boundary_project as pg
import test_boundary_decisions as fake
from experiment import Invalid
from hybrid_run import encode, sha

grid = fake.grid
READS = [pg.READS, "1" * 64, "a" * 40]


def _rows(rows):
    return b"".join(map(encode, rows))


def _fixture(root, grid, monkeypatch, fault=None):
    cases, empty = grid
    native, groups, payloads, receipts = {}, {}, {}, {}
    trials = {}
    for k in pg.ARMS:
        events = [dict(r) for r in empty]
        reads, base = [], []
        for i in (0, 1, 2, 3, fake.QUOTE, fake.CORRECTION):
            if i == 2 and k != "f":
                continue
            fake.publish(
                (cases, events, reads, base, None),
                i,
                tail="continued" if k == "b" and i == 1 else "quiet",
                cut=k == "f" and i == fake.QUOTE,
            )
        native[k], groups[k], payloads[k] = events, reads, _rows(reads)
        trials[k] = dict(label="rc38ea2" + k, commit=k * 40, sha256=sha(_rows(events)))
        for mode, suggestion in pg.proof.MODES.items():
            rows = []
            for n, row in enumerate(deepcopy(base)):
                row.update(
                    input_sha256=list(bytes.fromhex(sha(payloads[k]))),
                    suggestion=suggestion,
                    concurrency=4,
                    max_in_flight=min(4, n + 1),
                )
                i = int(row["id"][-4:])
                if (
                    (k in "af" and i in (1, fake.CORRECTION))
                    or (k == "f" and i == 2)
                    or (k == "b" and i == 3)
                ):
                    fake.action(row)
                if k == "f" and i == fake.QUOTE and suggestion == "turn_on":
                    fake.action(row, "on")
                    row["posts"] *= 2
                    row["receipts"] *= 2
                    row["llm_calls"] = 1
                rows.append(row)
            receipts[f"{k}-{mode}.jsonl"] = rows

    # The real EA2-P proof checks frozen reads against WAVs. Here we replace
    # those inputs and the native WAV audit, keeping real G and house pins.
    def checked(path, *inputs):
        assert path == root and list(inputs) == READS
        return cases, native, payloads, groups, dict(trials=trials, report=inputs[1])

    def audit(path, args):
        assert path == root and [r[0] for r in args] == list("abfg")
        return dict(trials=pg.audit.files(path, args)[0])

    monkeypatch.setattr(pg.proof, "checked_inputs", checked)
    monkeypatch.setattr(pg.audit, "evaluate", audit)
    monkeypatch.setattr(pg.exp, "source", lambda: dict(git="0" * 40, dirty=False))
    g = [native["f" if i in (2, fake.QUOTE) else "b"][i] for i in range(pg.score.N)]
    if fault:
        fault(g, receipts, trials)
    capture = _rows(g)
    arm = (*pg.G[:3], sha(capture))
    monkeypatch.setattr(pg, "G", arm)
    (root / f"{arm[1]}.commit").write_text(arm[2] + "\n")
    for suffix in ("a", "b"):
        (root / f"ea2-g-{arm[1]}-{suffix}.jsonl").write_bytes(capture)

    house = root / pg.HOUSE
    house.mkdir()
    files = {"commit": b"b" * 40 + b"\n", "input": (READS[1] + "\n").encode()}
    files.update({k: _rows(receipts[k]) for k in sorted(receipts)})
    for name, data in files.items():
        (house / name).write_bytes(data)
    pins = b"".join(f"{sha(v)}  {k}\n".encode() for k, v in files.items())
    (house / "output.pins").write_bytes(pins)
    return [pg.HOUSE, sha(pins), "b" * 40], arm


def test_pinned_cli_projects_per_case_and_preserves_unpublished_denominators(
    tmp_path, grid, monkeypatch, capsys
):
    house, arm = _fixture(tmp_path, grid, monkeypatch)
    out = tmp_path / "ea2-projection-r2.json"
    args = [
        str(tmp_path),
        str(out),
        "--reads",
        *READS,
        "--house",
        *house,
        "--arm",
        *arm,
    ]
    assert pg.main(args) == 0
    body = out.read_bytes()
    seal = sha(body)
    assert capsys.readouterr().out.strip() == seal
    report = json.loads(body)
    assert body == encode(report)
    assert report["projection_only"] and not report["production_authorized_by_report"]
    assert not any(report["measured_g"].values())
    for token in (
        b"tune-ea2-",
        b"apag",
        b"Respuesta",
        b"max_in_flight",
        b"decision_ms",
    ):
        assert token not in body
    selection = report["selection"]
    expected = ["f" if i in (2, fake.QUOTE) else "b" for i in range(1296)]
    assert selection["sources_sha256"] == sha(encode(expected))
    assert selection["n"] == 1296 and selection["both"] == 1293
    assert (selection["b_only"], selection["f_only"]) == (1, 2)
    assert selection["selected"] == {"b": 1294, "f": 2}
    assert set(report["decisions"]) == set(pg.proof.MODES)
    for mode, result in report["decisions"].items():
        active = int(mode == "turn_on")
        assert result["different_outcomes_on_ties"] == 2
        assert result["off_here"]["n"] == 108
        assert result["overall"]["requests"]["n"] == 648
        assert result["overall"]["controls"]["n"] == 648
        assert result["overall"]["evidence"]["published"] == 6
        assert result["overall"]["risks"]["effect_without_evidence"] == active
        diff = result["vs_a"]
        assert diff["off_here"]["success"] == dict(
            neither=105, gained=2, lost=1, both=0
        )
        assert diff["requests"]["response"]["gained"] == 2
        assert diff["controls"]["effect"]["lost"] == 1
        assert diff["controls"]["effect"]["gained"] == active
        assert diff["controls"]["model_called"]["gained"] == active
        assert diff["risks"]["duplicate"]["gained"] == active
        sub = result["by_profile"]
        assert sub["soft_return"]["vs_a"]["off_here"]["success"]["lost"] == 1
        assert sub["natural"]["overall"]["risks"]["duplicate"] == active
    assert pg.main(args) == 2
    assert pg.main([*args, "--verify", seal]) == 0
    assert pg.main([*args, "--verify", "0" * 64]) == 2
    assert pg.main([*args, "--arm", *arm]) == 2
    assert pg.main([*args, "--verify", seal, "--verify", seal]) == 2
    edited = encode(dict(report, projection_only=False))
    out.write_bytes(edited)
    assert pg.main([*args, "--verify", sha(edited)]) == 2
    assert out.read_bytes() == edited
    out.write_bytes(body)
    (tmp_path / pg.HOUSE / "e-turn_off.jsonl").write_bytes(b"wrong\n")
    assert pg.main([*args, "--verify", seal]) == 2
    assert out.read_bytes() == body


@pytest.mark.parametrize(
    "fault",
    [
        lambda g, r, t: t.pop("d"),
        lambda g, r, t: g.pop(),
        lambda g, r, t: g.reverse(),
        lambda g, r, t: g.__setitem__(0, dict(g[0], vad_sha256="f" * 64)),
        lambda g, r, t: r.pop("c-turn_off.jsonl"),
        lambda g, r, t: r["d-silent.jsonl"][0].update(input_sha256=[0] * 32),
        lambda g, r, t: r["c-silent.jsonl"][0].update(suggestion="turn_off"),
        lambda g, r, t: r["e-silent.jsonl"][0].update(command_tail="continued"),
        lambda g, r, t: r["f-silent.jsonl"].reverse(),
        lambda g, r, t: r["b-silent.jsonl"].pop(),
    ],
)
def test_even_resealed_mixtures_cannot_be_projected(tmp_path, grid, monkeypatch, fault):
    house, arm = _fixture(tmp_path, grid, monkeypatch, fault)
    out = tmp_path / "ea2-projection-r2.json"
    assert (
        pg.main(
            [
                str(tmp_path),
                str(out),
                "--reads",
                *READS,
                "--house",
                *house,
                "--arm",
                *arm,
            ]
        )
        == 2
    )
    assert not out.exists()


@pytest.mark.parametrize(
    "change",
    [
        dict(tail="continued"),
        dict(cut=True),
        dict(cut=0),
        dict(pcm="a" * 64),
        dict(start=23040),
        dict(end=81920),
    ],
)
def test_a_pcm_match_or_boolean_alias_cannot_select_a_different_capture(grid, change):
    cases, native = grid
    base = [dict(r) for r in native]
    fake.publish((cases, base, [], [], None), 0)
    g = deepcopy(base)
    g[0]["clip"].update(change)
    with pytest.raises(Invalid, match="ea2p_unseen"):
        pg.select(base, base, g)
    with pytest.raises(Invalid, match="ea2p_coverage"):
        pg.select(base, base, g[1:])


def test_reject_wrong_roots_and_commit_pins_before_loading(tmp_path, monkeypatch):
    out = tmp_path / "ea2-projection-r2.json"
    house = [pg.HOUSE, "b" * 64, "c" * 40]
    monkeypatch.setattr(pg, "project", lambda *a: pytest.fail("unexpected reads"))
    alias = tmp_path / "ea2-projection-alias.json"
    alias.symlink_to(out)
    for path in (out.parent.parent / out.name, tmp_path / "wrong.json", alias):
        with pytest.raises(Invalid, match="ea2p_paths"):
            pg.run(tmp_path, READS, house, pg.G, path)
    for pos in range(4):
        arm = list(pg.G)
        arm[pos] = "0" * len(arm[pos])
        with pytest.raises(Invalid, match="ea2p_arm"):
            pg.run(tmp_path, READS, house, arm, out)
    for bad in (house, [pg.READS, "1", "a" * 40], [pg.READS, "1" * 64, "../input"]):
        with pytest.raises(Invalid, match="ea2p_args"):
            pg.run(tmp_path, bad, house, pg.G, out)


@pytest.mark.parametrize("part", ["commit", "a", "b"])
def test_g_commit_and_both_pinned_replicas_are_mandatory(
    tmp_path, grid, monkeypatch, part
):
    house, arm = _fixture(tmp_path, grid, monkeypatch)
    path = f"{arm[1]}.commit" if part == "commit" else f"ea2-g-{arm[1]}-{part}.jsonl"
    (tmp_path / path).write_bytes(b"changed\n")
    out = tmp_path / "ea2-projection-r2.json"
    with pytest.raises(Invalid, match="ea2_(pin|ref)"):
        pg.run(tmp_path, READS, house, arm, out)
    assert not out.exists()


def test_wrong_asr_seal_exits_before_parsing_or_printing_inputs(
    tmp_path, monkeypatch, capsys
):
    path = tmp_path / ("ea2-reads-" + pg.READS)
    path.mkdir()
    (path / "report.json").write_text("synthetic-marker")
    out = tmp_path / "ea2-projection-r2.json"
    monkeypatch.setattr(pg.exp, "source", lambda: {})
    house = [pg.HOUSE, "b" * 64, "c" * 40]
    args = [
        str(tmp_path),
        str(out),
        "--reads",
        *READS,
        "--house",
        *house,
        "--arm",
        *pg.G,
    ]
    assert pg.main(args) == 2
    assert capsys.readouterr().out.strip() == "ea2_meta"
    assert not out.exists()
