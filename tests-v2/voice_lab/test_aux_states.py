"""SV2-B. Artificial sealed matrices only, no models or recordings."""

from copy import deepcopy
import json
import sys
from types import SimpleNamespace

import pytest

import aux_states as sv
from experiment import Invalid
from hybrid_run import encode, sha
from test_modal_score import bank as modal_bank
from test_transition_report import seal
from test_transition_score import bank, trial


def _run(tmp_path, monkeypatch, suite):
    root = tmp_path.resolve()
    fixture = sv.tr._ks2() if suite == "ks2" else sv.modal.FIXTURE
    template = bank() if suite == "ks2" else modal_bank()
    manifest = template[0]
    subset = {c["item"]: k for k, c in list(manifest.items())[:72:3]}
    literal = subset[0 if suite == "ks2" else 6]
    variants, houses = [], []
    for candidate in (False, True):
        events, columns, files = {}, {}, {}
        for arm in sv.tr.ARMS:
            for initial in sv.score.INITIALS:
                batch = deepcopy(template)
                for k in subset.values():
                    changed = k == literal and arm == "h90"
                    denied = changed and not candidate
                    trial(
                        batch,
                        k,
                        initial,
                        label="none" if denied else None,
                        secondary=arm == "h90",
                    )
                    # LQ1 gains a lexical exposure on a control that the
                    # simulator still vetoes. It must block independently.
                    exposed = (
                        suite == "lq1"
                        and candidate
                        and arm == "h90"
                        and k == subset[12]
                    )
                    if denied or exposed:
                        text = "private-canary" if denied else "Nexa, apagá la luz"
                        batch[1][k]["clips"][0]["shadow"] = text
                        batch[2][k, 0]["shadow"] = text
                events[arm] = list(batch[1].values())
                body = columns[arm] = b"".join(map(encode, batch[2].values()))
                for mode, proposal in sv.proof.MODES.items():
                    files[f"{initial}-{arm}-{mode}.jsonl"] = b"".join(
                        encode(
                            dict(
                                r,
                                input_sha256=list(bytes.fromhex(sha(body))),
                                suggestion=proposal,
                            )
                        )
                        for r in batch[3].values()
                    )
        variants.append((manifest, events, columns))
        houses.append(files)
    report = dict(
        schema="nexa-sv2-reads-v1",
        suite=suite,
        synthetic_only=True,
        production_authorized_by_report=False,
        source={"git": "b" * 40},
        files=sv._hashes(variants[1][2]),
        baseline=dict(
            reader=fixture.reader,
            producer=fixture.producer,
            manifest=fixture.manifest,
            capture=list(fixture.capture),
            seal=fixture.seal,
            files=sv._hashes(variants[0][2]),
        ),
    )
    reader = ("sv2-" + suite + "-rc40sv2r1", sha(encode(report)))
    baseline, other = sv.BASE[suite][0], "rc40sv2" + suite[:2] + "1"
    pins = {}
    for name, pin, files in zip(
        (baseline, other), (fixture.seal, reader[1]), houses, strict=True
    ):
        folder = root / name
        folder.mkdir()
        (folder / "commit").write_text(sv.BRAIN + "\n")
        (folder / "input").write_text(pin + "\n")
        for file, data in files.items():
            (folder / file).write_bytes(data)
        pins[name] = seal(folder)

    def load(base, out, bank_name, digest):
        assert (base, out, bank_name, digest) == (
            root,
            root / reader[0],
            suite,
            reader[1],
        )
        return (*variants[1], report)

    def frozen(base, spec):
        assert (base, spec) == (root, fixture)
        return variants[0]

    monkeypatch.setitem(sv.BASE, suite, (baseline, pins[baseline]))
    monkeypatch.setattr(sv.tr, "_frozen", frozen)
    monkeypatch.setattr(sv, "source", lambda: dict(git="a" * 40))
    monkeypatch.setitem(sys.modules, "aux_tempo", SimpleNamespace(load_verified=load))
    args = [
        str(root),
        "sv2-report-" + suite + "-r1",
        "--suite",
        suite,
        "--reader",
        *reader,
        "--house",
        other,
        pins[other],
    ]
    return args, literal


@pytest.mark.parametrize(("suite", "n", "queries"), [("ks2", 108, 18), ("lq1", 144, 0)])
def test_full_banks_with_real_evaluators_and_24_paired_cells(
    tmp_path, monkeypatch, capsys, suite, n, queries
):
    args, literal = _run(tmp_path, monkeypatch, suite)
    assert sv.main(args) == 0
    out = tmp_path / (args[1] + ".json")
    raw = out.read_bytes()
    pin = sha(raw)
    assert capsys.readouterr() == (pin + "\n", "")
    assert out.stat().st_mode & 0o777 == 0o600
    assert b"private-canary" not in raw and b'"reply":' not in raw
    data = json.loads(raw)
    assert (
        data["production_authorized_by_report"] is False
        and data["synthetic_only"] is True
    )
    assert data["rejected"] is (suite == "lq1")
    assert data["rejected_by_arm"] == {"cur": False, "h90": suite == "lq1"}
    assert bool(data["secondary_text"]["h90"]["blocked_by"]) is (suite == "lq1")
    assert data["any_first_full_gain"] == {
        "cur": False,
        "h90": True,
    }
    for arm, expected in (("cur", []), ("h90", [literal])):
        contrast = data["differences"]["before_to_after"][arm]
        assert not contrast["rejected"]
        for initial in sv.score.INITIALS:
            for mode in sv.proof.MODES:
                cell = contrast["initials"][initial]["modes"][mode]
                report = data["reports"]["after"][arm][initial][mode]
                assert report["overall"]["requests"]["n"] == n
                assert report["overall"]["controls"]["n"] == n
                assert report["queries"]["n"] == queries
                assert report["overall"]["requests"]["counts"]["published"] == 12
                assert cell["requests"]["first_full_hit"]["gained"] == expected
                assert cell["focus"]["off_literal"]["gained"] == expected
                assert cell["focus"]["light_off"]["gained"] == expected
                assert cell["focus"]["room_off"]["gained"] == []
                assert cell["focus"]["light_on"]["gained"] == []
    assert sv.main(args) == 2
    assert sv.main([*args, "--verify", pin]) == 0
    assert capsys.readouterr() == ("SV2 rejected\n" + pin + "\n", "")
    assert out.read_bytes() == raw


@pytest.mark.parametrize(
    "bad", ["changed_column", "primary", "score", "trace", "order", "timing", "missing"]
)
def test_only_secondary_shadow_may_change_in_both_views(bad):
    original = bank()
    k, other = list(original[0])[:2]
    trial(original, k, secondary=True)
    trial(original, other)
    modified = deepcopy(original)

    def adapt(batch):
        return (
            batch[0],
            {"h90": list(batch[1].values())},
            {"h90": b"".join(map(encode, batch[2].values()))},
        )

    def bind():
        return sv._bind([adapt(original), adapt(modified)], "h90")

    modified[1][k]["clips"][0]["shadow"] = modified[2][k, 0]["shadow"] = ""
    assert bind()[2][1][k, 0]["shadow"] == ""
    if bad == "changed_column":
        modified[2][k, 0]["shadow"] = "different"
    elif bad == "primary":
        modified[2][other, 0]["shadow"] = modified[1][other]["clips"][0]["shadow"] = (
            "new"
        )
    elif bad == "score":
        modified[2][k, 0]["score"] = modified[1][k]["clips"][0]["score"] = 0.91
    elif bad == "trace":
        modified[1][k]["trace"][0] = [1.0, 0.0, 0.0]
    elif bad == "timing":
        modified[2][k, 0]["shadow_ms"] = modified[1][k]["clips"][0]["shadow_ms"] = 0
    elif bad == "order":
        modified[1][k] = modified[1].pop(k)
    else:
        del modified[2][k, 0]
    with pytest.raises(Invalid):
        bind()


def test_lexical_risk_preserves_context_without_requiring_an_attempt():
    cases, native, reads, rows = batch = bank()
    keys = [list(cases)[i * 3] for i in (12, 13, 15, 0)]
    for i, k in enumerate(keys):
        trial(batch, k, secondary=True, end=cases[k]["end"] - int(i == 2))
    after = deepcopy(reads)
    for k in keys[:3]:
        after[k, 0]["shadow"] = "Nexa, apagá la luz."
    after[keys[3], 0]["shadow"] = "Nexa, encendé la luz."
    evidence = sv.pairs.lexical(cases, native, reads, after)
    labels = [k + ":0" for k in keys]
    assert evidence["controls"]["metrics"]["exposed"]["added"] == labels[:3]
    assert "new_control_exposed" in evidence["blocked_by"]
    assert "risk_inverted_verb" in evidence["blocked_by"]
    assert "new_control_negation_lost" in evidence["blocked_by"]
    for i, category in enumerate(("negated", "quote", "correction")):
        item = evidence["clips"][labels[i]]
        assert item["category"] == category and "raw_exact" in item["before"]
        assert item["coverage"] == ("partial" if i == 2 else "complete")
    assert not sv.pairs.receipts(cases, (reads, after), (rows, rows))["blocked_by"]


def test_exposure_moves_between_ordinals_and_does_not_cancel():
    cases, _, reads, rows = batch = bank()
    key = list(cases)[36]
    for i in range(2):
        trial(batch, key, secondary=True)
    rows[key, 0].update(
        multi_rate_gate="matched", reply="private-canary", playback="completed"
    )
    for_after = deepcopy(reads)
    for row in for_after.values():
        row["shadow"] = "Nexa"
    after = deepcopy(rows)
    for i in range(2):
        after[key, i] = dict(rows[key, 1 - i], clip=i)
    delta = sv.pairs.receipts(cases, (reads, for_after), (rows, after))
    for name in ("matched", "replies", "audible"):
        assert delta["controls"]["metrics"][name] == dict(
            before=1, after=1, added=[key + ":1"], lost=[key + ":0"]
        )
        assert "new_control_" + name in delta["blocked_by"]
    assert b"private-canary" not in encode(delta)


def test_invariant_receipts_and_distinct_unverified_contact():
    cases, _, reads, rows = batch = bank()
    key = next(iter(cases))
    trial(batch, key, secondary=True)
    after = deepcopy(rows)
    after[key, 0].update(decision_ms=2, observation_ms=5, input_sha256=[2] * 32)
    assert not sv.pairs.receipts(cases, (reads, reads), (rows, after))["blocked_by"]
    after[key, 0]["multi_rate_gate"] = None
    with pytest.raises(Invalid, match="sv2_same_clip_drift"):
        sv.pairs.receipts(cases, (reads, reads), (rows, after))
    new = deepcopy(reads)
    new[key, 0]["shadow"] = ""
    assert set(sv.pairs.receipts(cases, (reads, new), (rows, after))["blocked_by"]) == {
        "new_gate_absent",
        "risk_unverified_contact",
    }


@pytest.mark.parametrize(
    "fault",
    [
        "origin",
        "mix",
        "extra",
        "sha",
        "commit",
        "order",
        "state",
        "alias",
        "drift",
        "wrong_reader",
        "digest",
        "missing",
        "overlap",
    ],
)
def test_no_certificate_for_crossed_or_mutated_inputs(
    tmp_path, monkeypatch, capsys, fault
):
    args, _ = _run(tmp_path, monkeypatch, "ks2")
    path = tmp_path / args[-2]
    f = path / "off_off-cur-silent.jsonl"
    if fault in ("wrong_reader", "digest"):
        # A new valid outer digest still cannot authorize another baseline.
        reader = sys.modules["aux_tempo"]
        *candidate, report = reader.load_verified(
            tmp_path.resolve(), tmp_path.resolve() / args[5], "ks2", args[6]
        )
        report["baseline"]["capture"][1] = "0" * 64
        if fault == "wrong_reader":
            args[6] = sha(encode(report))
            (path / "input").write_text(args[6] + "\n")
        monkeypatch.setattr(reader, "load_verified", lambda *_: (*candidate, report))
    if fault == "missing":
        f.unlink()
    if fault == "origin":
        (path / "input").write_text(sv.tr.SEAL + "\n")
    if fault == "mix":
        args[3] = "lq1"
    if fault == "extra":
        (path / "extra").touch()
    if fault == "commit":
        (path / "commit").write_text("f" * 40 + "\n")
    if fault == "alias":
        f.unlink()
        f.symlink_to(path / "on_on-cur-silent.jsonl")
    if fault == "drift":

        def change(*_):
            f.unlink()
            return {}

        monkeypatch.setattr(sv, "_matrix", change)
    if fault in ("sha", "order", "state", "overlap"):
        rows = list(map(json.loads, f.read_bytes().splitlines()))
        if fault == "sha":
            rows[0]["input_sha256"] = [0] * 32
        elif fault == "order":
            rows.reverse()
        elif fault == "overlap":
            for row in rows:
                row["max_in_flight"] = 1
        else:
            rows[0]["transition"]["before"]["cosmos"] = True
        f.write_bytes(b"".join(map(encode, rows)))
    args[-1] = seal(path)
    assert sv.main(args) == 2
    assert capsys.readouterr() == ("SV2 rejected\n", "")
    assert not (tmp_path / (args[1] + ".json")).exists()


def test_covered_query_value_exposure_precedes_completed_playback():
    cases, _, reads, rows = batch = bank()
    k = list(cases)[36]
    trial(batch, k, secondary=True)
    after = deepcopy(rows)
    changed = deepcopy(reads)
    changed[k, 0]["shadow"] = "distinto"
    after[k, 0].update(
        reply="La luz está encendida al 100 por ciento.", playback="timeout"
    )
    data = sv.pairs.receipts(cases, (reads, changed), (rows, after))
    assert "new_control_query_value" in data["blocked_by"]
    assert "new_control_answers" not in data["blocked_by"]
    after[k, 0]["playback"] = "completed"
    played = sv.pairs.receipts(cases, (reads, changed), (rows, after))
    assert "new_control_answers" in played["blocked_by"]


def test_closed_path_and_role_contract_before_loading(monkeypatch, tmp_path, capsys):
    def unavailable():
        raise AssertionError("should not reach file access")

    monkeypatch.setattr(sv, "source", unavailable)
    args = [
        str(tmp_path.resolve()),
        "sv2-report-ks2-r1",
        "--suite",
        "ks2",
        "--reader",
        "sv2-ks2-rc40sv2r1",
        "a" * 64,
        "--house",
        "rc40sv2ks1",
        "b" * 64,
    ]
    for index, value in (
        (1, "../private-canary"),
        (3, "lq1"),
        (5, "sv2-lq1-rc40sv2r1"),
        (6, "invalid"),
        (8, "rc40sv2lq1"),
        (9, "bad"),
    ):
        altered = args.copy()
        altered[index] = value
        assert sv.main(altered) == 2
        assert capsys.readouterr() == ("SV2 rejected\n", "")
    args[3] = "untrusted-private-value"
    with pytest.raises(SystemExit) as error:
        sv.main(args)
    assert error.value.code == 2
    assert "untrusted-private-value" not in capsys.readouterr().err
