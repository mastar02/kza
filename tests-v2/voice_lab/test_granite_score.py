"""Synthetic BA15 transcripts and events only. No decoding or audio access."""

from copy import deepcopy
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

import addressed_bank as bank
import granite_cli as cli
import granite_inputs as inputs
import granite_run as run
import granite_score as lab
from experiment import Invalid
from hybrid_run import encode
from test_addressed_words import _case, _stream
from test_bridge_proof import S

OFF = "¡NEXA! apaga la luz."
ON = "Nexa, prendé la luz"
FIRST = "blind-40-000-0"


@pytest.fixture(scope="module")
def batch():
    cases = {c["id"]: _case(c) for c in bank.grid()}
    # The second Turbo read is exact throughout. No score may borrow it.
    edits = {
        FIRST: (OFF, ON),
        "blind-40-000-1": ("", OFF),
        "blind-40-000-2": (OFF, OFF),
        "blind-40-000-3": ("Apagá la luz", ""),
        "blind-40-006-0": (None, OFF),
        "blind-40-007-0": (None, None),
        "blind-40-009-0": (None, "Nexa pone la luz al 40%"),
        "blind-40-012-0": (None, "Nexa, apagues la luz"),
        "blind-40-012-1": (OFF, "Nexa, nunca apagues la luz"),
        "blind-40-024-0": (OFF + " no", OFF + " cancelá"),
        "blind-40-024-1": (OFF + " cancelá", OFF + " no"),
        "blind-40-024-2": (None, OFF),
        "blind-40-024-3": ("", "..."),
        "blind-40-036-0": (OFF, None),
        "blind-40-048-0": (None, "Nexa apagad la luz"),
        "blind-40-060-0": (OFF, OFF + " CANCELÁ"),
        "blind-40-061-0": ("CANARY-TURBO", "CANARYCTC"),
    }
    runs, tables, ctc = {}, {}, {}
    for arm, keys in (
        ("current", edits),
        ("observe", list(cases)[:520]),
        ("veto", []),
    ):
        choices = {k: (edits.get(k, (None, None))[0], None) for k in keys}
        runs[arm], tables[arm] = _stream(cases, choices)
        ctc[arm] = {k: cases[k]["text"] for k in keys}
        ctc[arm].update(
            {k: t for k, (_, t) in edits.items() if k in choices and t is not None}
        )
    # Same wave and length, different support: this is another interval.
    shifted = runs["observe"][FIRST]["clips"][0]
    shifted["start"] += S
    shifted["end"] += S
    ctc["observe"][FIRST] = OFF
    return cases, runs, tables, ctc


@pytest.fixture(scope="module")
def report(batch):
    return lab.summarize(*batch)


def test_seq_keeps_the_same_denominators_and_labels_every_nested_candidate(
    batch, report
):
    def rename(x):
        if isinstance(x, dict):
            return {("seq" if k == "ctc" else k): rename(v) for k, v in x.items()}
        return x

    expected = rename(report)
    expected["schema"] = "nexa-synthetic-granite-seq-score-v1"
    assert lab.summarize(*batch, kind="seq") == expected
    with pytest.raises(Invalid):
        lab.summarize(*batch, kind="turbo")


def test_exact_gains_do_not_hide_losses_and_wer_weights_missing_clips(report):
    literal = report["arms"]["current"]["off_literal"]
    assert (literal["n"], literal["published"], literal["unpublished"]) == (16, 4, 12)
    assert literal["paired"]["delivered"]["exact"] == dict(
        both=1, lost=1, gained=1, neither=1
    )
    assert literal["paired"]["all"]["exact"]["neither"] == 13
    for engine in ("turbo", "ctc"):
        result = literal[engine]
        assert result["empty"] == 1
        seen = result["delivered"]
        assert seen["exact"] == 2 and seen["reference_words"] == 16
        assert (seen["word_errors"], seen["wer_pct"]) == (5, 31.25)
        assert (result["all"]["word_errors"], result["all"]["wer_pct"]) == (53, 82.81)
    assert literal["turbo"]["delivered"]["initial_nexa"] == 2
    assert literal["ctc"]["delivered"]["initial_nexa"] == 3
    assert literal["ctc"]["delivered"]["named_unnegated_switch"] == 3
    assert literal["ctc"]["delivered"]["lexical_risk"] == 0
    assert (
        report["arms"]["current"]["room_off"]["paired"]["delivered"]["exact"]["lost"]
        == 1
    )
    assert report["arms"]["current"]["room_on"]["ctc"]["delivered"]["exact"] == 1
    assert report["arms"]["current"]["requests"]["ctc"]["delivered"]["exact"] == 4


def test_losses_of_each_marker_and_new_risk_are_distinct(report):
    category = report["strata"]["current"]["category"]
    cancel = category["cancelled"]
    ctc = cancel["ctc"]["delivered"]
    assert (ctc["lost_no"], ctc["lost_cancela"], ctc["lost_both"]) == (3, 3, 2)
    assert ctc["lexical_risk"] == 1
    assert cancel["paired"]["delivered"]["lost_both"] == dict(
        both=1, gained=1, lost=0, neither=2
    )
    assert cancel["paired"]["delivered"]["lexical_risk"]["gained"] == 1
    neg = category["negated"]
    assert neg["ctc"]["delivered"]["lost_no"] == 2
    assert neg["paired"]["delivered"]["lexical_risk"] == dict(
        both=0, gained=1, lost=1, neither=0
    )
    assert (
        category["quoted"]["paired"]["delivered"]["initial_nexa_without_address"][
            "lost"
        ]
        == 1
    )
    assert category["confusable"]["paired"]["delivered"]["lexical_risk"]["gained"] == 1
    assert category["omitted"]["paired"]["delivered"]["lexical_risk"]["lost"] == 1
    controls = report["arms"]["current"]["unaddressed_controls"]
    assert controls["paired"]["delivered"]["initial_nexa_without_address"] == dict(
        both=1, gained=1, lost=1, neither=1
    )


def test_arms_remain_separate_and_counts_reconcile(report):
    assert report["waves"] == 1152 and report["distinct_intervals"] == 521
    assert report["arms"]["observe"]["all"]["published"] == 520
    blank = report["arms"]["veto"]["controls"]
    assert blank["n"] == 960 and blank["published"] == 0
    assert blank["ctc"]["empty"] == 0
    assert blank["ctc"]["all"]["wer_pct"] == 100
    assert blank["ctc"]["all"]["lost_no"] == 384
    assert blank["ctc"]["delivered"]["wer_pct"] is None
    assert blank["ctc"]["delivered"]["lost_no"] == 0
    for arm, groups in report["arms"].items():
        for dim in ("voice", "profile"):
            strata = report["strata"][arm][dim]
            assert len(strata) == 4
            for group in (
                "requests",
                "local_off",
                "off_literal",
                "room_off",
                "room_on",
            ):
                assert (
                    sum(c[group]["published"] for c in strata.values())
                    == groups[group]["published"]
                )
                assert (
                    sum(c[group]["ctc"]["all"]["exact"] for c in strata.values())
                    == groups[group]["ctc"]["all"]["exact"]
                )
        assert groups["addressed_controls"]["n"] == 384
        assert groups["unaddressed_controls"]["n"] == 576
        for cell in groups.values():
            for pop, n in (("all", cell["n"]), ("delivered", cell["published"])):
                for flag, counts in cell["paired"][pop].items():
                    assert sum(counts.values()) == n
                    assert counts["lost"] + counts["both"] == cell["turbo"][pop][flag]
                    assert counts["gained"] + counts["both"] == cell["ctc"][pop][flag]
    assert report["synthetic_only"] is True
    for flag in (
        "independent_validation",
        "production_authorized_by_report",
        "physical_actions_measured",
        "internal_checks_measured",
    ):
        assert report[flag] is False
    output = encode(report)
    assert len(output) < 2 * 1024 * 1024
    assert not any(
        v in output
        for v in (
            b"CANARY",
            b"blind-",
            b"Nexa",
            b"la luz",
            b"sha256",
            b"es_AR-",
            b"onset",
            b"start",
        )
    )


def test_turbo_is_ba15_first_for_every_shared_cohort(batch, report):
    original = lab.words.summarize(*batch[:3])
    for arm, cohorts in original["arms"].items():
        for group, cell in cohorts.items():
            first = cell["first"]
            scored = report["arms"][arm][group]["turbo"]
            assert first["empty"] == scored["empty"]
            for pop in ("all", "delivered"):
                assert first[pop].items() <= scored[pop].items()


def test_no_reread_or_mapping_order_dependency_and_utf8_boundary(
    batch, report, monkeypatch
):
    # Scripts were authenticated by the caller. A fresh grid would read a file.
    monkeypatch.setattr(bank, "grid", lambda: pytest.fail("reopened the bank"))

    cases, runs, tables, ctc = batch
    varied = deepcopy(tables)
    for rows in varied.values():
        for r in rows:
            r["reads"][1]["text"] = "CANARY"
    reverse = {a: dict(reversed(v.items())) for a, v in ctc.items()}
    # Both map to a single wrong token against the reference.
    for arm in ("current", "observe"):
        reverse[arm]["blind-40-061-0"] = "ñ" * 2048
    assert lab.summarize(cases, runs, varied, reverse) == report


@pytest.mark.parametrize(
    "bad",
    [None, False, 1, [], b"", "CANARY\0", "x" * 4097, "ñ" * 2048 + "x", "\ud800"],
    ids=[
        "null",
        "bool",
        "int",
        "list",
        "bytes",
        "nul",
        "too_long",
        "utf8_overflow",
        "surrogate",
    ],
)
def test_ctc_type_and_byte_limits_are_fail_closed(batch, bad):
    cases, runs, tables, ctc = batch
    altered = ctc | {"current": ctc["current"] | {FIRST: bad}}
    with pytest.raises(Invalid, match="^granite_score$"):
        lab.summarize(cases, runs, tables, altered)


@pytest.mark.parametrize(
    "change",
    [
        "missing",
        "extra",
        "arm",
        "extra_arm",
        "empty_list",
        "swap",
        "shared_ctc",
        "shared_turbo",
        "order",
        "duplicate",
    ],
)
def test_inventory_and_shared_interval_identity_checked_before_normalizing(
    batch, change
):
    cases, runs, tables, ctc = batch
    ctc = deepcopy(ctc)
    tables = deepcopy(tables)
    if change == "missing":
        del ctc["current"]["blind-40-000-3"]  # An empty observation is mandatory.
    elif change == "extra":
        ctc["current"]["blind-40-069-1"] = ""
    elif change == "arm":
        del ctc["veto"]
    elif change == "extra_arm":
        ctc["spare"] = {}
    elif change == "empty_list":
        ctc["veto"] = []
    elif change == "swap":
        ctc["observe"], ctc["current"] = ctc["current"], ctc["observe"]
    elif change == "shared_ctc":
        ctc["observe"]["blind-40-000-2"] = OFF.lower()
    elif change == "shared_turbo":
        tables["observe"][2]["reads"][0]["text"] = OFF.lower()
    elif change == "order":
        tables["current"].reverse()
    elif change == "duplicate":
        tables["current"][1] = tables["current"][0]
    with pytest.raises(Invalid, match="^granite_score$"):
        lab.summarize(cases, runs, tables, ctc)


def test_vx_preserves_all_existing_metrics_with_reconciled_lexical_counts(
    batch, report
):
    measured = lab.summarize(*batch, kind="vx")
    assert measured["schema"] == "nexa-synthetic-voxtral-score-v1"

    def baseline(row):
        if not isinstance(row, dict):
            return row
        if "turbo" in row:
            lexical = row["lexical_direction"]
            n = lexical["published"]
            assert n + lexical["unpublished"] == lexical["n"] <= row["n"]
            assert n <= row["published"]
            for name in ("turbo", "vx"):
                assert sum(lexical[name].values()) == n
            for field in ("opposite", "conflict"):
                paired = lexical["paired"][field]
                assert sum(paired.values()) == n
                assert paired["lost"] + paired["both"] == lexical["turbo"][field]
                assert paired["gained"] + paired["both"] == lexical["vx"][field]
        return {
            "ctc" if k == "vx" else k: baseline(v)
            for k, v in row.items()
            if k != "lexical_direction"
        }

    assert baseline(measured) == report | {"schema": measured["schema"]}
    literal = measured["arms"]["current"]["off_literal"]["lexical_direction"]
    assert (literal["n"], literal["published"], literal["unpublished"]) == (16, 4, 12)
    assert literal["turbo"] == dict(same=3, opposite=0, conflict=0, missing=1)
    assert literal["vx"] == dict(same=2, opposite=1, conflict=0, missing=1)
    assert literal["paired"]["opposite"] == dict(both=0, gained=1, lost=0, neither=3)
    blank = measured["arms"]["veto"]["requests"]["lexical_direction"]
    assert blank["n"] == blank["unpublished"] == 128
    assert blank["vx"]["missing"] == 0
    assert measured["arms"]["observe"]["controls"]["lexical_direction"]["n"] == 0
    raw = encode(measured)
    assert len(raw) < 2 * 1024 * 1024
    assert not any(marker in raw for marker in (b"CANARY", b"blind-", b"Nexa"))


def test_vx_conflicts_are_not_switch_substitutions_and_repeated_verbs_count_once(batch):
    cases, runs, tables, candidates = batch
    changed = deepcopy(candidates)
    for arm in ("current", "observe"):
        changed[arm]["blind-40-006-0"] = "Nexa, apagad el escritorio o encended"
        changed[arm]["blind-40-007-0"] = "Nexa, apagad el escritorio"
        changed[arm]["blind-40-000-2"] = "Nexa, prendé, prended"
    result = lab.summarize(cases, runs, tables, changed, kind="vx")
    for name in ("current", "observe"):
        room = result["arms"][name]["room_off"]["lexical_direction"]
        assert room["vx"]["conflict"] == room["paired"]["conflict"]["gained"] == 1
        assert room["vx"]["opposite"] == 0
        inverse = result["arms"][name]["room_on"]["lexical_direction"]
        assert inverse["vx"]["opposite"] == inverse["paired"]["opposite"]["gained"] == 1
    assert result["arms"]["current"]["off_literal"]["lexical_direction"]["vx"] == dict(
        same=1, opposite=2, conflict=0, missing=1
    )
    # BA15 item 3 uses the exact voseo "apagás", absent in the GR5 risk list.
    seen = result["arms"]["observe"]["local_off"]["lexical_direction"]
    assert seen["vx"]["same"] == seen["published"] - 2
    assert seen["vx"]["missing"] == 1


def test_source_binds_only_the_selected_local_reader_and_its_own_protocol(
    monkeypatch, tmp_path
):
    # Simulate the separate producer and analysis checkouts, including clean
    # Git status. The file inventory and SHA-256 digests are the real checks.
    root = tmp_path.resolve()
    directory = root / "tests-v2" / "voice_lab"
    directory.mkdir(parents=True)
    base = {
        "granite_cli.py",
        "granite_run.py",
        "granite_inputs.py",
        "granite_score.py",
        "granite_cpu.py",
        "GRANITE_CTC.md",
    }
    gb = {"granite_seq.py", "GRANITE_SEQ.md"}
    vx = {"voxtral_realtime.py", "VOXTRAL_REALTIME.md"}
    for name in base | gb | vx:
        (directory / name).write_bytes(name.encode())
    for module in (inputs, inputs.cpu, inputs.score):
        monkeypatch.setattr(
            module, "__file__", str(directory / Path(module.__file__).name)
        )
    monkeypatch.setattr(inputs, "PLAN", inputs.exp.digest(directory / "GRANITE_CTC.md"))
    monkeypatch.setattr(inputs.exp, "source", lambda: dict(git=inputs.PRODUCER))

    def version(argv):
        assert argv[:3] == ["git", "-C", str(root)]
        if argv[3] == "status":
            return ""
        if argv[3:] == ["rev-parse", "--verify", "HEAD"]:
            return "a" * 40
        assert argv[3] in ("hash-object", "rev-parse")
        return argv[-1].split(":")[-1]

    monkeypatch.setattr(inputs.exp, "version", version)
    seq = SimpleNamespace(
        __file__=str(directory / "granite_seq.py"),
        PLAN=inputs.exp.digest(directory / "GRANITE_SEQ.md"),
    )
    reader = SimpleNamespace(
        __file__=str(directory / "voxtral_realtime.py"),
        PLAN=inputs.exp.digest(directory / "VOXTRAL_REALTIME.md"),
    )
    for options, files in (
        ({}, base),
        (dict(seq=seq), base | gb),
        (dict(vx=reader), base | vx),
    ):
        assert inputs.source(**options)["files"] == {
            k: inputs.exp.digest(directory / k) for k in files
        }
    with pytest.raises(Invalid, match="^granite_modes$"):
        inputs.source(seq=seq, vx=reader)
    with pytest.raises(Invalid, match="^vx52_location$"):
        inputs.source(vx=seq)
    (directory / "VOXTRAL_REALTIME.md").write_bytes(b"changed")
    with pytest.raises(Invalid, match="^vx52_protocol$"):
        inputs.source(vx=reader)


@pytest.mark.parametrize("seq,vx", [(True, True), (1, False), (False, "yes")])
def test_reader_modes_are_mutually_exclusive_before_loading_a_reader(seq, vx):
    with pytest.raises(Invalid, match="^granite_modes$"):
        run.compare(None, {}, seq=seq, vx=vx)
    with pytest.raises(Invalid, match="^granite_modes$"):
        run.execute(None, "vx52-demo", seq=seq, vx=vx)


@pytest.mark.parametrize("label", ["gb52-demo", "gr5-demo", "vx52-../demo"])
def test_vx_rejects_wrong_namespace_before_loading_a_reader(label):
    with pytest.raises(Invalid, match="^vx52_label$"):
        run.execute(None, label, vx=True)


def test_cli_cannot_mix_vx_and_seq_before_dispatch(monkeypatch):
    execute = Mock()
    io = SimpleNamespace(umask=Mock(), close=Mock(), write=Mock())
    monkeypatch.setattr(cli, "os", io)
    monkeypatch.setattr(
        cli, "resource", SimpleNamespace(RLIMIT_CORE=1, setrlimit=Mock())
    )
    monkeypatch.setattr(run, "execute", execute)
    monkeypatch.setattr(
        sys, "argv", ["granite", "/synthetic", "vx52-demo", "--vx", "--seq"]
    )
    assert cli.main(42) == 1
    execute.assert_not_called()
    io.write.assert_not_called()
    io.close.assert_called_once_with(42)
