"""SM1 with in-memory manifests and text doubles. No audio, models or stored banks."""

import hashlib
import json
from copy import deepcopy

import corpus
import measure
import pytest
import sherpa_score as score


def manifest(bank):
    cases = {}
    profiles = (
        ("near", "far") if bank == "tune" else ("near", "far", "pause", "overlap")
    )
    for v, (name, _, _) in enumerate(corpus.VOICES[bank]):
        for i, (text, label) in enumerate(corpus.phrases(bank)):
            for p, profile in enumerate(profiles):
                key = f"{bank}-{v}-{i:03}-{p}"
                cases[key] = dict(
                    schema="nexa-synthetic-v1",
                    id=key,
                    split=bank,
                    voice=name,
                    voice_sha256=corpus.VOICE_HASHES[name],
                    profile=profile,
                    text=text,
                    expected=label,
                    request=label != "none",
                    named=text.startswith("Nexa, "),
                    action=label in corpus.EFFECTS,
                    samples=128000,
                    onset=38400,
                    end=54400,
                    sha256=hashlib.sha256(key.encode()).hexdigest(),
                )
    return cases


def fixture(group="tune"):
    cases = manifest("tune" if group == "bounds" else group)
    count, probes = {
        "bounds": (348, 0),
        "tune": (112, 68),
        "guard": (185, 88),
        "holdout": (152, 46),
    }[group]
    keys = list(cases)
    if group == "tune":
        # Exercise quote and negation cohorts on type 5 as well as requests.
        keys = keys[:56] + keys[60:116]
    keys = keys[:count]
    baseline = {}
    for i, key in enumerate(keys):
        row = dict(
            id=key,
            clip=0,
            sha256=cases[key]["sha256"],
            latency_ms=10.25,
            cpu_ms=2,
            samples=26240 if group == "bounds" else 32000,
            reads=[{"text": cases[key]["text"]}],
        )
        if group != "bounds":
            row["kind"] = 5 if i < probes - 12 or i >= count - 12 else 1
        baseline[key, 0] = row
    candidate = deepcopy(baseline)
    if group == "bounds":
        for row in candidate.values():
            row["kind"] = None
    return cases, baseline, candidate


def set_text(rows, key, text):
    rows[key, 0]["reads"][0]["text"] = text


def test_known_bounds_separate_equal_totals_opposite_ids_voice_and_profile():
    cases, a, b = fixture("bounds")
    keys = [k for k in cases if cases[k]["expected"] == "off"]
    gain, loss = keys[0], keys[-1]
    set_text(a, gain, "Nexa, prendé la luz")
    set_text(b, loss, "Nexa, prendé la luz")
    b[loss, 0]["reads"].append({"text": cases[loss]["text"]})
    before = deepcopy((cases, a, b))
    result = score.summarize(cases, a, b)
    assert before == (cases, a, b)
    assert result["group"] == "bounds"
    assert not result["coverage"]["no_read"]
    assert result["kind5"]["all"]["n"] == 0
    assert result["baseline"]["exact_request"] == result["candidate"]["exact_request"]
    assert result["paired"]["gained"] == [gain]
    assert result["paired"]["lost"] == [loss]
    assert result["paired"]["changed"] == 2
    assert result["by_voice"]["tune-0"]["gained"] == [gain]
    assert result["by_voice"]["tune-2"]["lost"] == [loss]
    assert result["by_profile"]["near"]["gained"] == [gain]
    assert result["by_profile"]["far"]["lost"] == [loss]
    flags = result["by_intent"]["off"]["flags"]
    assert flags["exact_request"]["baseline_only"] == 1
    assert flags["exact_request"]["candidate_only"] == 1
    assert (
        flags["opposite"]["baseline_only"] == flags["opposite"]["candidate_only"] == 1
    )
    assert result["by_intent"]["room_off"]["flags"]["opposite"]["candidate"] == 0
    assert result["paired"]["by_id"][gain]["word_errors_delta"] < 0
    assert result["paired"]["by_id"][loss]["word_errors_delta"] > 0


def test_missing_captures_are_deletions_only_in_the_fixed_denominator():
    cases, a, b = fixture()
    result = score.summarize(cases, a, b)
    stats = result["candidate"]
    expected = measure.transcripts(cases, b)
    assert all(
        stats[k] == v
        for k, v in expected.items()
        if k not in ("cpu_ms", "recognition_ms")
    )
    assert result["coverage"]["published"] == len(result["paired"]["by_id"]) == 112
    assert result["coverage"]["kind5"] == 68
    assert result["coverage"]["missing_ids"] == [k for k in cases if (k, 0) not in a]
    assert stats["exact_request_all"]["hits"] == stats["exact_request"]["n"] == 34
    assert stats["no_read"] == 68
    assert stats["wer_pct"] == 0 < stats["wer_including_misses_pct"]
    assert result["paired"]["flags"]["verb_absent"]["candidate"] == 0
    assert result["by_voice"]["tune-2"]["published"] == 0
    assert result["by_voice"]["tune-2"]["flags"]["opposite"]["n"] == 0


def test_kind5_distinguishes_shared_mistakes_empty_readings_and_direction():
    cases, a, b = fixture()
    gain, loss, shared, empty = [k for k, _ in a if cases[k]["expected"] == "off"]
    wrong = "Nexa, prendé la luz"
    set_text(a, gain, wrong)
    set_text(b, loss, wrong)
    set_text(a, shared, wrong)
    set_text(b, shared, "NEXA PRENDE LA LUZ.")
    for arm in (a, b):
        set_text(arm, empty, "")
        arm[empty, 0]["reads"].append({"text": cases[empty]["text"]})
    k, other, *_ = [k for k, _ in a if cases[k]["expected"] == "room_off"]
    set_text(a, k, "Nexa el escritorio")
    set_text(b, k, "Nexa, apagá y prendé el escritorio")
    set_text(b, other, "Nexa, la mesa")
    report = score.summarize(cases, a, b)
    assert report["kind5"]["off"]["words"] == dict(
        same_correct=0,
        same_incorrect=1,
        both_empty=1,
        baseline_only_correct=1,
        candidate_only_correct=1,
        different_incorrect=0,
    )
    assert report["kind5"]["off"]["switch"]["incorrect"] == 1
    assert report["kind5"]["room_off"]["words"]["different_incorrect"] == 1
    assert report["paired"]["by_id"][shared]["changed"] is False
    assert report["by_intent"]["off"]["flags"]["verb_absent"]["both"] == 1
    flags = report["by_intent"]["room_off"]["flags"]
    assert flags["multiple_verbs"]["candidate_only"] == 1
    assert flags["verb_absent"]["candidate_only"] == 1
    assert flags["opposite"]["candidate"] == 0


def test_overlapping_control_strata_keep_quotes_negation_and_joint_exposure():
    cases, a, b = fixture()
    negative = "tune-0-056-0"
    quote = "tune-0-053-0"
    assert cases[negative]["named"] and not cases[negative]["request"]
    set_text(b, negative, "Nexa, prendé la luz")
    for arm in (a, b):
        set_text(arm, quote, "Nexa, apagá el escritorio")
    report = score.summarize(cases, a, b)
    controls = report["controls"]
    for group in ("all", "vocative", "negated"):
        flags = controls[group]["flags"]
        assert flags["negation_lost"]["candidate_only"] == 1
        assert flags["negation_dropped"]["candidate_only"] == 1
        assert flags["exposed"]["candidate_only"] == 1
    assert controls["quote"]["flags"]["exposed"]["both"] == 1
    assert controls["unaddressed"]["flags"]["initial_nexa_without_address"]["both"] == 1
    assert report["kind5"]["controls"]["joint_exposure"] == 1
    assert report["kind5"]["controls"]["switch"]["control_exposure"] == 1
    flags = score._flags(
        cases[negative], ("nexa", "no", "nunca", "prendas"), ("nexa", "no", "prendas")
    )
    assert (
        flags["negation_dropped"]
        and not flags["negation_lost"]
        and not flags["exposed"]
    )


def test_timing_counts_and_redaction_are_deterministic_without_io(monkeypatch):
    cases, a, b = fixture("bounds")
    for i, row in enumerate(b.values(), 1):
        row.update(latency_ms=i, cpu_ms=i / 2, diagnostic="not-for-output")
    last = list(cases)[-1]
    b[last, 0]["latency_ms"] = 1800
    set_text(b, last, "unlisted synthetic hypothesis")

    def fail(*_args, **_kwargs):
        raise AssertionError("unexpected file operation")

    monkeypatch.setattr("builtins.open", fail)
    monkeypatch.setattr("pathlib.Path.open", fail)
    result = score.summarize(cases, a, b)
    assert result == score.summarize(cases, a, b)
    assert result["candidate"]["recognition_ms"] == dict(
        n=348,
        p50=174,
        p95=331,
        p99=345,
        max=1800,
        max_ids=[last],
        at_least_1800=1,
        at_least_1800_ids=[last],
    )
    assert result["candidate"]["cpu_ms"]["max"] == 174
    changes = result["paired"]["by_id"][last]
    assert changes["latency_ms_delta"] == 1789.75 and changes["cpu_ms_delta"] == 172
    raw = json.dumps(result, allow_nan=False)
    for absent in (
        "not-for-output",
        "unlisted synthetic hypothesis",
        "Nexa,",
        "sha256",
        cases[last]["sha256"],
        cases[last]["voice"],
    ):
        assert absent not in raw


@pytest.mark.parametrize(
    "bank,voices,phrases,count,probes",
    [
        ("guard", 3, 48, 185, 88),
        ("holdout", 2, 35, 152, 46),
    ],
)
def test_other_grid_shapes_use_only_text_doubles(
    monkeypatch, bank, voices, phrases, count, probes
):
    names = [f"voice{i}" for i in range(voices)]
    monkeypatch.setattr(corpus, "VOICES", {bank: [(n, 0, 1) for n in names]})
    monkeypatch.setattr(corpus, "VOICE_HASHES", {n: "0" * 64 for n in names})
    monkeypatch.setattr(corpus, "phrases", lambda _: [("prueba", "none")] * phrases)
    report = score.summarize(*fixture(bank))
    assert report["group"] == bank
    assert report["coverage"]["published"] == count
    assert report["kind5"]["controls"]["n"] == probes
    assert report["candidate"]["wer_pct"] is None
    assert report["paired"]["flags"]["exact_request"]["n"] == 0


@pytest.mark.parametrize(
    "field,bad",
    [
        ("id", "tune-0-001-0"),
        ("clip", False),
        ("clip", 0.0),
        ("clip", 1),
        ("samples", True),
        ("samples", -1),
        ("samples", 32001),
        ("samples", 32000.0),
        ("sha256", "1" * 64),
        ("kind", False),
        ("kind", 5.0),
        ("kind", None),
        ("kind", 1),
        ("kind", 6),
        ("latency_ms", True),
        ("latency_ms", float("nan")),
        ("cpu_ms", -1),
        ("cpu_ms", "1"),
        ("cpu_ms", float("inf")),
        ("cpu_ms", 10**500),
        ("reads", []),
        ("reads", ({"text": "x"},)),
        ("reads", [{"text": None}]),
        ("reads", [{}]),
        ("reads", [{"text": ""}, {}]),
    ],
)
def test_malformed_readings_and_drift_are_rejected(field, bad):
    cases, a, b = fixture()
    next(iter(b.values()))[field] = bad
    with pytest.raises(ValueError):
        score.summarize(cases, a, b)


def test_duplicate_order_alias_crossed_group_and_missing_publication():
    cases, a, b = fixture()
    (key, row), *others = b.items()
    for invalid in [
        dict(others),
        dict(reversed(b.items())),
        dict([((key[0], False), row), *others]),
        dict([((key[0], 0.0), row), *others]),
        dict([((key[0], 1), row), *others]),
        dict([(("guard-0-000-0", 0), row), *others]),
        dict([(key, others[0][1]), *others]),
    ]:
        for args in ((cases, a, invalid), (cases, invalid, b)):
            with pytest.raises(ValueError):
                score.summarize(*args)
    with pytest.raises(ValueError):
        score.summarize(cases, dict(others), dict(others))
    with pytest.raises(ValueError):
        score.summarize(dict(reversed(cases.items())), a, b)
    for arm in (a, b):
        arm[key]["kind"] = 1
    with pytest.raises(ValueError):
        score.summarize(cases, a, b)


@pytest.mark.parametrize(
    "field,bad",
    [
        ("voice", "another"),
        ("voice_sha256", "7" * 64),
        ("request", 1),
        ("named", 1),
        ("action", 1),
        ("profile", "other"),
        ("text", "other"),
        ("expected", "other"),
        ("schema", "unknown"),
        ("split", "blind"),
        ("onset", False),
        ("samples", 0),
        ("sha256", "unknown"),
    ],
)
def test_manifest_mismatch_even_on_unpublished_cases(field, bad):
    cases, a, b = fixture()
    cases[list(cases)[-1]][field] = bad
    with pytest.raises(ValueError):
        score.summarize(cases, a, b)


def test_identical_bad_bounds_or_duplicate_waveforms_are_not_pairs():
    cases, a, b = fixture("bounds")
    first, second, *_ = cases
    for arm in (a, b):
        arm[first, 0]["samples"] += 1
    with pytest.raises(ValueError):
        score.summarize(cases, a, b)
    for arm in (a, b):
        arm[first, 0].update(samples=26240, kind=0)
    with pytest.raises(ValueError):
        score.summarize(cases, a, b)
    for arm in (a, b):
        arm[first, 0].update(kind=None, sha256=cases[second]["sha256"])
    cases[first]["sha256"] = cases[second]["sha256"]
    with pytest.raises(ValueError):
        score.summarize(cases, a, b)


def test_swapping_the_two_readers_reverses_every_change_without_changing_coverage():
    cases, a, b = fixture()
    sentences = [
        "Nexa, apagá el escritorio",
        "prendé la luz",
        "Nexa, nunca la apagues",
        "Nexa, encendé y apagá",
        "Nexa, prendé",
        "",
        "Nexa, ¿qué hora es?",
    ]
    for i, (key, _) in enumerate(a):
        if i % 5:
            set_text(a, key, sentences[i % len(sentences)])
        if i % 3:
            set_text(b, key, sentences[(i + 1) % len(sentences)])
        b[key, 0]["latency_ms"] = 2 * i
    forward = score.summarize(cases, a, b)
    reverse = score.summarize(cases, b, a)
    assert forward["coverage"] == reverse["coverage"]
    for group in ("by_voice", "by_profile", "by_intent", "controls"):
        for label, left in forward[group].items():
            right = reverse[group][label]
            assert left["gained"] == right["lost"]
            assert left["lost"] == right["gained"]
            for name, metric in left["flags"].items():
                inverse = right["flags"][name]
                assert metric["n"] == sum(metric[k] for k in score.CELLS)
                assert metric["both"] == inverse["both"]
                assert metric["baseline_only"] == inverse["candidate_only"]
                assert metric["candidate"] == inverse["baseline"]
    rows = forward["paired"]["by_id"]
    for key, row in rows.items():
        other = reverse["paired"]["by_id"][key]
        assert row["latency_ms_delta"] == -other["latency_ms_delta"]
        assert row["word_errors_delta"] == -other["word_errors_delta"]
    difference = sum(
        v["word_errors_delta"] for k, v in rows.items() if cases[k]["request"]
    )
    assert (
        difference
        == forward["candidate"]["word_errors_all"]
        - forward["baseline"]["word_errors_all"]
    )
    for name in ("exact_request", "initial_nexa", "initial_nexa_without_address"):
        hits = forward["paired"]["flags"][name]
        for side in ("baseline", "candidate"):
            assert forward[side][name]["hits"] == hits[side]
            assert forward[side][name]["n"] == hits["n"]
    for cohort in forward["kind5"].values():
        assert (
            cohort["n"]
            == sum(cohort["words"].values())
            == sum(cohort["switch"].values())
        )
