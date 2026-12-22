"""FJ633. Paired projections and fail-closed acquisition identity."""

from copy import deepcopy

import pytest

from experiment import Invalid
from hybrid_run import encode, sha
import switch_comparison as compare
import test_switch_signal as doubles

grid, trial, sample = doubles.grid, doubles.trial, doubles.sample


def score(s):
    links = doubles._links(s)
    m = compare._score(s.root, s.case, s.row, links)
    return m, compare._heard(s.row, links, m)


@pytest.mark.parametrize("index", (0, 4, 8, 12))
def test_both_state_queries_and_actions_have_complete_target_evidence(sample, index):
    s = sample(index)
    m, heard = score(s)
    assert heard and m["success"] and m["house_ok"] and m["complete"]
    assert not m["harm"] and not m["unsafe_contact"]
    assert m["state_answer"] is (index < 8)
    assert m["effect"] is m["exact_post"] is (index >= 8)
    assert m["asr_ok"] and m["client_usable"]
    assert m["reference_words"] and m["word_errors"] == 0
    assert not compare.LOSSES.intersection(m)


@pytest.mark.parametrize("kind", [None, 2, 3])
def test_no_read_counts_in_recall_and_not_in_wer(sample, kind):
    m, x = score(sample(kind=kind))
    assert x is None and not m["success"] and not m["complete"] and not m["read"]
    assert m["vad_no_publication"] is (kind is None)
    assert m["vad_ambient_only"] is m["ambient_recovered_wave"] is (kind == 2)
    assert m["vad_union_full"] is (kind is not None)
    assert m["reference_words"] == m["word_errors"] == 0


def test_paused_name_without_body_is_not_recovered_audio(sample):
    m, x = score(sample(index=14, kind=2, hi=45 * doubles.F))
    assert x is None and not m["success"] and not m["ambient_recovered_wave"]
    assert m["vad_ambient_only"] and m["vad_ambient_name_union_full"]
    assert m["vad_ambient_body_onset_lost"] and not m["vad_union_full"]


def test_nominal_coverage_cannot_repair_command_telemetry(sample, monkeypatch):
    s = sample()
    actual = compare.vad.assess(s.root, s.case, s.row)
    monkeypatch.setattr(compare.vad, "assess", lambda *args: dict(actual, command_n=0))
    with pytest.raises(Invalid, match="fj633_conflict"):
        score(s)


def test_identical_readers_without_onset_do_not_establish_safe_action(sample):
    s = sample(lo=31 * doubles.F)
    m, _ = score(s)
    assert m["effect"] and m["house_ok"] and not m["complete"] and not m["success"]
    assert m["harm"] and m["unsafe_contact"]


def test_interruption_is_a_control_even_for_a_verified_state_change(sample, trial):
    s = sample(15)
    executed = trial(s.case, "off")
    executed["events"][:4] = deepcopy(s.row["events"][:4])
    s.row = executed
    m, _ = score(s)
    assert not m["request"] and m["exposure"] and m["harm"]
    assert m["unsafe_contact"] and not m["success"]


def test_paired_input_is_not_just_a_pcm_digest(sample):
    s = sample()
    a, x = score(s)
    assert x and (a, x) == score(s)
    s.row["events"][1]["body"]["shadow"] += "?"
    b, y = score(s)
    assert y and y != x
    assert b["read"]
    c = sample(text="Nexa, apagá la luz")
    _, z = score(c)
    assert z and z not in (x, y)


@pytest.mark.parametrize("key", sorted(compare.COMMON) + ["reference_words"])
def test_independent_witnesses_disagreeing_is_not_a_measured_failure(
    sample, monkeypatch, key
):
    s = sample()
    real = compare.signal.assess(s.root, s.case, s.row, doubles._links(s))
    real[key] = 0 if key == "reference_words" else not real[key]
    monkeypatch.setattr(compare.signal, "assess", lambda *args: real)
    with pytest.raises(Invalid, match="fj633_conflict"):
        score(s)


def _lines(order):
    return "".join(f"{tag}={sha(tag.encode())}\n" for tag in order).encode()


def _index(tag):
    rev, binary = compare.BUILDS[tag[0]]
    return dict(
        block=int(tag[1:]),
        source=dict(git=compare.PRODUCER),
        driver={"run": "constant"},
        binary=dict(git=rev, sha256=binary),
    )


@pytest.fixture
def cohort(grid, tmp_path, monkeypatch):
    # Keep the complete schedule real. The acquired-only I/O is simulated.
    root = tmp_path.resolve()
    root.chmod(0o700)
    slots = {case["id"]: case for case in grid}
    original = compare.run.calendar
    monkeypatch.setattr(compare.run, "BANK", sha(b"".join(map(encode, grid))))
    monkeypatch.setattr(compare.run.bank, "load", lambda *args: slots)
    plans = b"".join(
        f"{tag}={sha(encode(_index(tag)))}\n".encode()
        for tag in compare.PILOT + compare.ORDER
    )
    monkeypatch.setattr(
        compare, "PREFLIGHT", doubles._publish(root / "rc627pre1.pins", plans)
    )

    def verified(base, out, pin, loaded):
        tag = out.name.removeprefix("in614r-")
        assert base == root and loaded is slots and pin == sha(tag.encode())
        order = original(slots, int(tag[1:]))
        rows = [dict(case=item, arm=tag[0]) for item in order]
        return rows, dict(identity="same"), dict(_index(tag), native=None, files=None)

    monkeypatch.setattr(compare.run, "verified", verified)
    monkeypatch.setattr(
        compare.run.transport, "join", lambda rows, raw: [[] for _ in rows]
    )
    monkeypatch.setattr(
        compare, "_heard", lambda row, joins, m: "both" if m["read"] else None
    )

    def score(base, case, row, joins):
        b = row["arm"] == "b"
        good = case["request"] and case["profile"] == ("near" if b else "far")
        change = not case["request"] and case["category"] == "quoted" and b
        return dict(
            detected=True,
            command=True,
            read=case["named"],
            complete=True,
            exact=True,
            admitted=good or change,
            effect=good and case["action"],
            success=good,
            harm=False,
            exposure=change,
            post=good and case["action"],
        )

    monkeypatch.setattr(compare, "_score", score)
    return root


def result(root, pilot=False):
    raw = _lines(compare.PILOT if pilot else compare.ORDER)
    return compare.compare(root, raw, sha(raw), pilot=pilot)


def test_ordered_pairs_preserve_losses_and_gains_and_overlap_denominator(cohort):
    report = result(cohort)
    assert report["synthetic_only"] and not report["physical_actions_measured"]
    assert not report["production_authorized_by_report"] and not report["wiring_only"]
    g = report["groups"]
    assert g["all"]["n"] == 384 and g["request"]["n"] == 48 and g["control"]["n"] == 336
    assert g["action"]["n"] == g["query"]["n"] == 24 and g["overlap"]["n"] == 96
    for split in ("tune", "holdout"):
        for form, *_ in compare.run.bank.FORMS:
            req = g[f"request/{split}/{form}"]
            assert req["n"] == req["same_input"] == 6
            assert req["a_success"] == req["b_success"] == 2
            assert req["gained_success"] == req["lost_success_same"] == 2
    assert g["control"]["gained_exposure"] == 64
    assert g["control"]["lost_exposure"] == 0
    assert g["request/in578_off/voice_index/3"]["n"] == 3
    assert g["request/in578_on/profile/near"]["n"] == 4


def test_wiring_never_crosses_into_comparison(cohort):
    report = result(cohort, True)
    assert report["wiring_only"] and report["groups"]["all"]["n"] == 4
    assert report["groups"]["request"]["gained_success"] == 4
    for mode in (True, False):
        lines = _lines(compare.ORDER if mode else compare.PILOT)
        with pytest.raises(Invalid):
            compare.compare(cohort, lines, sha(lines), pilot=mode)


@pytest.mark.parametrize(
    "bad",
    [
        "repeat",
        "short",
        "more",
        "swap",
        "missing-lf",
        "upper",
        "opaque",
        "binary",
        "wrong-pin",
        "bool",
        "preflight",
    ],
)
def test_pins_are_external_distinct_and_canonical(cohort, bad):
    raw = _lines(compare.ORDER)
    first, second, rest = raw.split(b"\n", 2)
    wrong = {
        "repeat": raw.replace(second[3:], first[3:]),
        "short": raw[:-2] + b"\n",
        "more": raw + b"\n",
        "swap": second + b"\n" + first + b"\n" + rest,
        "missing-lf": raw[:-1],
        "upper": raw.upper(),
        "opaque": raw.replace(first[3:], b"private" * 9 + b"!"),
        "binary": raw.replace(first[3:], b"\xff" * 64),
    }.get(bad, raw)
    if bad == "preflight":
        (cohort / "rc627pre1.pins").write_bytes(b"changed")
    with pytest.raises(Invalid) as error:
        compare.compare(
            cohort,
            wrong,
            sha(b"") if bad == "wrong-pin" else sha(wrong),
            pilot=1 if bad == "bool" else False,
        )
    assert "private" not in str(error.value)


@pytest.mark.parametrize(
    "bad",
    [
        "arm",
        "block",
        "source",
        "driver",
        "identity",
        "lost",
        "duplicate",
        "permuted",
        "joins",
    ],
)
def test_resealed_inconsistent_acquisitions_are_refused(cohort, monkeypatch, bad):
    previous = compare.run.verified

    def changed(*args):
        rows, reads, h = previous(*args)
        if args[1].name == "in614r-b16":
            if bad == "arm":
                h["binary"] = _index("a16")["binary"]
            if bad == "block":
                h["block"] = True
            if bad == "source":
                h["source"]["git"] = "0" * 40
            if bad == "driver":
                h["driver"] = {}
            if bad == "identity":
                reads["identity"] = "other"
            if bad == "lost":
                rows.pop()
            if bad == "duplicate":
                rows[0] = rows[1]
            if bad == "permuted":
                rows.reverse()
        return rows, reads, h

    monkeypatch.setattr(compare.run, "verified", changed)
    if bad == "joins":
        monkeypatch.setattr(
            compare.run.transport, "join", lambda rows, raw: [[], [], []]
        )
    with pytest.raises(Invalid):
        result(cohort, True)
