"""FJ633. Paired projections and fail-closed acquisition identity."""

from copy import deepcopy

import pytest

from experiment import Invalid
from hybrid_run import encode, sha
import switch_comparison as compare
import test_journey_run as fake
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


def _lines(order, pins=None):
    if pins is None:
        pins = {tag: sha(tag.encode()) for tag in order}
    return "".join(f"{tag}={pins[tag]}\n" for tag in order).encode()


def _index(tag):
    rev, binary = compare.BUILDS[tag[0]]
    return dict(
        block=int(tag[1:]),
        source=dict(git=compare.PRODUCER),
        driver=dict.fromkeys(compare.run.DRIVER, "8" * 64),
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


def result(root, pilot=False, *, pins=None):
    raw = _lines(compare.PILOT if pilot else compare.ORDER, pins)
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
    if bad == "preflight":
        assert str(error.value) == "ac7_seal"


@pytest.fixture
def sealed_blocks(tmp_path, grid, monkeypatch):
    """Use the actual index, schedule, receipt and RPC readers without a child."""
    run = compare.run
    root = tmp_path.resolve()
    root.chmod(0o700)
    slots = {c["id"]: c for c in grid}
    monkeypatch.setattr(run, "BANK", sha(b"".join(map(encode, grid))))
    monkeypatch.setattr(run, "PLAN", doubles._publish(root / "in614.plan", b"plan\n"))

    def write(label, block, change=None):
        out = root / ("in614r-" + label)
        out.mkdir(mode=0o700)
        order = run.calendar(slots, block)
        rows = [dict(fake.row(c), schema=run.WIRE) for c in order]
        rows[-1]["events"] = [doubles.rpc.begin(), doubles.rpc.answer()]
        files = {
            "receipts.jsonl": doubles._publish(
                out / "receipts.jsonl", b"".join(map(encode, rows))
            ),
            "asr.json": doubles._publish(out / "asr.json", encode(fake.registry())),
        }
        source = fake.source(compare.PRODUCER)
        source["journey"]["journey_child.py"] = "9" * 64
        identity = _index(label)
        binary = dict(
            identity["binary"],
            path="target/release/deps/voice_lab-0123456789abcdef",
            test=run.TEST,
        )
        base = run._basis(source, identity["driver"], binary, block, order)
        native = dict(
            wall_ns=1,
            clock=run.fj.CLOCK,
            cpu_user_s=0.0,
            cpu_sys_s=0.0,
            child_peak_rss_kib=1,
            stdout_sha256="f" * 64,
        )
        # Recompute BOTH seals, even when injecting an inconsistent identity.
        if change:
            change(base)
        data = encode(dict(base, files=files, native=native))
        return doubles._publish(out / "index.json", data), sha(encode(base))

    return root, slots, write


@pytest.mark.parametrize("block,alias", [(0, False), (1, True), (16, 16.0)])
def test_reopened_schedule_rejects_equal_non_integer_blocks(
    sealed_blocks, block, alias
):
    root, slots, write = sealed_blocks
    a, b = f"a{block}", f"b{block}"
    _, rows, joins = compare._block(root, slots, a, *write(a, block))
    ids = list(slots)
    expected = ids[:16:4] if block == 16 else ids[24 * block : 24 * (block + 1)]
    assert [r["case"]["id"] for r in rows] == expected
    assert len(joins) == len(rows) and joins[-1][0]["paired"]
    seals = write(b, block, lambda base: base.update(block=alias))
    with pytest.raises(Invalid, match="^in614r_block$"):
        compare._block(root, slots, b, *seals)


@pytest.mark.parametrize("bad", ["arm", "revision", "binary", "block", "source"])
def test_matching_preflight_does_not_authorize_another_origin(sealed_blocks, bad):
    root, slots, write = sealed_blocks

    def change(base):
        revision, binary = compare.BUILDS["a"]
        if bad in ("arm", "revision"):
            base["binary"]["git"] = revision
        if bad in ("arm", "binary"):
            base["binary"]["sha256"] = binary
        if bad == "source":
            base["source"]["git"] = "0" * 40

    pin, plan = write("b1", 0 if bad == "block" else 1, change)
    # Reopening validates the recorded acquisition, not its assignment to FJ633.
    compare.run.verified(root, root / "in614r-b1", pin, slots)
    with pytest.raises(Invalid, match="^fj633_origin$"):
        compare._block(root, slots, "b1", pin, plan)


@pytest.mark.parametrize("bad", ["empty", "missing", "extra", "renamed"])
def test_wrong_driver_keys_fail_verification_even_when_resealed(sealed_blocks, bad):
    root, slots, write = sealed_blocks

    def change(base):
        driver = base["driver"]
        if bad == "empty":
            driver.clear()
        if bad in ("missing", "renamed"):
            del driver["profile_stage.py"]
        if bad in ("extra", "renamed"):
            driver["unexpected.py"] = "8" * 64

    seals = write("b16", 16, change)
    with pytest.raises(Invalid, match="^in614r_source$"):
        compare._block(root, slots, "b16", *seals)


@pytest.mark.parametrize("field", ["driver", "source"])
def test_preflight_and_cross_arm_identity_are_separate_checks(
    sealed_blocks, monkeypatch, field
):
    root, slots, write = sealed_blocks
    pins, plans = {}, {}

    def change(base):
        plans["b16"] = sha(encode(base))
        if field == "driver":
            base["driver"]["switch_journey.py"] = "7" * 64
        else:
            base["source"]["journey"]["journey_child.py"] = "7" * 64

    pins["a16"], plans["a16"] = write("a16", 16)
    pins["b16"], updated = write("b16", 16, change)
    with pytest.raises(Invalid, match="^fj633_origin$"):
        compare._block(root, slots, "b16", pins["b16"], plans["b16"])
    plans["b16"] = updated
    monkeypatch.setattr(compare, "_score", lambda *args: {"read": False})
    with pytest.raises(Invalid, match="^fj633_identity$"):
        list(compare._points(root, slots, pins, plans))


@pytest.mark.parametrize(
    "pilot,field,reason",
    [
        (True, "source", "fj633_origin"),
        (True, "driver", "fj633_identity"),
        (False, "driver", "fj633_identity"),
    ],
)
def test_public_resealed_block(sealed_blocks, monkeypatch, pilot, field, reason):
    root, slots, write = sealed_blocks
    # Exercise real index, receipt, RPC and preflight validation. The waveform
    # bank and acoustic scoring are outside this synthetic provenance check.
    monkeypatch.setattr(compare.run.bank, "load", lambda *_: slots)
    fields = "detected command read complete exact admitted effect success harm exposure post"
    monkeypatch.setattr(
        compare, "_score", lambda *_: dict.fromkeys(fields.split(), False)
    )

    labels = compare.PILOT if pilot else compare.ORDER
    pins = {}
    # All 34 preflight lines are mandatory. No index from the other schedule
    # should be opened, so only the selected schedule has physical blocks.
    plans = {tag: sha(tag.encode()) for tag in compare.PILOT + compare.ORDER}
    for tag in labels:
        pins[tag], plans[tag] = write(tag, int(tag[1:]))

    def check():
        raw = _lines(compare.PILOT + compare.ORDER, plans)
        monkeypatch.setattr(
            compare, "PREFLIGHT", doubles._publish(root / "rc627pre1.pins", raw)
        )
        return result(root, pilot, pins=pins)

    assert check()["wiring_only"] is pilot
    # B closes the pilot. A closes the final BA pair in the full run.
    tag = labels[-1]
    path = root / f"in614r-{tag}" / "index.json"
    index = compare.run.storage.record(path.read_bytes(), "test_index")
    if field == "source":
        index["source"]["git"] = "0" * 40
    else:
        index["driver"]["switch_journey.py"] = "7" * 64
    pins[tag] = doubles._publish(path, encode(index))
    with pytest.raises(Invalid, match="^fj633_origin$"):
        check()

    # Updating the preflight only seals the altered basis. FJ633 still checks
    # the producer per block and the shared identity across both arms.
    base = {k: v for k, v in index.items() if k not in ("files", "native")}
    plans[tag] = sha(encode(base))
    with pytest.raises(Invalid, match=f"^{reason}$"):
        check()


@pytest.mark.parametrize(
    "bad,reason",
    [
        ("identity", "fj633_identity"),
        ("lost", "fj633_alignment"),
        ("duplicate", "fj633_repeat"),
        ("permuted", "fj633_alignment"),
        ("joins", "fj_invalid"),
    ],
)
def test_inconsistent_paired_acquisitions_are_refused(cohort, monkeypatch, bad, reason):
    previous = compare.run.verified

    def changed(*args):
        rows, reads, h = previous(*args)
        if args[1].name == "in614r-b16":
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
    with pytest.raises(Invalid, match=f"^{reason}$"):
        result(cohort, True)
