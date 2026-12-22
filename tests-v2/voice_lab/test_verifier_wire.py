"""WT455-W. Invented WT453 positions and an in-memory FT63 worker double."""

from copy import deepcopy
import json
import math

import pytest

from experiment import Invalid
from hybrid_run import encode, sha
import prompt_reference
import test_delivery_echo_receipts as rig
import test_verifier_effects as contrast
import verifier_source
import verifier_wire as wire

matrix = contrast.matrix
campaign = contrast.campaign

ORDERS = ("forward", "reverse")
PRIMARY = ("base", "wla1", "wla2")
ARMS = tuple(f"{a}-{b}" for a in PRIMARY for b in ("parakeet", "cohere", "nano"))
NAMES = tuple(f"{o}-{a}.jsonl" for o in ORDERS for a in ARMS)
RUN = NAMES[:9] + NAMES[9:][::-1]
EXTRA = sha(b"unrepresentable")
SHARED = sha(b"repeated interval")


def _reading(case, control, bits, engine, order, pin):
    p = deepcopy(control["payload"])
    condition = dict(
        id=case["id"],
        initial=p.pop("initial"),
        scene="solo",
        fault="none",
        model=p.pop("model"),
    )
    del p["schema"], p["key"]
    p["trace"] = dict(unrepresentable=[])
    # Different primaries and orders, with no license to change a single
    # first-read byte even if the normalised text is the same.
    p["reads"][0]["avg_logprob"] = -0.125 * (engine + 1)
    p["age_ms"] = order * 50
    p["samples"] = 48 * 1280
    p["bound_age_ms"] = p["age_ms"] + p["samples"] // 16
    if case["goal"] == "f09":
        p["command_tail"] = "unknown"
    if case["goal"] == "f02":
        p["shadow"] = ""
    entry = dict(
        key=pin,
        kind=5,
        begin=20 * 1280,
        end=20 * 1280 + p["samples"],
        complete=True,
        leading_cut=False,
        ambiguous=False,
    )
    return dict(
        bits=bits.copy(),
        condition=condition,
        clip=dict(entry=entry, item=p, shadow_ms=10 * engine + order),
    )


@pytest.fixture(scope="module")
def source(campaign):
    cases, baseline, arms = campaign
    columns = {}
    alternatives = {
        name: {o: {EXTRA: dict(text="unused", latency_ms=0.5)} for o in ORDERS}
        for name in ("cohere", "nano")
    }
    for k, c in cases.items():
        pin = SHARED if c["goal"] == "f02" else sha(encode(k))
        for i, a in enumerate(PRIMARY):
            for j, o in enumerate(ORDERS):
                control = arms["parakeet"][o][k]
                b = baseline[o][k]
                if i == 2 and c["goal"] == "f04" and c["cohort"] == "variant":
                    control = arms["nano"][o][k]
                    b = contrast.tables._projection(
                        c, control["payload"], b, control["score"]
                    )
                col = columns.setdefault((c["cohort"], a, o), {})
                col[k] = _reading(c, control, b, i, j, pin)
        for j, o in enumerate(ORDERS):
            alternatives["cohere"][o].setdefault(
                pin,
                dict(
                    text="" if pin == SHARED else c["text"] + "!",
                    latency_ms=1800.0 if c["goal"] == "f09" else 91.5,
                ),
            )
            alternatives["nano"][o].setdefault(
                pin, dict(text=c["text"] + "." * j, latency_ms=13.25 + j)
            )
    records, counts = verifier_source._positions(cases, columns)
    assert counts == {"secondary": 8}
    return cases, {r["id"]: r for r in records}, alternatives


@pytest.fixture
def data(source):
    return deepcopy(source)


def _fake(data, name, body):
    cases, positions, alternates = data
    order, primary, witness = name.removesuffix(".jsonl").split("-")
    keys = list(cases) if order == "forward" else list(reversed(cases))
    result = []
    for k, line in zip(keys, body.splitlines(), strict=True):
        c = cases[k]
        clip = positions[k]["readings"][primary][order]["clip"]
        source = clip["item"]
        item = {f: v for f, v in source.items() if f != "trace"}
        if witness != "parakeet":
            item["shadow"] = alternates[witness][order][clip["entry"]["key"]]["text"]
        _, p, r = rig._attempt({k: c}, c["goal"], c["initial"], kind=5)
        p.update(item)
        r["command_tail"] = p["command_tail"]
        r["reply"] = prompt_reference.oracle(c, p["initial"])["reply"]
        if item["shadow"] in ("", "lectura sintética"):
            r.update(
                admitted=False,
                multi_rate_gate="tokens_disagree",
                reason="unverified_multi_rate_wake",
                path="PATH_TYPE_REJECTED",
                playback="silent",
                reply="",
                posts=[],
                receipts=[],
                speech_parts=0,
                tts_events=0,
                confirmed=False,
                tail_checked=False,
            )
            r["transition"]["after"] = r["transition"]["before"].copy()
        rig._seal(c, p, r)
        assert encode(p) == line + b"\n"
        result.append(encode(r))
    return b"".join(result)


@pytest.fixture(scope="module")
def archive(source):
    before = encode(source)
    launched = {}
    batches = []
    batch = wire.echo._batch

    def plan(payloads):
        raw = batch(payloads)
        batches.append(sha(raw))
        return raw

    def execute(body):
        i = len(launched)
        assert len(batches) == 18 and batches[i] == sha(body)
        launched[RUN[i]] = sha(body)
        return _fake(source, RUN[i], body)

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(wire.echo, "_batch", plan)
        result = wire.evaluate(*source, execute)
    assert list(launched) == list(RUN) and launched == result[1]
    assert encode(source) == before
    return result


def _never(_):
    pytest.fail("unexpected worker invocation")


def test_18_batches_preserve_inputs_and_replay_without_execution(data, archive, capsys):
    files, inputs, reports = archive
    assert tuple(files) == tuple(inputs) == wire.RECEIPTS == NAMES
    assert tuple(reports) == PRIMARY
    assert all(len(raw.splitlines()) == 8 for raw in files.values())
    before = encode(data)
    assert wire.evaluate(*data, _never, dict(reversed(files.items()))) == archive
    assert encode(data) == before and not any(capsys.readouterr())
    for i, a in enumerate(PRIMARY):
        report = reports[a]
        assert report["n"] == 8 and not any(report["parity"].values())
        p, c, n = (
            report["arms"][w]["groups"]["all"] for w in ("parakeet", "cohere", "nano")
        )
        assert p["witness_empty"] == 2 and p["success"] == 4 + int(i == 2)
        assert n["success"] == 7 and n["time_quiet"] == 1
        assert n["vs_parakeet"]["success"] == dict(gained=3 - int(i == 2), lost=0)
        assert c["witness_empty"] == 2 and c["verifier_late"] == 1
        assert n["text_drift"] == 8 and not n["decision_drift"]
        for j, o in enumerate(ORDERS):
            assert p["orders"][o]["verifier_total_us"] == (10 * i + j) * 8000
            assert n["orders"][o]["verifier_total_us"] == (13_250 + 1000 * j) * 8


def test_only_pj87_prompt_receives_credit(data, archive):
    files = archive[0].copy()
    name = "reverse-wla2-nano.jsonl"
    rows = list(map(json.loads, files[name].splitlines()))
    key = next(k for k, c in data[0].items() if c["goal"] == "f12")
    c = data[0][key]
    rows[list(reversed(data[0])).index(key)]["reply"] = rig.fj.oracle(c)["reply"]
    files[name] = b"".join(map(encode, rows))
    reports = wire.evaluate(*data, None, files)[2]
    assert reports["wla1"] == archive[2]["wla1"]
    assert reports["wla2"]["arms"]["nano"]["groups"]["all"]["success"] == 6
    assert reports["wla2"]["arms"]["nano"]["veto"]["lost_success"] == 1


@pytest.mark.parametrize(
    "fault,code",
    [
        ("order", "wt455w_cases"),
        ("id", "wt455w_position"),
        ("primary", "wt455w_position"),
        ("representable", "wt455w_position"),
        ("drop", "wt455w_position"),
        ("digest", "wt455w_reading"),
        ("begin", "wt455w_reading"),
        ("latency", "wt455w_reading"),
        ("condition", "wt455w_reading"),
        ("common_scene", "wt455w_interval"),
        ("common_interval", "wt455w_interval"),
        ("trace", "ft63_case"),
        ("bits", "wt453s_baseline"),
        ("invalid_read", "ft63j_read"),
        ("missing", "wt455w_interval"),
        ("columns", "wt455w_pcm"),
        ("permutation", "wt455w_pcm"),
        ("text", "ft63j_input"),
        ("time", "wt455w_alternate"),
    ],
)
def test_no_first_execution_with_bad_evidence_in_any_batch(data, fault, code):
    cases, positions, alt = data
    key = next(reversed(cases))
    pos = positions[key]
    reading = pos["readings"]["wla2"]["reverse"]
    clip = reading["clip"]
    d = alt["nano"]["reverse"]
    if fault == "order":
        positions = dict(reversed(positions.items()))
    elif fault == "id":
        pos["id"] = next(iter(cases))
    elif fault == "primary":
        pos["kind"] = "primary"
    elif fault == "representable":
        pos["representable"] = 1
    elif fault == "drop":
        del pos["readings"]["wla1"]
    elif fault == "digest":
        clip["entry"]["key"] = EXTRA
    elif fault == "begin":
        clip["entry"]["begin"] += 1280
        clip["entry"]["end"] += 1280
    elif fault == "latency":
        clip["shadow_ms"] = False
    elif fault == "condition":
        reading["condition"]["fault"] = "ignore_first"
    elif fault in ("common_scene", "common_interval"):
        for block in pos["readings"].values():
            for row in block.values():
                if fault == "common_scene":
                    row["condition"]["scene"] = "delayed"
                else:
                    row["clip"]["entry"].update(
                        begin=-1280, end=clip["item"]["samples"] - 1280
                    )
    elif fault == "trace":
        clip["item"]["trace"]["unrepresentable"] = ["missing"]
    elif fault == "bits":
        reading["bits"]["attempted"] = 1
    elif fault == "invalid_read":
        clip["item"]["reads"][0]["avg_logprob"] = 1.0
    elif fault == "missing":
        for both in alt.values():
            for column in both.values():
                del column[SHARED]
    elif fault == "columns":
        del d[EXTRA]
    elif fault == "permutation":
        alt["nano"]["reverse"] = dict(reversed(d.items()))
    elif fault == "text":
        d[SHARED]["text"] = "a\0b"
    elif fault == "time":
        d[SHARED]["latency_ms"] = math.inf
    else:
        pytest.fail(fault)
    with pytest.raises(Invalid, match=f"^{code}$"):
        wire.evaluate(cases, positions, alt, _never)


@pytest.mark.parametrize(
    "fault,code",
    [
        ("extra", "wt455w_source"),
        ("missing", "wt455w_source"),
        ("readers", "ft63_row"),
        ("passes", "ft63_row"),
        ("primary", "ft63_row"),
        ("permute", "ft63_row"),
        ("digest", "ft63_row"),
        ("drop", "ft63_count"),
        ("newline", "ft63_frame"),
    ],
)
def test_last_case_receipt_rechecked_without_execution(data, archive, fault, code):
    files = archive[0].copy()
    name = RUN[-1]
    rows = files[name].splitlines()
    if fault == "extra":
        files["extra.jsonl"] = files[name]
    elif fault == "missing":
        del files[name]
    elif fault in ("primary", "readers", "passes"):
        other = {
            "primary": "reverse-wla1-parakeet.jsonl",
            "readers": "reverse-base-nano.jsonl",
            "passes": RUN[0],
        }[fault]
        files[name], files[other] = files[other], files[name]
    elif fault == "permute":
        rows[-1], rows[-2] = rows[-2], rows[-1]
        files[name] = b"\n".join(rows) + b"\n"
    elif fault == "digest":
        rows[-1] = encode(dict(json.loads(rows[-1]), input_sha256="0" * 64)).rstrip()
        files[name] = b"\n".join(rows) + b"\n"
    elif fault == "drop":
        files[name] = b"\n".join(rows[:-1]) + b"\n"
    else:
        files[name] = files[name][:-1]
    with pytest.raises(Invalid, match=f"^{code}$"):
        wire.evaluate(*data, _never, files)


def test_latency_changes_do_not_rewrite_the_observed_clock(data, archive):
    for both in data[2]["nano"].values():
        both[SHARED]["latency_ms"] = 1800.0
    files, inputs, reports = wire.evaluate(*data, None, archive[0])
    assert (files, inputs) == archive[:2]
    for a, report in reports.items():
        assert report["arms"]["parakeet"] == archive[2][a]["arms"]["parakeet"]
        assert report["arms"]["nano"]["veto"]["verifier_late"] == 2


def test_cannot_commit_changed_evidence_after_final_execution(data, archive):
    calls = iter(RUN)

    def change(body):
        name = next(calls)
        assert sha(body) == archive[1][name]
        if name == RUN[-1]:
            data[2]["nano"]["reverse"][SHARED]["latency_ms"] += 0.5
        return archive[0][name]

    with pytest.raises(Invalid, match="^wt455w_changed$"):
        wire.evaluate(*data, change)


@pytest.mark.parametrize("fault", ["extra", "unused", "huge", "missing_item"])
def test_invalid_extra_inputs_are_refused_even_before_launch(data, fault):
    _, slots, alts = data
    if fault == "unused":
        alts["nano"]["reverse"][EXTRA]["text"] = "a\0b"
    elif fault == "huge":
        alts["nano"]["forward"][SHARED]["latency_ms"] = 1e308
    elif fault == "missing_item":
        del next(iter(slots.values()))["readings"]["base"]["forward"]["clip"]["item"]
    else:
        for column in next(iter(slots.values()))["readings"].values():
            for row in column.values():
                row["clip"]["entry"]["permission"] = True
    with pytest.raises(
        Invalid, match="ft63j_input|wt455w_alternate|wt455w_reading|wt455w_interval"
    ):
        wire.evaluate(*data, _never)


def test_mutating_during_one_execution_cannot_bias_an_intermediate_score(data, archive):
    state = next(iter(data[0].values()))
    calls = []

    def switch(body):
        name = RUN[len(calls)]
        calls.append(name)
        state["action"] = not state["action"]
        return archive[0][name]

    with pytest.raises(Invalid, match="wt455w_changed"):
        wire.evaluate(*data, switch)
    assert len(calls) == 1
