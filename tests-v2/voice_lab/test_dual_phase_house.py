"""SF-W2-H. Synthetic MA1 cases, sealed in-memory reader and simulated TR1 only."""

from copy import deepcopy
from itertools import product
import json
from types import SimpleNamespace

import pytest

import dual_phase_house as lab
from experiment import Invalid
from hybrid_run import encode, sha
import test_dual_phase_events as fake
from test_transition_score import trial

cases = fake.cases
ORDERS = ("forward", "reverse")
ARMS = ("single", "dual")
COUNTS = {
    "forward": {"single": 337, "dual": 358},
    "reverse": {"single": 333, "dual": 358},
}
INITIALS = ("off_off", "off_on", "on_off", "on_on")
MODES = ("silent", "turn_on", "turn_off")
PRODUCER = "6" * 40


def _schedule():
    states = list(product(INITIALS, MODES))
    states.remove(("on_off", "silent"))
    cells = [(i, m, a) for i, m in [("on_off", "silent"), *states] for a in ARMS]
    return tuple(
        (f"{d}-{i}-{a}-{m}.jsonl", f"input-{d}-{a}.jsonl", i, m)
        for d, sequence in (("forward", cells), ("reverse", reversed(cells)))
        for i, m, a in sequence
    )


def _populate(cases, order, arm, initial):
    # Intervals 0 and 1 share a wave but not its boundaries. Wave 1 has
    # no publication. The union of the arms is exactly 362 intervals.
    events = {k: fake.idle(c) for k, c in cases.items()}
    reads, rows = {}, {}
    keys = list(cases)
    places = range(COUNTS[order][arm]) if arm == "single" else range(4, 362)
    for n in places:
        key = keys[0 if n == 1 else n]
        opts = dict(start=20 * fake.F, secondary=n >= 337)
        if n == 1:
            opts.update(start=49 * fake.F, end=84 * fake.F)
        if n in (0, 1):
            opts["label"] = "none"
        row = trial((cases, events, reads, rows), key, initial, **opts)
        if n == 1:
            trace = events[key]["trace"]
            trace[34], trace[61] = trace[61], trace[34]
        row.update(
            decision_ms=1, observation_ms=251 if row["playback"] == "silent" else 3
        )
    if order == "reverse":
        for read in reads.values():
            read["cpu_ms"] += 1
    return events, reads, rows


@pytest.fixture(scope="module")
def data(cases):
    native, canonical, bodies, passes = {}, {}, {}, {}
    for order in ORDERS:
        streams = passes[order] = {}
        columns = {}
        for arm in ARMS:
            for initial in INITIALS:
                events, reads, rows = _populate(cases, order, arm, initial)
                src = f"input-{order}-{arm}.jsonl"
                direct = b"".join(map(encode, reads.values()))
                assert canonical.setdefault(src, direct) == direct
                streams.setdefault(arm, list(events.values()))
                keys = reversed(cases) if order == "reverse" else iter(cases)
                columns[arm] = b"".join(
                    encode(reads[k, j])
                    for k in keys
                    for j in range(len(events[k]["clips"]))
                )
                pin = list(bytes.fromhex(sha(direct)))
                for mode in MODES:
                    bodies[f"{order}-{initial}-{arm}-{mode}.jsonl"] = b"".join(
                        encode(
                            dict(
                                r,
                                input_sha256=pin,
                                suggestion=None if mode == "silent" else mode,
                            )
                        )
                        for r in rows.values()
                    )
        assert (
            len(
                {
                    (e["id"], c["start"], c["end"])
                    for stream in streams.values()
                    for e in stream
                    for c in e["clips"]
                }
            )
            == 362
        )
        manifest, run = lab.reads._layout(cases, streams, order)
        native[order] = manifest, run, {a: columns[a] for a in run}
    meta = dict(seal=lab.CAPTURE, events=lab.bind.phase.summarize(cases, passes))
    records = {
        order: dict(
            schema="nexa-synthetic-dual-phase-reads-v1",
            synthetic_only=True,
            production_authorized_by_report=False,
            order=order,
            source={"git": lab.READER},
            signals=640,
            deliveries=sum(COUNTS[order].values()),
            unique_pairs=362,
            files={a: sha(raw) for a, raw in native[order][2].items()},
            capture=deepcopy(meta),
        )
        for order in ORDERS
    }
    assert len(set(canonical.values())) == 4 and len(bodies) == 48
    return SimpleNamespace(
        native=native, canonical=canonical, bodies=bodies, records=records
    )


def _driver(data, tmp_path, monkeypatch):
    root = tmp_path.resolve() / "lab"
    root.mkdir(mode=0o700)
    d = SimpleNamespace(
        root=root,
        out=root / "sfw2-check",
        brain=root / "mock",
        records=deepcopy(data.records),
        raw=data.native.copy(),
        reads=[],
        dispatch=[],
    )
    pins = {}

    def seal():
        pins.update({order: sha(encode(record)) for order, record in d.records.items()})

    d.seal = seal
    seal()
    monkeypatch.setattr(lab, "READS", pins)

    def restore(folder, label, pin, order, out, seal, *, reader):
        assert (folder, label, pin) == (root, "rc52sf2n1a", lab.CAPTURE)
        assert out == root / f"sfw2-r1-{order}" and (seal, reader) == (
            pins[order],
            lab.READER,
        )
        d.reads.append(order)
        return *d.raw[order], d.records[order]

    def forbidden(*args, **kwargs):
        pytest.fail("unexpected simulation")

    def simulate(brain, version, src, dest, pin, initial, mode):
        assert brain == d.brain and version == "50"
        assert src.read_bytes() == data.canonical[src.name]
        assert pin == sha(data.canonical[src.name])
        d.dispatch.append((dest.name, src.name, initial, mode))
        raw = data.bodies[dest.name]
        lab.house.publish(dest, raw)
        return sha(raw)

    monkeypatch.setattr(lab.reads, "run", restore)
    monkeypatch.setattr(
        lab.house.exp, "source", lambda: dict(git=PRODUCER, dirty=False)
    )
    d.set_execution = lambda yes: monkeypatch.setattr(
        lab.house.frozen, "execute", simulate if yes else forbidden
    )
    d.set_execution(False)
    d.main = lambda *args: lab.main(list(map(str, (d.root, d.out, *args))))
    return d


@pytest.fixture
def driver(data, tmp_path, monkeypatch):
    return _driver(data, tmp_path, monkeypatch)


@pytest.fixture(scope="module")
def bound(data, tmp_path_factory):
    with pytest.MonkeyPatch.context() as patch:
        d = _driver(data, tmp_path_factory.mktemp("bound"), patch)
        return lab.load(d.root)


def test_full_synthetic_contract_restores_both_orders_and_unions_their_vetoes(
    driver, data, capsys
):
    d = driver
    assert lab.schedule() == _schedule()
    batch = lab.load(d.root)
    assert tuple(d.reads) == ORDERS
    assert batch.columns == data.canonical
    assert d.raw["reverse"][2]["single"] != batch.columns["input-reverse-single.jsonl"]
    assert batch.metadata["publications"] == COUNTS
    assert batch.metadata["events"] == d.records["forward"]["capture"]["events"]
    assert batch.metadata["prior_blockers"] == batch.metadata["events"]["blockers"]
    d.set_execution(True)
    assert d.main("--brain", d.brain) == 0
    assert tuple(d.dispatch) == _schedule()
    body = (d.out / "index.json").read_bytes()
    pin = sha(body)
    assert capsys.readouterr().out == pin + "\n"
    index = json.loads(body)
    assert index["suite"] == "sfw2" and index["version"] == "50"
    assert index["evidence"] == batch.metadata and index[
        "simulation"
    ] == lab.house.frozen.identity("50")
    assert index["output_sha256"] == {name: sha(v) for name, v in data.bodies.items()}
    outcome = index["outcome"]
    result = outcome["comparison"]
    assert (
        result["per_condition"]["requests"]
        == result["per_condition"]["controls"]
        == 320
    )
    assert (
        result["primary_pass"] == "forward"
        and result["production_authorized_by_report"] is False
    )
    assert result["per_condition"]["actions"] == 288
    assert result["per_condition"]["queries"] == 32
    prior = set(batch.metadata["prior_blockers"])
    assert prior and outcome["blockers"] == sorted(prior | set(result["blockers"]))
    for order in ORDERS:
        assert len(result["timing"][order]) == 24
        for initial, mode, arm in product(INITIALS, MODES, ARMS):
            timing = result["timing"][order][f"{initial}-{arm}-{mode}.jsonl"]
            assert (
                timing["decision_ms"]["n"]
                == timing["observation_ms"]["n"]
                == COUNTS[order][arm]
            )
    assert not any(secret in body for secret in (b"blind-", b"light.fixture", b"Nexa"))
    d.set_execution(False)
    assert d.main("--verify", pin, "--producer", PRODUCER) == 0
    out, err = capsys.readouterr()
    assert out == pin + "\n" and not err

    # Reseal the altered outcome so this reaches semantic replay, not an
    # earlier hash failure. Even a plausible pooled count is inadmissible.
    result["per_condition"].update(requests=640, controls=640)
    tampered = encode(index)
    (d.out / "index.json").write_bytes(tampered)
    d.reads.clear()
    assert d.main("--verify", sha(tampered), "--producer", PRODUCER) == 1
    assert tuple(d.reads) == ORDERS * 2
    assert capsys.readouterr() == ("", "sfw2_house_failed\n")
    assert (d.out / "index.json").read_bytes() == tampered


@pytest.mark.parametrize(
    "field,value",
    [
        ("order", "forward"),
        ("source", dict(git="7" * 40)),
        ("synthetic_only", 1),
        ("production_authorized_by_report", 0),
        ("signals", 639),
        ("unique_pairs", 361),
        ("seal", "4" * 64),
        ("events", dict(blockers=[])),
    ],
)
def test_resealed_read_must_describe_the_same_experiment(driver, field, value):
    r = driver.records["reverse"]
    target = r["capture"] if field in ("seal", "events") else r
    if field == "events":
        # A valid-shaped second report cannot replace the first.
        value = target[field] | value
    assert encode(target[field]) != encode(value)
    target[field] = value
    driver.seal()
    with pytest.raises(Invalid, match="^sfw2_acquisition$"):
        lab.load(driver.root)
    assert tuple(driver.reads) == ORDERS


def test_changed_unsealed_record_is_rejected_before_dispatch(driver, capsys):
    driver.records["forward"]["private_marker"] = "not-for-stderr"
    assert driver.main("--brain", driver.brain) == 1
    assert capsys.readouterr() == ("", "sfw2_house_failed\n")
    assert driver.reads == ["forward"] and not list(driver.root.iterdir())


@pytest.mark.parametrize(
    "fault",
    [
        "manifest",
        "arm_order",
        "wrong_arm",
        "already_sorted",
        "clip_order",
        "lost_read",
        "lost_delivery",
    ],
)
def test_raw_reverse_association_must_survive_before_normalization(driver, data, fault):
    manifest, events, columns = driver.raw["reverse"]
    events, columns = events.copy(), columns.copy()
    rows = columns["single"].splitlines(keepends=True)
    error = "sfw2_binding"
    if fault == "manifest":
        manifest = dict(reversed(manifest.items()))
    elif fault == "arm_order":
        columns = dict(reversed(columns.items()))
    elif fault == "wrong_arm":
        columns["single"] = columns["dual"]
    elif fault == "already_sorted":
        columns["single"] = data.canonical["input-reverse-single.jsonl"]
    elif fault == "clip_order":
        assert len(events["single"][-1]["clips"]) == 2
        rows[-2:] = rows[-2:][::-1]
        columns["single"] = b"".join(rows)
    else:
        columns["single"] = b"".join(rows[1:])
        if fault == "lost_delivery":
            # Remove the corresponding event, too. This leaves a consistent
            # binding; the campaign's external publication count must fail.
            stream = events["single"] = events["single"].copy()
            j = next(j for j, e in enumerate(stream) if e["clips"])
            assert len(stream[j]["clips"]) == 1
            stream[j] = fake.idle(manifest[stream[j]["id"]])
            driver.records["reverse"]["deliveries"] -= 1
            error = "sfw2_count"
    driver.raw["reverse"] = manifest, events, columns
    driver.records["reverse"]["files"] = {a: sha(raw) for a, raw in columns.items()}
    driver.seal()
    with pytest.raises(Invalid, match=f"^{error}$"):
        lab.load(driver.root)


@pytest.mark.parametrize(
    "fault", ["clip_order", "missing", "state", "suggestion", "arm", "pass"]
)
def test_receipt_cells_cannot_replace_each_other(bound, data, fault):
    files = data.bodies.copy()
    name = "forward-off_off-single-silent.jsonl"
    if fault == "pass":
        # The dual orders have equal length and identical interval identities.
        name = "forward-off_off-dual-silent.jsonl"
        other = files[name.replace("forward", "reverse")]
        assert other != files[name] and len(other.splitlines()) == len(
            files[name].splitlines()
        )
        files[name] = other
    elif fault in {"clip_order", "missing"}:
        lines = files[name].splitlines(keepends=True)
        assert len(data.native["forward"][1]["single"][0]["clips"]) == 2
        lines[:2] = lines[1::-1] if fault == "clip_order" else lines[:1]
        files[name] = b"".join(lines)
    else:
        before, after = {
            "state": ("off_off", "off_on"),
            "suggestion": ("silent", "turn_off"),
            "arm": ("single", "dual"),
        }[fault]
        files[name] = files[name.replace(before, after)]
    with pytest.raises(Invalid, match="^sfw2_house_binding$"):
        bound.score(files)


@pytest.mark.parametrize(
    "field,value",
    [
        ("schema", "nexa-synthetic-dual-phase-events-v1"),
        ("synthetic_only", 1),
        ("primary_pass", "reverse"),
        ("independent_validation", 0),
        ("physical_actions_measured", True),
        ("production_authorized_by_report", True),
        ("blockers", "drift"),
        ("blockers", [""]),
        ("blockers", [True]),
        ("requests", 319),
        ("controls", 321),
        # Guard the scorer boundary independently of the current producer,
        # which builds these counts and veto codes from a frozen MA1 grid.
        pytest.param("requests", 320.0, id="scorer-float-requests"),
        pytest.param("controls", 320.0, id="scorer-float-controls"),
        pytest.param("actions", 0, id="scorer-actions"),
        pytest.param("queries", 320, id="scorer-queries"),
        pytest.param("blockers", ["not a valid code"], id="scorer-free-text"),
        pytest.param("actions", 288.0, id="float-actions"),
        pytest.param("queries", 32.0, id="float-queries"),
        pytest.param("blockers", ["new_contról"], id="non-ascii"),
        pytest.param("blockers", ["risk_Change"], id="mixed-case"),
        pytest.param("blockers", ["risk__change"], id="empty-code-part"),
        pytest.param("blockers", ["risk_change_"], id="trailing-separator"),
        pytest.param("blockers", ["a" * 65], id="long-code"),
        pytest.param("blockers", [f"risk_{i:02}" for i in range(65)], id="too-many"),
        pytest.param("blockers", ["risk_duplicate"] * 2, id="duplicate"),
        pytest.param(
            "blockers", ["risk_duplicate", "proposal_sensitive"], id="unsorted"
        ),
    ],
)
def test_house_scope_and_population_are_checked_before_output(
    bound, data, monkeypatch, field, value
):
    report = dict(
        schema="nexa-synthetic-dual-phase-house-v1",
        synthetic_only=True,
        primary_pass="forward",
        independent_validation=False,
        physical_actions_measured=False,
        production_authorized_by_report=False,
        blockers=[],
        per_condition=dict(requests=320, controls=320, actions=288, queries=32),
    )
    monkeypatch.setattr(lab.bind, "summarize", lambda inputs, bodies: report)
    assert bound.score(data.bodies)["blockers"] == bound.metadata["prior_blockers"]
    population = field in report["per_condition"]
    (report["per_condition"] if population else report)[field] = value
    code = "sfw2_population" if population else "sfw2_scope"
    with pytest.raises(Invalid, match=f"^{code}$"):
        bound.score(data.bodies)


def test_distinct_house_veto_cannot_erase_or_duplicate_acquisition_vetoes(
    bound, data, monkeypatch
):
    prior = bound.metadata["prior_blockers"]
    assert prior and "proposal_sensitive" not in prior
    seen = []

    def summarize(inputs, bodies):
        for order in ORDERS:
            assert inputs[order][2] == {
                a: data.canonical[f"input-{order}-{a}.jsonl"] for a in ARMS
            }
            assert {order + "-" + k: v for k, v in bodies[order].items()} == {
                k: v for k, v in data.bodies.items() if k.startswith(order + "-")
            }
        seen.append(True)
        return dict(
            schema="nexa-synthetic-dual-phase-house-v1",
            synthetic_only=True,
            primary_pass="forward",
            independent_validation=False,
            physical_actions_measured=False,
            production_authorized_by_report=False,
            blockers=sorted([prior[0], "proposal_sensitive"]),
            per_condition=dict(requests=320, controls=320, actions=288, queries=32),
        )

    monkeypatch.setattr(lab.bind, "summarize", summarize)
    assert bound.score(dict(reversed(data.bodies.items())))["blockers"] == sorted(
        prior + ["proposal_sensitive"]
    )
    assert seen == [True]


def test_consistent_unauthorized_capture_still_blocked(driver):
    for record in driver.records.values():
        record["capture"]["events"]["physical_actions_measured"] = 0
    driver.seal()
    with pytest.raises(Invalid, match="^sfw2_scope$"):
        lab.load(driver.root)
    assert tuple(driver.reads) == ORDERS


def test_duplicate_mode_cannot_silently_erase_a_condition(monkeypatch):
    monkeypatch.setattr(lab.bind.proof, "MODES", ["silent", "turn_off", "turn_off"])
    with pytest.raises(Invalid, match="^sfw2_cells$"):
        lab.schedule()
