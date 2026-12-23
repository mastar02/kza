"""KS849. Fail closed on mixed masks, missing receipts and reordered outcomes."""

from copy import deepcopy
from itertools import combinations_with_replacement, product
from math import inf

import pytest

from experiment import Invalid
from hybrid_run import encode, sha
import ssl_temporal_compare as lab
import test_ssl_temporal_deltas as fake

ba1 = fake.ba1
cases = fake.cases
traces = fake.traces


@pytest.fixture
def observed(cases, traces, monkeypatch):
    # KS845 clock fixtures plus the voice and role metadata required by KS825.
    bank = deepcopy(cases)
    for e in fake.grid.hf2.fw.grid():
        bank["hf2"][e.key].update(
            profile=e.profile, voice=e.voice, pair=e.pair, name_onset=26 * fake.F
        )
    for key, row in bank["wn4"].items():
        row.update(
            profile=key.split("-")[-1],
            addressed=row["role"] in ("direct", "negated", "cancel"),
        )
    for key in [*(f"tune-{i}-001-0" for i in range(3)), "holdout-0-000-0"]:
        fake._read(traces, "ba1", key, 31, 0.51, fake.PLUS)
    fake._read(traces, "ba1", fake.HELD, 31, fake.OLD, fake.PLUS)
    fake._read(traces, "ba1", "holdout-0-003-0", 66, 0.51, fake.NEW)
    fake._read(traces, "hf2", "hf2-0-00-0", 33, 0.51, fake.PLUS)
    rival = next(k for k, c in bank["hf2"].items() if c["role"] == "phonetic")
    fake._read(traces, "hf2", rival, 32, 0.51, fake.PLUS)
    fake._read(traces, "ba1", "guard-0-000-0", 30, fake.OLD, fake.PLUS)
    for voice, args in enumerate(
        (
            (26, fake.OLD, fake.PLUS, None),
            (45, 0.51, fake.NEW, 55),
            (34, fake.OLD, fake.PLUS, 36),
            (46, 0.51, fake.NEW, None),
        )
    ):
        fake._read(traces, "wn4", f"wn-{voice}-off-negated-near", *args)
    monkeypatch.setattr(lab.transfer.ssl_guard, "report", lambda *_: {"veto": []})
    return (
        lab.transfer._score(bank, traces[0], fake.OLD, None),
        lab.transfer._score(bank, traces[1], fake.NEW, None),
        fake._check(bank, traces),
    )


@pytest.fixture
def inputs(observed):
    old, new, pairs = observed
    return old["coverage"], new["coverage"], pairs


def test_paired_masks_include_only_the_extra_ba1_slice(inputs):
    a, b, p = inputs
    assert p["ba1"]["f02"]["n"] == 28 and p["ba1"]["f02_holdout"]["n"] == 16
    c = p["wn4"]["negated"]
    assert c["control_both"] == 2 and c["both"] == 1
    assert c["control_advanced"] == c["control_delayed"] == 1
    assert c["control_gained"] == c["control_lost"] == 1
    snapshot = encode(inputs)
    lab._crosscheck(a, b, p)
    assert encode(inputs) == snapshot


@pytest.mark.parametrize(
    "fault",
    ["empty", "missing", "blank", "unknown", "extra", "misplaced", "absent", "hollow"],
)
def test_reject_even_matching_bad_masks(inputs, fault):
    _, _, p = inputs
    if fault in ("empty", "missing", "blank", "unknown"):
        for table in inputs:
            if fault == "empty":
                table.clear()
            elif fault == "missing":
                del table["wn4"]
            elif fault == "blank":
                table["hf2"].clear()
            else:
                table["hf2"]["unknown"] = table["hf2"].pop("off")
    elif fault == "extra":
        p["ba1"]["other"] = p["ba1"]["requests"]
    elif fault == "misplaced":
        p["hf2"]["f02"] = p["ba1"]["f02"]
    elif fault == "absent":
        del p["ba1"]["f02"]
    else:
        p["ba1"]["f02"] = {}
    with pytest.raises(Invalid):
        lab._crosscheck(*inputs)


def test_negative_cells_with_matching_denominators_and_marginals(inputs):
    old, new, pairs = inputs
    for name in ("all", "requests"):
        p = pairs["ba1"][name]
        p.update(both=12, lost=-7, gained=-7, neither=p["n"] + 2)
        assert sum(p[k] for k in ("both", "lost", "gained", "neither")) == p["n"]
        assert old["ba1"][name]["union"] == new["ba1"][name]["union"] == 5
    with pytest.raises(Invalid, match="ks849_counts"):
        lab._crosscheck(*inputs)


@pytest.mark.parametrize(
    "index,key,value",
    [
        (0, "lost", False),
        (0, "reference", 0.0),
        (1, "union", 5.0),
        (2, "lost", True),
        (2, "control_n", False),
        (2, "n", 222.0),
    ],
)
def test_numeric_aliases_do_not_count(inputs, index, key, value):
    row = inputs[index]["ba1"]["requests"]
    assert row[key] == value
    row[key] = value
    with pytest.raises(Invalid, match="ks849_counts"):
        lab._crosscheck(*inputs)


@pytest.mark.parametrize(
    "bank,group,step",
    [
        ("hf2", "off", -1),
        ("ba1", "f02_holdout", 1),
        ("ba1", "f02", 1),
        ("ba1", "off_tune", -1),
        ("ba1", "requests", 1),
    ],
)
def test_matching_marginals_cannot_move_a_transition_outside_its_parent(
    inputs, bank, group, step
):
    row = inputs[2][bank][group]
    for field in ("both", "neither"):
        row[field] += step
    for field in ("lost", "gained"):
        row[field] -= step
    assert min(row.values()) >= 0
    with pytest.raises(Invalid, match="ks849_partition"):
        lab._crosscheck(*inputs)


def _outcomes():
    # Two ordered first times on each side of, and inside, (14, 25].
    # Ties and no crossing (infinity) are possible on either detector.
    for p12, tick in product((13, 14, 15, 25, 26, 27, inf), repeat=2):
        first = min(p12, tick)
        ref, union = 14 < p12 <= 25, 14 < first <= 25
        yield (
            ref,
            tick <= 14,
            14 < tick <= 25,
            25 < tick < inf,
            union and not ref,
            ref and not union,
            tick < p12 == inf,
            tick < p12 < inf,
        )


@pytest.mark.parametrize("n", [1, 2, 3])
def test_coverage_matches_enumerated_first_times(n):
    # Independent oracle over the two detector clocks. An earlier P12
    # can both rescue a late tick and preempt a timely one.
    valid = {
        tuple(map(sum, zip(*waves, strict=True)))
        for waves in combinations_with_replacement(set(_outcomes()), n)
    }
    accepted = set()
    for counts in product(range(n + 1), repeat=8):
        ref, early, timely, late, gained, lost, added, advanced = counts
        silent = n - early - timely - late
        if silent < 0:
            continue
        row = dict(
            n=n,
            reference=ref,
            premature=early,
            timely=timely,
            late=late,
            no_vad=silent,
            vad_no_cross=0,
            union=ref + gained - lost,
            gained=gained,
            lost=lost,
            added=added,
            advanced=advanced,
        )
        try:
            lab._coverage(row)
        except Invalid as exc:
            assert exc.args == ("ks849_counts",)
        else:
            accepted.add(counts)
    assert accepted == valid


@pytest.mark.parametrize(
    "changes",
    [
        {"control_advanced": 0},
        {"control_delayed": 0},
        {"control_advanced": 2, "control_delayed": 0},
        {"control_both": 1},
        {"control_gained": 0},
        {"control_lost": 0},
        {"control_gained": 0, "control_lost": 0},
    ],
)
def test_exposure_counts_bind_both_timing_shifts_even_when_totals_balance(
    inputs, changes
):
    old, new, pairs = (table["wn4"] for table in inputs)
    for label in ("all", "controls", "negated"):
        row = pairs[label]
        row.update(changes)
        # Only 64 of the 320 controls are negations. Balance each group.
        row["control_neither"] = row["control_n"] - sum(
            row["control_" + k] for k in ("both", "gained", "lost")
        )
    lab._partitions("wn4", pairs, lab.run.banks.scopes._CONTROLS["wn4"])
    with pytest.raises(Invalid, match="^ks849_exposure$"):
        lab._exposure(old["negated"], new["negated"], pairs["negated"])
    with pytest.raises(Invalid, match="^ks849_exposure$"):
        lab._crosscheck(*inputs)


def test_unbalanced_control_totals_fail_even_when_timing_shifts_fit(inputs):
    old, new, pairs = (table["wn4"] for table in inputs)
    for label in ("all", "controls", "negated"):
        pairs[label]["control_neither"] -= 1
    lab._partitions("wn4", pairs, lab.run.banks.scopes._CONTROLS["wn4"])
    lab._exposure(old["negated"], new["negated"], pairs["negated"])
    with pytest.raises(Invalid, match="^ks849_exposure$"):
        lab._crosscheck(*inputs)


@pytest.mark.parametrize("inverse", [False, True])
def test_shared_timely_and_shifted_rows_compete_for_joint_exposure(inputs, inverse):
    old, new, pairs = (table["wn4"] for table in inputs)
    for label in ("all", "controls", "negated"):
        # Move the old-only late crossing into the window. All three
        # exposures on that side are now timely, one after a shift.
        old[label].update(late=0, timely=2, gained=2, union=3)
        row = pairs[label]
        row["lost"] += 1
        row["neither"] -= 1
        if inverse:
            old[label], new[label] = new[label], old[label]
            row["lost"], row["gained"] = row["gained"], row["lost"]
            # Any-time losses/gains and shifts are symmetric here.
            assert row["control_lost"] == row["control_gained"] == 1
            assert row["control_advanced"] == row["control_delayed"] == 1
    lab._crosscheck(*inputs)

    # Invent a common timely P12 without adding a common exposure.
    # Both matrices and the two coverage marginals still balance.
    for label in ("all", "controls", "negated"):
        for table in (old, new):
            table[label]["reference"] += 1
            table[label]["union"] += 1
            lab._coverage(table[label])
        pairs[label]["both"] += 1
        pairs[label]["neither"] -= 1
    with pytest.raises(Invalid, match="^ks849_exposure$"):
        lab._crosscheck(*inputs)


def test_no_exposures_on_request_only_groups_even_if_totals_match(inputs):
    for name in ("all", "requests"):
        row = inputs[2]["ba1"][name]
        row["control_n"] += 1
        row["control_neither"] += 1
    with pytest.raises(Invalid, match="ks849_exposure"):
        lab._crosscheck(*inputs)


@pytest.mark.parametrize(
    "index,key",
    [
        (0, "n"),
        (0, "reference"),
        (0, "union"),
        (1, "union"),
        (2, "both"),
        (2, "lost"),
        (2, "gained"),
        (2, "neither"),
    ],
)
def test_pair_cannot_silently_disagree_with_published_coverage(inputs, index, key):
    inputs[index]["ba1"]["requests"][key] += 1
    with pytest.raises(Invalid, match="counts"):
        lab._crosscheck(*inputs)


@pytest.mark.parametrize("missing", ["group", "bank"])
def test_omission_is_not_an_empty_cell(inputs, missing):
    a, b, p = inputs
    (p if missing == "bank" else p["ba1"]).clear()
    with pytest.raises(Invalid, match=missing):
        lab._crosscheck(a, b, p)


def test_never_relabel_an_old_acquisition(tmp_path):
    with pytest.raises(Invalid, match="inputs"):
        lab.compare(tmp_path.resolve(), lab.run._BASE, {})


@pytest.mark.parametrize(
    "mutation",
    [
        "order",
        "previous",
        "neither",
        "absolute",
        "f02",
        "off_tune",
        "hf_off",
        "missing_summary",
        "original",
    ],
)
def test_rebuild_previous_panel_and_bind_every_pair(monkeypatch, observed, mutation):
    old, new, p = observed
    old["threshold"] = 1.0
    actions = []
    prior = dict(order={"a": "a"}, trace="previous")
    obs = dict(order={"a": "a"}, trace="new", reverse=True)
    fit = dict(fitted=dict(cut=2.0, loose=0.5))
    if mutation == "order":
        obs["order"]["a"] = "b"
    if mutation == "neither":
        p["ba1"]["requests"]["neither"] = 0

    if mutation == "missing_summary":
        del new["reports"]["wn4"]["summary"]
    if mutation == "absolute":
        # Relative to P12 the shifts still add up. Absolute exposure does not.
        for group in ("negated", "controls", "all"):
            p["wn4"][group]["control_both"] += 1
            p["wn4"][group]["control_neither"] -= 1
    if mutation == "f02":
        p["ba1"]["f02"]["both"] -= 1
        p["ba1"]["f02"]["neither"] += 1

    if mutation in ("off_tune", "hf_off"):
        # Remove a silent member from *both* coverages and the pairs. The
        # smaller subset still fits requests, but not the verified reports.
        bank = "hf2" if mutation == "hf_off" else "ba1"
        for group in ("off",) if bank == "hf2" else ("off", "off_tune"):
            for report in (old, new):
                counts = report["coverage"][bank][group]
                counts["n"] -= 1
                counts["no_vad"] -= 1
            p[bank][group]["n"] -= 1
            p[bank][group]["neither"] -= 1

    def validate(root, targets, trace, order, reverse):
        assert trace == "new" and reverse
        actions.append("validate")
        return {"a": "b"}

    def score(cases, trace, threshold, guard):
        assert cases == {"a": "b"}
        actions.append(threshold)
        out = deepcopy(old) if trace == "previous" else dict(new, threshold=threshold)
        if mutation == "previous" and trace == "previous":
            out["threshold"] = 1
        return out

    def compare(cases, previous, candidate, base, cut):
        assert (previous, candidate, base, cut) == ("previous", "new", 1.0, 2.0)
        actions.append("pair")
        return p

    monkeypatch.setattr(lab.transfer.ssl_traces, "validate", validate)
    monkeypatch.setattr(lab.transfer, "_score", score)
    monkeypatch.setattr(lab.deltas, "compare", compare)
    args = (None, prior, obs, fit, old, {}, {})
    if mutation == "original":
        assert lab._panel(*args)["paired"] == p
        assert actions == ["validate", 1.0, 2.0, 0.5, "pair"]
    else:
        with pytest.raises(
            Invalid,
            match={"order": "order", "previous": "previous", "neither": "counts"}.get(
                mutation, "reports"
            ),
        ):
            lab._panel(*args)


@pytest.mark.parametrize("fault", [None, "changed", "different", "calibration", "io"])
def test_two_directions_and_rejections_are_always_audited(monkeypatch, tmp_path, fault):
    root = tmp_path.resolve()
    flags = []
    raw = b"synthetic"
    pin = sha(raw)
    (root / "rc832mh1.json").write_bytes(raw)
    fit = dict(fitted=dict(cut=2.0))
    iterations = {
        d: dict(trace={}, order={}, resources=d) for d in ("forward", "inverse")
    }
    labels = {"classes": [0] * 9}
    monkeypatch.setattr(lab, "_REPORT", pin)
    monkeypatch.setattr(lab.run, "_source", lambda: {})
    monkeypatch.setattr(lab.run.acq.net, "inventory", lambda *_: None)
    monkeypatch.setattr(lab.run.acq, "_targets", lambda *_: {})
    monkeypatch.setattr(lab.transfer, "_corpus", lambda *_: (set(),))
    monkeypatch.setattr(lab.run, "_reference", lambda *_: {})
    monkeypatch.setattr(lab.seals, "read", lambda *_: (fit, iterations))
    monkeypatch.setattr(lab.phases, "verify", lambda *_: labels)
    monkeypatch.setattr(lab.cuts, "passes", lambda *_: fault != "calibration")
    monkeypatch.setattr(
        lab, "_previous", lambda *_: (dict(pins={}, strict={}), iterations)
    )
    monkeypatch.setattr(lab.transfer.ssl_guard, "prepare", lambda *_: None)
    monkeypatch.setattr(lab.transfer, "_paths", lambda *_: {})
    monkeypatch.setattr(
        lab.transfer.ssl_timing,
        "report",
        lambda d, trace: dict(veto=["budget"] if d == "inverse" else []),
    )

    def panel(root, prior, obs, *args):
        flags.append(obs["resources"])
        if len(flags) == 2:
            if fault == "changed":
                (root / "rc832mh1.json").write_bytes(b"other")
            if fault == "io":
                raise OSError("detail")
        return dict(
            strict=dict(veto=["safety"]),
            diagnostic=dict(veto=["diagnostic_only"]),
            paired={"value": int(fault == "different" and len(flags) > 1)},
        )

    monkeypatch.setattr(lab, "_panel", panel)
    if fault in ("changed", "different", "io"):
        reason = {"changed": "drift", "different": "repeat", "io": "file"}[fault]
        with pytest.raises(Invalid, match="ks849_" + reason):
            lab.compare(root, "new", {})
    else:
        report = lab.compare(root, "new", {})
        assert encode(report["training"]) == encode(labels)
        assert report["veto"] == (
            ["internal_coverage"] if fault == "calibration" else []
        ) + ["safety", "inverse_budget"]
        assert report["internal_pass"] is (fault != "calibration")
        assert report["synthetic_only"] is True
        assert report["production_authorized_by_report"] is False
    assert flags == ["forward", "inverse"]
