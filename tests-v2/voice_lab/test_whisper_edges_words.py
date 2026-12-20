"""WLA6-L. Synthetic manifests and in-memory token projections only."""

from copy import deepcopy

import pytest

from experiment import Invalid
from hybrid_run import encode, sha
import measure
import test_whisper_edges_inputs as fixture
import whisper_edges_words as w

matrix = fixture.matrix
bundle = fixture.bundle
lab = fixture.lab
F = fixture.F


def test_audit_enumerators_against_the_two_sealed_fixture_banks(lab, monkeypatch):
    table = w.cases(lab.root)
    w.check_order(lab.root, table)
    pcm, layout, overlap = w.inputs.load(lab.root)
    # The fixture alone uses a shorter BA1 waveform and its own FJ1 seal.
    _, info = w.transfer_score.fj._matrix(table["ba1"])
    monkeypatch.setattr(w.journey_inputs, "MATRIX", info["matrix_sha256"])
    groups = w.cohorts(table, layout, overlap)
    assert groups["vd54"]["failed"] == {90, 91, 144, 145}
    assert not groups["ba1"]["failed"]
    assert w._catalog(table, layout, overlap)[1] == list(pcm)
    for bank in w.BANKS:
        clean = groups[bank]["clean_request"] | groups[bank]["clean_control"]
        data = overlap[bank]["wla2"]
        for hits in (
            data["wave_pcm"],
            data["normalized_text"],
            *data["clip_pcm"].values(),
        ):
            assert clean.isdisjoint(hits["positions"])


@pytest.mark.parametrize("bank", w.BANKS)
def test_order_audit_fails_on_a_swapped_case_or_omitted_ending(
    bank, matrix, monkeypatch, tmp_path
):
    table = {"ba1": list(matrix.values()), "vd54": w._design()}
    for b in w.BANKS:
        monkeypatch.setattr(
            w.inputs,
            "_" + b,
            lambda _, rows=table[b].copy(): ((r, None, None) for r in rows),
        )
    rows = table[bank]
    rows[0], rows[2] = rows[2], rows[0]
    with pytest.raises(Invalid):
        w.check_order(tmp_path, table)
    rows[0], rows[2] = rows[2], rows[0]
    rows.pop()
    with pytest.raises(Invalid):
        w.check_order(tmp_path, table)


def _clip(bank, index, start, closed):
    return dict(
        key=sha(encode([bank, index, start])),
        start=start * F,
        end=(start + 8) * F,
        closed=closed,
    )


@pytest.fixture(scope="module")
def inventory(matrix):
    table = {"ba1": list(matrix.values()), "vd54": w._design()}
    grid = {b: [dict.fromkeys(w.VIEWS) for _ in rows] for b, rows in table.items()}
    left = dict(reference=44, variant=88, control=180)
    holes = {90, 91, 144, 145}
    for i, c in enumerate(table["ba1"]):
        if left[c["cohort"]]:
            grid["ba1"][i]["native"] = _clip("ba1", i, 0, None)
            left[c["cohort"]] -= 1
    for i in set(range(202)) - holes:
        grid["vd54"][i]["native"] = _clip("vd54", i, 0, None)
    off = [
        i
        for i, c in enumerate(table["ba1"])
        if c["goal"] == "f02" and c["cohort"] == "reference"
    ]
    for j, i in enumerate(off):
        row = grid["ba1"][i]
        if j != 5:
            row["short"] = _clip("ba1", i, 1, j < 3)
        if j != 4:
            row["pause"] = _clip("ba1", i, 2, j != 1)
    bare = next(
        i
        for i, c in enumerate(table["ba1"])
        if not c["request"] and measure.words(c["text"])[:1] != ["nexa"]
    )
    grid["ba1"][bare]["pause"] = _clip("ba1", bare, 2, True)
    # Different profiles may share an input, but never a denominator slot.
    for i in (82, 83):
        grid["vd54"][i]["short"] = _clip("vd54", 82, 1, False)
    first = {sha(encode(i)) for i in range(2160)}
    extra = {sha(encode(-i - 1)) for i in range(2160)}
    first.add(grid["ba1"][off[0]]["short"]["key"])
    extra.add(grid["vd54"][82]["short"]["key"])
    training = (
        (first, ("test only",) * 2160),
        (extra, (table["vd54"][90]["text"],) * 2160),
        {("x", 0), ("y", 0), ("z", 0)},
    )
    overlap = {}
    for b, rows in table.items():
        waves = [
            None if b == "vd54" and i in holes else sha(encode([b, i]))
            for i in range(len(rows))
        ]
        overlap[b] = w.inputs._overlap(b, rows, waves, grid[b], training)
    keys = list(
        dict.fromkeys(
            part["key"]
            for col in grid.values()
            for row in col
            for part in row.values()
            if part
        )
    )
    passes = {
        order: {arm: [("", True)] * len(keys) for arm in w.ARMS} for order in w.ORDERS
    }

    def read(arm, bank, i, view, text, ended=True):
        key = grid[bank][i][view]["key"]
        passes["forward"][arm][keys.index(key)] = (text, ended)

    exact = "¡NEXA! APAGA la LUZ."
    read("base", "ba1", off[0], "short", exact)
    read("wla1", "ba1", off[1], "short", exact)
    read("wla1", "ba1", off[2], "short", exact, False)
    read("wla1", "ba1", off[3], "short", " ... ")
    read("wla1", "ba1", off[5], "pause", exact)
    read("wla2", "ba1", bare, "pause", "Nexa")
    read("base", "ba1", bare, "pause", "alias-sentinel")
    read("wla1", "vd54", 82, "short", table["vd54"][82]["text"])
    return table, grid, overlap, keys, passes


@pytest.fixture
def batch(inventory, monkeypatch):
    monkeypatch.setattr(w.journey_inputs, "MATRIX", fixture.ba1.FAKE)
    return deepcopy(inventory)


@pytest.fixture(scope="module")
def result(inventory):
    with pytest.MonkeyPatch.context() as m:
        m.setattr(w.journey_inputs, "MATRIX", fixture.ba1.FAKE)
        snapshot = encode(inventory)
        out = w.report(*inventory)
        assert snapshot == encode(inventory)
        return out


def test_groups_follow_each_bank_without_merging_repetitions_or_holes(batch):
    groups = w.cohorts(*batch[:3])
    for b, n, counts in (
        ("ba1", 1204, (222, 982, 80, 142, 28, 6, 6, 120, 160, 90)),
        ("vd54", 240, (120, 120, 48, 72, 24, 4, 4, 80, 80, 0)),
    ):
        g = groups[b]
        assert all(type(s) is frozenset for s in g.values())
        assert g["request"].isdisjoint(g["control"])
        assert g["request"] | g["control"] == set(range(n))
        assert g["reference"] | g["variant"] == g["request"]
        assert g["off_literal"] | g["off_variant"] == g["off_local"]
        assert (
            tuple(
                len(g[k])
                for k in (
                    "request",
                    "control",
                    "reference",
                    "variant",
                    "off_local",
                    "off_literal",
                    "desk_off_literal",
                    "holdout_request",
                    "holdout_control",
                    "missed",
                )
            )
            == counts
        )
        assert g["missed"].isdisjoint(g["failed"])
    assert {82, 83, 90, 91}.isdisjoint(groups["vd54"]["clean_request"])
    # One clip overlap and six normalized repeats of the VD54 training script.
    assert batch[2]["ba1"]["wla2"]["normalized_text"]["count"] == 6
    assert len(groups["ba1"]["clean_request"]) == 222 - 6 - 1


def test_overlap_follows_the_same_script_or_signal_even_across_views(batch):
    table, grid, overlap = batch[:3]
    # Plausible totals within each column, but the same PCM has no hit in pause.
    grid["vd54"][82]["pause"] = grid["vd54"][82]["short"].copy()
    overlap["vd54"]["present"]["pause"] += 1
    with pytest.raises(Invalid):
        w.cohorts(table, grid, overlap)
    for arm in ("wla2_extra", "wla2"):
        overlap["vd54"][arm]["clip_pcm"]["pause"] = dict(
            count=1, distinct=1, positions=[82]
        )
    w.cohorts(table, grid, overlap)
    # Consistent internally in BA1, but the overlapping normalized VD54 script
    # must also be excluded from the BA1 clean population.
    for arm in ("wla2_extra", "wla2"):
        overlap["ba1"][arm]["normalized_text"] = dict(count=0, distinct=0, positions=[])
    with pytest.raises(Invalid):
        w.cohorts(table, grid, overlap)


def test_real_native_cap_allows_a_final_partial_frame_only_for_vd54(batch):
    clip = batch[1]["vd54"][0]["native"]
    clip["end"] = 80000 + F
    w.cohorts(*batch[:3])
    clip["end"] -= 1
    with pytest.raises(Invalid):
        w.cohorts(*batch[:3])


def test_missing_empty_truncated_and_open_do_not_become_exact(result):
    bank = result["banks"]["ba1"]
    arm = bank["forward"]["by_view"]["short"]["wla1"]["off_literal"]
    assert {k: s["n"] for k, s in arm.items()} == dict(
        all=6, present=5, delivered=4, open=2, closed=3
    )
    all_rows = arm["all"]
    assert all_rows["exact"] == all_rows["initial_nexa"] == 1
    assert all_rows["empty"] == 3 and all_rows["nonword_only"] == 1
    assert all_rows["unpublished"] == all_rows["truncated"] == 1
    assert all_rows["word_errors"] == 20 and all_rows["reference_words"] == 24
    assert all_rows["wer_pct"] == 83.33 and arm["present"]["wer_pct"] == 80
    assert arm["delivered"]["wer_pct"] == 75 and not arm["delivered"]["truncated"]
    assert arm["closed"]["truncated"] == 1 and arm["open"]["nonword_only"] == 1
    assert (
        bank["reverse"]["by_view"]["short"]["wla1"]["off_literal"]["all"]["exact"] == 0
    )
    assert "closed" not in bank["forward"]["by_view"]["native"]["base"]["request"]


def test_zero_net_changes_and_new_crops_are_traced_on_paired_positions(result):
    bank = result["banks"]["ba1"]["forward"]
    delta = bank["vs_base"]["short"]["wla1"]["off_literal"]
    assert delta["all"]["exact"] == dict(gained=1, lost=1, both=0, neither=4)
    assert delta["all"]["initial_nexa"] == delta["all"]["exact"]
    assert delta["all"]["added_errors"] == delta["all"]["removed_errors"] == 4
    assert delta["all"]["truncated"]["gained"] == 1
    pause = bank["short_to_pause"]["wla1"]["off_literal"]
    assert pause["appeared"] == pause["disappeared"] == 1
    assert pause["all"]["exact"] == delta["all"]["exact"]
    assert pause["present"]["n"] == 4 and pause["present"]["exact"]["gained"] == 0
    assert pause["closed"]["n"] == 2 and pause["open"]["n"] == 0
    assert pause["delivered"]["n"] == 3 and pause["delivered"]["exact"]["lost"] == 1


def test_name_only_on_control_is_not_exact_and_is_reported_separately(result):
    bank = result["banks"]["ba1"]["forward"]
    c = bank["by_view"]["pause"]["wla2"]["control"]["delivered"]
    assert c["initial_nexa_without_address"] == c["name_alone"] == 1
    assert c["initial_nexa_correct"] == c["exact"] == 0
    assert (
        bank["vs_base"]["pause"]["wla2"]["control"]["all"][
            "initial_nexa_without_address"
        ]["gained"]
        == 1
    )
    assert (
        w._score(
            measure.words("Nexa, dejá la luz al cuarenta por ciento"),
            ("NÉXA dejá la luz al 40%", True),
            False,
        )["exact"]
        == 1
    )
    for alias in ("Anexa", "Nexo", "dije Nexa"):
        assert not w._score(["nexa"], (alias, True), False)["initial_nexa"]


def test_two_profiles_count_twice_one_key_and_failed_text_still_costs(result):
    bank = result["banks"]["vd54"]["forward"]["by_view"]["short"]["wla1"]
    assert bank["off_literal"]["open"]["exact"] == bank["request"]["present"]["n"] == 2
    assert not bank["clean_request"]["present"]["n"]
    assert bank["clean_request"]["present"]["wer_pct"] is None
    assert bank["request"]["all"]["failed"] == bank["control"]["all"]["failed"] == 2
    assert bank["request"]["all"]["unpublished"] == 116
    assert bank["control"]["all"]["wer_pct"] == 100


def test_aggregate_publication_has_no_identifiers_or_text(result, inventory):
    payload = encode(result)
    assert len(payload) < 8 << 20
    for secret in (
        b"positions",
        b"alias-sentinel",
        inventory[3][0].encode(),
        inventory[0]["ba1"][0]["id"].encode(),
        b"Nexa",
    ):
        assert secret not in payload
    assert result["synthetic_only"] is True
    assert (
        result["production_authorized_by_report"]
        is result["independent_validation"]
        is False
    )


@pytest.mark.parametrize(
    "change",
    [
        lambda t, g, x, k, p: t["ba1"].reverse(),
        lambda t, g, x, k, p: t["vd54"].pop(),
        lambda t, g, x, k, p: t["vd54"][0].update(request=1),
        lambda t, g, x, k, p: g["vd54"][90].update(short=_clip("vd54", 90, 2, True)),
        lambda t, g, x, k, p: g["vd54"][0].update(native=None),
        lambda t, g, x, k, p: g["vd54"][82]["short"].update(closed=1),
        lambda t, g, x, k, p: g["vd54"][82]["short"].update(end=10 * F),
        lambda t, g, x, k, p: g["ba1"][0]["native"].update(closed=False),
        lambda t, g, x, k, p: g["ba1"][0]["native"].update(start=False),
        lambda t, g, x, k, p: x["vd54"]["present"].update(short=1),
        lambda t, g, x, k, p: x["vd54"]["wla2"]["clip_pcm"]["short"].update(
            count=0, distinct=0, positions=[]
        ),
        lambda t, g, x, k, p: x["vd54"]["wla2"]["normalized_text"]["positions"].append(
            91
        ),
        lambda t, g, x, k, p: k.reverse(),
        lambda t, g, x, k, p: k.append(k[0]),
    ],
)
def test_rejects_reordering_fabricated_edges_or_drift(batch, change):
    change(*batch)
    with pytest.raises(Invalid):
        w.report(*batch)


@pytest.mark.parametrize(
    "change",
    [
        lambda p: p.pop("reverse"),
        lambda p: p["reverse"].update(other=[]),
        lambda p: p["forward"]["base"].pop(),
        lambda p: p["reverse"]["wla2"].__setitem__(0, ["", True]),
        lambda p: p["reverse"]["wla2"].__setitem__(0, ("a", 1)),
        lambda p: p["reverse"]["wla2"].__setitem__(0, (None, False)),
        lambda p: p["forward"]["base"].__setitem__(0, ("\ud800", True)),
        lambda p: p["forward"]["base"].__setitem__(0, ("a\0b", True)),
        lambda p: p["forward"]["base"].__setitem__(0, ("ñ" * 2049, True)),
    ],
)
def test_rejects_partial_or_malformed_decoding(change):
    passes = {order: {arm: [("", True)] for arm in w.ARMS} for order in w.ORDERS}
    change(passes)
    with pytest.raises(Invalid):
        w._validate(passes, 1)
