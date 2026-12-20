"""VN99-R. All matrix slots with synthetic arrays and invented decodes."""

from copy import deepcopy

import numpy as np
import pytest

from experiment import Invalid
import fresh_words as lab
from hybrid_run import encode
import measure
from test_fresh_detection import _slots

F = 1280


def _fixture():
    sources = {}
    for i in (1, 3, 15, 32, 43, 129, 160, 191, 255):
        x = np.zeros(1920 * 12, dtype="<f4")
        x[1920:-1920] = (i + 8) / 1024
        sources[i] = x
    slots = [(c, x, m) for c, m, x in _slots(sources)]
    layout = [
        dict(
            slot=i,
            key=lab.sha(x) if x is not None else None,
            native=None,
            short=None,
            pause=None,
        )
        for i, (_, x, _) in enumerate(slots)
    ]
    pcm = {}

    def put(i, view, end, closed):
        layout[i][view] = lab.intervals._put(
            pcm, slots[i][1], (16 * F, end * F, closed), native=view == "native"
        )

    # Two views read one signal at 4. At 516, only the VAD intervals exist.
    for i in (4, 5, 12, 60, 128, 172, 516, 518):
        if i != 516:
            put(i, "native", 46, None)
        if i != 5:
            put(i, "short", 46 if i == 4 else 48, i != 516)
        if i != 4:
            put(i, "pause", 54, True)

    first = {f"{i:064x}" for i in range(2160)}
    first.add(layout[4]["native"]["key"])
    extra = {f"{i:064x}" for i in range(2160, 4320)}
    extra.add(layout[12]["key"])
    training = (
        (first, ("otro",) * 2160),
        (extra, (slots[4][0]["text"].upper(),) * 2160),
        {("synthetic", i) for i in range(3)},
    )
    overlap = lab.intervals.edges._overlap(
        "vd86", [s[0] for s in slots], [r["key"] for r in layout], layout, training
    )
    overlap.update(
        activity_source=lab.intervals.ACTIVITY_SOURCE, independent_validation=False
    )
    keys = list(pcm)
    passes = {o: {a: [("!", True)] * len(keys) for a in lab.ARMS} for o in lab.ORDERS}

    def set_read(i, view, arm, text, ended=True):
        for o in lab.ORDERS:
            passes[o][arm][keys.index(layout[i][view]["key"])] = (text, ended)

    literal = "NEXA APAGA LA LUZ."
    set_read(4, "native", "base", literal)
    set_read(5, "native", "base", "Nexa")
    set_read(518, "native", "base", literal, False)
    set_read(516, "short", "base", literal)
    set_read(518, "pause", "base", literal)
    set_read(5, "native", "wla1", literal)
    set_read(4, "native", "wla2", literal)
    set_read(5, "native", "wla2", literal)
    set_read(128, "native", "base", "sentinela privada")
    set_read(172, "native", "base", slots[172][0]["text"])
    set_read(172, "native", "wla1", literal, False)
    set_read(128, "native", "wla1", literal)
    return slots, layout, overlap, keys, passes


@pytest.fixture(scope="module")
def bank():
    return _fixture()


@pytest.fixture(scope="module")
def data(bank):
    return lab.report(*bank)


def test_positions_and_distinct_keys(bank, data):
    _, layout, _, keys, _ = bank
    assert data["signals"] == len(keys) == 20
    assert sum(r[v] is not None for r in layout for v in lab.VIEWS) == 21
    assert data["slots"] == 1536 and data["failed"] == 1505
    assert data["forward"] == data["reverse"]
    assert data["repeats_match"]
    assert not (
        data["independent_validation"]
        or data["repeats_are_independent"]
        or data["production_authorized_by_report"]
        or data["physical_actions_measured"]
    )
    raw = encode(data)
    assert len(raw) < 4 << 20
    for sentinel in (
        b"vd86-v",
        b"instruction",
        b"NEXA",
        b"sentinela",
        b"positions",
        keys[0].encode(),
    ):
        assert sentinel not in raw
    c = data["cohorts"]
    assert c["request"] == c["control"] == 768
    assert c["reference"] == 288 and c["variant"] == 480
    assert c["off_literal"] == 24 and c["off_variant"] == 96 and c["off_local"] == 120
    assert (
        c["design/overlap/off_literal"] == 2
        and c["evaluation/overlap/off_literal"] == 4
    )
    assert c["design/control"] == 256 and c["evaluation/request"] == 512
    assert c["clean_request"] == 768 - 24 - 1 and c["clean_control"] == 768
    assert data["overlap"]["wla2"]["normalized_text"] == dict(count=24, distinct=1)
    assert data["overlap"]["wla2"]["clip_pcm"]["short"]["count"] == 1


def test_end_of_sequence_and_failed_slots_are_not_successes(bank, data):
    cells = data["forward"]["by_view"]
    native = cells["native"]["base"]
    off = native["off_literal"]
    assert off["present"] == 3 and "closed" not in off
    # 24 four-word references. One exact, one name and one truncation
    # despite correct text. Only the first two have EOS.
    assert off["all"]["n"] == 24 and off["all"]["failed"] == 17
    assert off["all"]["unpublished"] == 4 and off["all"]["truncated"] == 1
    assert off["all"]["reference_words"] == 96 and off["all"]["word_errors"] == 91
    assert off["all"]["wer_pct"] == 94.79 and off["all"]["exact_pct"] == 4.17
    assert off["all"]["exact"] == off["all"]["truncated_literal_request"] == 1
    assert off["delivered"]["n"] == 2 and off["delivered"]["name_alone"] == 1
    assert off["delivered"]["wer_pct"] == 37.5 and off["delivered"]["exact_pct"] == 50
    assert native["off_variant"]["delivered"]["empty"] == 1
    assert native["off_variant"]["delivered"]["nonword_only"] == 1
    assert native["evaluation/overlap/off_literal"]["delivered"]["wer_pct"] is None
    assert native["evaluation/overlap/off_literal"]["delivered"]["exact_pct"] is None
    assert cells["short"]["base"]["off_literal"]["open"] == 1
    assert cells["short"]["base"]["off_literal"]["closed"] == 2
    assert cells["short"]["base"]["missed"]["all"]["exact"] == 1
    words = sum(len(measure.words(c["text"])) for c, _, _ in bank[0] if c["request"])
    for arms in cells.values():
        for counts in arms.values():
            assert counts["request"]["all"]["reference_words"] == words
            for group in ("request", "control"):
                x = counts[group]
                total = x["all"]
                assert total["failed"] + total["unpublished"] + x["present"] == 768
                assert x["delivered"]["n"] + total["truncated"] == x["present"]
                if "closed" in x:
                    assert x["closed"] + x["open"] == x["present"]


def test_paired_changes_are_not_netted(data):
    r = data["forward"]
    models = r["by_model_change"]["native"]
    assert set(models) == {"base_to_wla1", "base_to_wla2", "wla1_to_wla2"}
    a = models["base_to_wla1"]["off_literal"]
    assert a["all"]["exact_gained"] == a["all"]["exact_lost"] == 1
    assert a["all"]["n"] == 24 and a["both_delivered"]["n"] == 2
    assert a["all"]["added_errors"] == 4 and a["all"]["removed_errors"] == 3
    assert models["wla1_to_wla2"]["off_literal"]["all"]["exact_gained"] == 1
    views = r["by_view_change"]["base"]
    assert set(views) == {"native_to_short", "native_to_pause", "short_to_pause"}
    b = views["native_to_short"]["off_literal"]
    assert b["appeared"] == b["disappeared"] == 1
    assert b["all"]["exact_gained"] == 1 and b["both_delivered"]["exact_gained"] == 0
    assert b["both_delivered"]["n"] == 1
    assert views["short_to_pause"]["off_literal"]["all"]["exact_lost"] == 2


def test_control_exposure_is_not_the_initial_name_alone(data):
    r = data["forward"]
    native = r["by_view"]["native"]
    assert native["base"]["named_control"]["all"]["initial_nexa_correct"] == 1
    assert native["base"]["control"]["all"]["literal_request"] == 0
    assert native["wla1"]["unnamed_control"]["all"]["initial_nexa_without_address"] == 1
    assert native["wla1"]["named_control"]["all"]["truncated_literal_request"] == 1
    assert native["wla1"]["control"]["all"]["literal_request"] == 1
    changes = r["by_model_change"]["native"]["base_to_wla1"]["control"]
    assert changes["all"]["literal_request_gained"] == 1
    assert (
        changes["all"]["exact_lost"] == 1
        and changes["both_delivered"]["exact_lost"] == 0
    )


def test_order_drift_separate_even_when_normalization_hides_it(bank):
    slots, layout, overlap, keys, baseline = bank
    passes = deepcopy(baseline)
    col = passes["reverse"]["base"]
    col[0] = ("Nexa, apagá la luz.", True)
    col[keys.index(layout[5]["native"]["key"])] = ("Nexa", False)
    data = lab.report(slots, layout, overlap, keys, passes)
    assert not data["repeats_match"]
    assert data["between_orders"]["base"] == dict(
        signals=len(keys), changed=2, text=1, normalized=0, ended=1
    )
    for name, n in zip(lab.ORDERS, (2, 1), strict=True):
        off = data[name]["by_view"]["native"]["base"]["off_literal"]
        assert off["delivered"]["n"] == n and off["all"]["n"] == 24


@pytest.mark.parametrize(
    ("mutate", "reason"),
    [
        (lambda s, g, k: s.pop(), "vn99r_slots"),
        (lambda s, g, k: s[4][0].update(split="evaluation"), "vd86m_position"),
        (lambda s, g, k: s[4][2].update(profile="far"), "vd86m_position"),
        (lambda s, g, k: s[4][2].update(pcm_sha256="f" * 64), "vd86w_pcm"),
        (lambda s, g, k: s[4][1].setflags(write=True), "vn99r_wave"),
        (lambda s, g, k: g[0].update(slot=False), "vn99r_position"),
        (lambda s, g, k: g[0].update(short=g[4]["short"]), "vn99r_hole"),
        (lambda s, g, k: g[4].update(key=g[5]["key"]), "vn99r_wave"),
        (lambda s, g, k: g[4]["native"].update(start=F * 15), "vn99r_interval"),
        (lambda s, g, k: g[4]["native"].update(end=F * 45 + 1), "vn99_native"),
        (lambda s, g, k: g[4]["short"].update(closed=1), "vn99_causal"),
        (
            lambda s, g, k: g[4]["short"].update(key=g[5]["native"]["key"]),
            "vn99r_interval",
        ),
        (
            lambda s, g, k: g[4]["short"].update(unrecognized="private"),
            "vn99r_interval",
        ),
        (lambda s, g, k: k.reverse(), "vn99r_keys"),
        (lambda s, g, k: k.append(k[0]), "vn99r_keys"),
        (lambda s, g, k: k.pop(), "vn99r_keys"),
    ],
)
def test_bind_rejects_substitutions(bank, mutate, reason):
    slots, layout, overlap, keys, passes = bank
    # Isolate scalar mutations without silently making every array writable.
    slots = list(slots)
    c, x, m = slots[4]
    copy = x.copy()
    copy.setflags(write=False)
    slots[4] = (c.copy(), copy, m.copy())
    grid = deepcopy(layout)
    keys = keys.copy()
    mutate(slots, grid, keys)
    with pytest.raises(Invalid, match=f"^{reason}$"):
        lab.report(slots, grid, overlap, keys, passes)


@pytest.mark.parametrize(
    ("mutate", "reason"),
    [
        (lambda m: m.update(activity_source="other"), "vn99r_overlap"),
        (lambda m: m.update(independent_validation=0), "vn99r_overlap"),
        (lambda m: m["missing_positions"].pop(), "vn99r_overlap"),
        (lambda m: m["present"].update(pause=6), "vn99r_overlap"),
        (lambda m: m.update(raw="private"), "vn99r_overlap"),
        (lambda m: m["wla1"].update(training=4320), "vn99r_training"),
        (
            lambda m: m["wla1"]["clip_pcm"]["short"].update(
                count=0, distinct=0, positions=[]
            ),
            "wla6l_membership",
        ),
        (
            lambda m: m["wla1"]["clip_pcm"]["native"].update(positions=[0]),
            "wla6l_positions",
        ),
        (
            lambda m: m["wla2"]["wave_pcm"].update(count=0, distinct=0, positions=[]),
            "vn99r_union",
        ),
        (lambda m: m["wla1"].update(wave_pcm=m["wla2"]["wave_pcm"]), "vn99r_union"),
        (
            lambda m: m["wla2"]["normalized_text"].update(count=1, positions=[4]),
            "wla6l_hit",
        ),
    ],
)
def test_training_membership_rebuilt_even_on_missing_scripts(bank, mutate, reason):
    slots, layout, overlap, keys, passes = bank
    changed = deepcopy(overlap)
    mutate(changed)
    with pytest.raises(Invalid, match=f"^{reason}$"):
        lab.report(slots, layout, changed, keys, passes)


@pytest.mark.parametrize(
    "mutate",
    [
        lambda x: x.pop("forward"),
        lambda x: x["reverse"].pop("wla2"),
        lambda x: x["forward"]["wla1"].pop(),
        lambda x: x["reverse"]["wla2"].append(("extra", True)),
        lambda x: x["forward"]["wla1"].__setitem__(0, ("texto", 1)),
        lambda x: x["reverse"]["base"].__setitem__(0, ("texto\x00", True)),
        lambda x: x["reverse"]["wla2"].__setitem__(0, ["texto", True]),
        lambda x: x["forward"]["base"].__setitem__(0, ("ñ" * 2049, True)),
    ],
)
def test_both_orders_require_all_decoded_columns(bank, mutate):
    slots, layout, overlap, keys, passes = bank
    altered = deepcopy(passes)
    mutate(altered)
    with pytest.raises(Invalid, match="^wla6l_(orders|arms|reads)$"):
        lab.report(slots, layout, overlap, keys, altered)
