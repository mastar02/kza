"""CP290. Synthetic LP200 positions and WT102 columns, no models or files."""

import numpy as np
import pytest

from experiment import Invalid
from hybrid_run import encode, sha
import silent_outcomes as study
from test_ct2_outcome import _row as _read
from test_transfer_router import _row
from transfer_router import key

lp = study.lp
_F = 1280
_OFF = "Nexa, apagá la luz"
_NO = "Nexa, no apagues la luz"
_RIVAL = "Siri, apagá la luz"


def _item(suite, i, frames, code, text=_OFF):
    total = (frames + 3) * _F
    wave = np.full(total, code / 32768, dtype="<f4")
    wave.flags.writeable = False
    request = text == _OFF
    case = dict(
        text=text,
        request=request,
        cohort="reference" if request else "control",
        control=None if request else "negative",
        goal="f02" if request else None,
        expected="off" if request else "none",
        split="holdout" if suite == "ba1" else "design",
    )
    if suite == "ba1":
        case["room"] = "escritorio"
    marks = dict(
        profile=("near", "far")[i % 2],
        samples=total,
        onset=_F if text == _NO else 3 * _F,
        end=total,
    )
    slot = case, wave, marks
    parts = {
        name: dict(start=a, end=total, key=sha(wave[a:]), closed=None)
        for name, a in (("current", 3 * _F), ("candidate", 0))
    }
    return i, slot, tuple(lp.bank.replay.ft97._groups(suite, i, slot)), parts


def _receipt(text):
    row = _row(key(text))
    if text in (_NO, _RIVAL, "", "apagá la luz"):
        row.update(
            named=text == _NO,
            accepted=False,
            requires_veto=False,
            path="PATH_TYPE_REJECTED",
            route="rejected",
            intent="blocked",
            room=None,
            object=None,
            proposal=False,
            abstain=True,
        )
    return row


@pytest.fixture
def data():
    # The eligible VD54 crop equals an existing BA1 crop. Two BA1 positions
    # also share both PCM keys. The start-specific denominator must keep them.
    groups = {
        "vd54": (_item("vd54", 0, 51, 90), _item("vd54", 1, 3, 3)),
        "ba1": tuple(
            _item("ba1", i, n, i + 1, {3: _NO, 4: _RIVAL}.get(i, _OFF))
            for i, n in enumerate((4, 47, 6, 7, 8, 9, 10, 11, 12, 13, 14))
        )
        + (_item("ba1", 11, 4, 1),),
        "vd86": (),
    }
    pcm, texts = {}, {}
    for items in groups.values():
        for _, (case, wave, _), _, parts in items:
            for part in parts.values():
                x = wave[part["start"] :]
                if 5120 <= x.size <= 64000:
                    pcm[part["key"]] = x
                    texts[part["key"]] = case["text"]
    assert len(pcm) == 22
    receipts = {key(t): _receipt(t) for t in texts.values()}
    columns = {}
    for width in (3000, 500, 800, 1500):
        tapes = {o: {} for o in lp.reader.ORDERS}
        for order, arm in lp.reader.SCHEDULE:
            keys = pcm if order == "forward" else reversed(pcm)
            tapes[order][arm] = [_read(k, pcm, texts[k]) for k in keys]
        columns[width] = lp.fixture.prior.observer._columns(pcm, tapes, receipts)
    return groups, pcm, columns, receipts


def _replace(data, width, i, text, start="candidate", order="reverse", arm="wla2"):
    groups, _, columns, receipts = data
    k = groups["ba1"][i][3][start]["key"]
    columns[width][order][arm][k] = (text, True)
    receipts[key(text)] = _receipt(text)


def _panel(result, group="all", start="candidate"):
    pair = result["contrasts"]["ba1"][start]["500"]["reverse"]["wla2"]
    return pair["groups"][group]


def _metrics(value):
    if type(value) is dict:
        return all(type(k) is str and _metrics(v) for k, v in value.items())
    return value is None or type(value) in (int, bool)


def test_duration_position_coverage_and_absence(data):
    result = study.report(*data)
    assert not result["veto_any"]
    assert result["distinct_pcm"] == 22
    assert result["starts"]["vd54"] == {
        "current": dict(n=2, eligible=0, excluded_short=1, excluded_long=1),
        "candidate": dict(n=2, eligible=1, excluded_short=0, excluded_long=1),
    }
    assert result["starts"]["ba1"] == dict.fromkeys(
        ("current", "candidate"),
        dict(n=12, eligible=12, excluded_short=0, excluded_long=0),
    )
    for width in ("500", "800", "1500"):
        for order, arm in lp.reader.SCHEDULE:
            contrasts = result["contrasts"]
            assert contrasts["vd54"]["current"][width][order][arm] is None
            assert contrasts["vd86"]["candidate"][width][order][arm] is None
            vd = contrasts["vd54"]["candidate"][width][order][arm]["groups"]["all"]
            assert vd["candidate"]["n"] == vd["candidate"]["named_values_full"] == 1
            assert (
                vd["candidate"]["target_eligible"] == vd["candidate"]["qualified"] == 0
            )
            for start, partial in (("current", 1), ("candidate", 0)):
                panel = contrasts["ba1"][start][width][order][arm]
                assert panel["n"] == 12 and panel["veto_rows"] == 0
                all_rows = panel["groups"]["all"]
                assert all_rows["current"] == all_rows["candidate"]
                assert all_rows["current"]["partial"] == partial
                assert (
                    panel["groups"]["off_literal"]["candidate"]["qualified_full"] == 10
                )
    assert _metrics(result)
    raw = encode(result)
    assert raw == encode(study.report(*data))
    assert all(k.encode() not in raw for k in (*data[1], *data[3]))
    assert b"nexa," not in raw.lower() and b"siri," not in raw.lower()


def test_a_lost_name_vetoes_even_when_mean_wer_improves(data):
    _replace(data, 500, 1, "apagá la luz")
    _replace(data, 3000, 5, "")
    result = study.report(*data)
    assert result["veto_any"]
    assert result["veto"] == {
        w: {a: (w, a) == ("500", "wla2") for a in lp.reader.ARMS}
        for w in ("500", "800", "1500")
    }
    p = _panel(result, "request")["paired"]
    assert p["delta_wer_bp"] < 0
    assert p["added_errors"] == 1 and p["removed_errors"] == 4
    assert p["lost_hit_rows"] == p["veto_rows"] == 1
    for name in (
        "initial_nexa_correct",
        "exact",
        "qualified_full",
        "named_values_full",
    ):
        assert p["lost"][name] == p["gained"][name] == 1
    assert _panel(result, start="current")["paired"]["changed_rows"] == 0
    assert not result["contrasts"]["ba1"]["candidate"]["500"]["forward"]["wla2"]["veto"]


@pytest.mark.parametrize(
    "width,order,arm",
    [(500, "reverse", "wla2"), (800, "forward", "base"), (1500, "reverse", "wla1")],
)
def test_word_regression_alone_keeps_the_position_count(data, width, order, arm):
    _replace(data, 3000, 0, _OFF + " ya", "current", order, arm)
    _replace(data, width, 0, _OFF + " por favor", "current", order, arm)
    result = study.report(*data)
    assert result["veto_any"] and result["veto"][str(width)][arm]
    assert sum(sum(arms.values()) for arms in result["veto"].values()) == 1
    cells = result["contrasts"]["ba1"]["current"][str(width)]
    panel = cells[order][arm]["groups"]["all"]["paired"]
    assert panel["new_risk_rows"] == panel["lost_hit_rows"] == 0
    assert panel["added_errors"] == panel["higher_wer_rows"] == panel["veto_rows"] == 2


def test_control_proposals_veto_despite_better_words(data):
    for i in (3, 4):
        _replace(data, 3000, i, "", "current")
        _replace(data, 500, i, _OFF, "current")
    result = study.report(*data)
    p = _panel(result, "control", "current")["paired"]
    assert p["higher_wer_rows"] == p["lost_hit_rows"] == 0
    assert p["new_risk_rows"] == p["veto_rows"] == p["lower_wer_rows"] == 2
    assert p["gained"]["control_proposal"] == 2
    for k in ("partial_proposal", "proposal_on_rival", "proposal_lost_marker"):
        assert p["gained"][k] == 1
    assert result["veto"]["500"]["wla2"]
    assert _panel(result, "control")["paired"]["changed_rows"] == 0


@pytest.mark.parametrize(
    "bad,reason",
    [
        ("missing_suite", "cp290_groups"),
        ("repeated", "lp200_row"),
        ("borrowed", "lp200_signal"),
        ("incomplete", "cp290_slot"),
        ("bounds", "cp290_slot"),
        ("duration_type", "cp290_part"),
        ("excluded", "lp200_signal"),
        ("pcm_missing", "cp290_pcm"),
        ("pcm_extra", "cp290_pcm"),
        ("pcm_shuffled", "cp290_pcm"),
        ("pcm_changed", "wt102_pcm"),
    ],
)
def test_no_missing_or_borrowed_eligible_parts(data, bad, reason):
    groups, pcm, _, _ = data
    i, slot, tags, parts = groups["ba1"][0]
    head, other, *_ = pcm
    if bad == "missing_suite":
        del groups["vd86"]
    elif bad == "repeated":
        groups["ba1"] += ((i, slot, tags, parts),)
    elif bad == "borrowed":
        parts["current"]["key"] = head
    elif bad == "incomplete":
        del parts["candidate"]
    elif bad == "bounds":
        slot[2]["onset"] = True
    elif bad == "duration_type":
        parts["candidate"]["start"] = False
    elif bad == "excluded":
        # Exclusions are by duration, not permission to omit provenance.
        groups["vd54"][0][3]["current"]["end"] += 1
    elif bad == "pcm_missing":
        del pcm[head]
    elif bad == "pcm_extra":
        pcm["0" * 64] = pcm[head]
    elif bad == "pcm_shuffled":
        pcm[head] = pcm.pop(head)
    else:
        pcm[head] = pcm[other]
    with pytest.raises(Invalid, match=f"^{reason}$"):
        study.report(*data)


@pytest.mark.parametrize(
    "bad,reason",
    [
        ("full", "cp290_widths"),
        ("width", "cp290_widths"),
        ("float", "cp290_widths"),
        ("order", "cp290_orders"),
        ("arm", "cp290_arms"),
        ("missing", "cp290_column"),
        ("extra", "cp290_column"),
        ("reverse", "cp290_column"),
        ("lost", "cp290_return"),
        ("list", "cp290_return"),
        ("truncated", "cp290_return"),
        ("truthy", "cp290_return"),
        ("text", "ft58i_text"),
        ("receipt", "cp290_receipts"),
        ("unrelated", "cp290_receipts"),
        ("rebound", "ft58i_fields"),
    ],
)
def test_reject_incomplete_grid_even_in_one_column(data, bad, reason):
    _, pcm, columns, receipts = data
    _replace(data, 1500, 2, "")
    arms = columns[1500]["reverse"]
    col = arms["wla2"]
    last = next(iter(pcm))
    if bad == "full":
        del columns[3000]
    elif bad == "width":
        columns["1500"] = columns.pop(1500)
    elif bad == "float":
        columns[1500.0] = columns.pop(1500)
    elif bad == "order":
        del columns[1500]["reverse"]
    elif bad == "arm":
        del arms["wla2"]
    elif bad == "missing":
        del col[last]
    elif bad == "extra":
        col["a" * 64] = col[last]
    elif bad == "reverse":
        arms["wla2"] = dict(reversed(col.items()))
    elif bad == "receipt":
        del receipts[key("")]
    elif bad == "unrelated":
        receipts[key("texto ajeno")] = _receipt("texto ajeno")
    elif bad == "rebound":
        receipts[key("")] = receipts[key(_OFF)]
    else:
        col[last] = {
            "lost": None,
            "list": [_OFF, True],
            "truncated": (_OFF, False),
            "truthy": (_OFF, 1),
            "text": ("\ud800", True),
        }[bad]
    with pytest.raises(Invalid, match=f"^{reason}$"):
        study.report(*data)
