"""VN99. Contradictory denominators may add up even with a matching ledger."""

from copy import deepcopy

import pytest

from experiment import Invalid
import fresh_transfer as lab


@pytest.mark.parametrize(
    "fault", ("negative", "over_present", "ghost", "bool", "float", "exchange")
)
def test_nonnegative_and_exhaustive_partition(fault):
    x = dict(n=6, failed=1, unpublished=1, truncated=1, empty=1)
    y = dict(x, missing=2, read=2)
    w = dict(all=x, present=4, delivered=dict(n=3))
    r = dict(all=y, full=dict(n=2), partial=dict(n=2))
    lab._counts(w, r, 6)
    if fault == "negative":
        r["full"]["n"], r["partial"]["n"] = 5, -1
    if fault == "over_present":
        w["delivered"]["n"], y["read"] = 5, 4
    if fault == "ghost":
        x["truncated"] = y["truncated"] = 0
    if fault == "exchange":
        y.update(failed=0, unpublished=2)
    if fault == "bool":
        x["empty"] = True
    if fault == "float":
        r["partial"]["n"] = 2.0
    with pytest.raises(Invalid, match="^vn99_count$"):
        lab._counts(w, r, 6)


@pytest.mark.parametrize(
    "fault",
    [
        "extra_view",
        "lost_arm",
        "model",
        "extra_cohort",
        "signals",
        "false_count",
        "out_of_range",
    ],
)
def test_closed_dimensions_before_rollup(fault):
    sizes = dict.fromkeys(lab.words._groups((), (), (), set(), set()), 0)
    assert len(sizes) == 63
    sizes.update(request=768, control=768)
    readings = {a: dict(signals=1, text=0, ended=0) for a in lab.decoder.ARMS}
    data = dict(
        **lab.project.POLICY,
        repeats_are_independent=False,
        slots=1536,
        signals=1,
        cohorts=sizes,
        failed=1,
        repeats_match=True,
        between_orders=readings,
    )
    for order in lab.decoder.ORDERS:
        data[order] = dict(
            by_view={v: dict.fromkeys(lab.decoder.ARMS) for v in lab.intervals.VIEWS}
        )
    metrics = dict(signals=1, rows=6, between_orders=deepcopy(readings))
    views = data["reverse"]["by_view"]
    error = "vn99_views"
    if fault == "extra_view":
        views["extra"] = dict.fromkeys(lab.decoder.ARMS)
    elif fault == "lost_arm":
        views["pause"].pop("base")
    elif fault == "model":
        metrics["between_orders"]["fourth"] = {}
    else:
        error = "vn99_volumes"
        if fault == "extra_cohort":
            sizes["extra"] = 0
        if fault == "signals":
            data["signals"] = metrics["signals"] = metrics["rows"] = 0
        if fault == "false_count":
            sizes["off_literal"] = False
        if fault == "out_of_range":
            data["signals"] = metrics["signals"] = lab.enc.MAX_INPUTS + 1
            metrics["rows"] = data["signals"] * 6
    with pytest.raises(Invalid, match="^" + error + "$"):
        lab._validate(data, deepcopy(data), metrics)


def test_repeated_seal_never_enters_decoder(tmp_path, monkeypatch, capsys):
    def forbidden(*args):
        pytest.fail("decoder invoked")

    monkeypatch.setattr(lab.reader, "_flight", forbidden)
    args = [
        str(tmp_path),
        "a" * 64,
        "b" * 64,
        "--verify",
        "c" * 64,
        "--verify",
        "c" * 64,
    ]
    assert lab.reader.main(args) == 1
    assert capsys.readouterr() == ("", "")
