"""WT453 projection of observed primary, secondary and missing publications."""

from copy import deepcopy
import itertools

import pytest

from experiment import Invalid
import verifier_source as source


@pytest.fixture
def reports():
    def side(group, arm, order):
        opts = dict(source.wt.inputs.DEFAULTS, arm=group, order=order)
        del opts["batch"]
        return dict(
            engine=arm,
            options=opts,
            binary=source.wt.PJ81,
            sha256=source.wt.PJ81_BINARY,
            acquisitions=[
                dict(pin=source.sha(f"{group} {arm} {order} {i}".encode()))
                for i in range(source.wt.pair.BATCHES[group])
            ],
        )

    return {
        k: dict(
            schema=source.wt.SCHEMA,
            source=source.ORIGINAL,
            plan=source.wt.PJ81_PLAN,
            matrix=source.wt.inputs.MATRIX,
            discard=False,
            **source.wt.score._SCOPES,
            before=side(g, *a),
            after=side(g, *b),
        )
        for k, g, a, b in source._schedule()
    }


def test_both_directions_all_pairs_all_pins(reports):
    flat = source._sides(reports)
    assert set(flat) == set(
        itertools.product(source.COHORTS, source.ENGINES, source.ORDERS)
    )
    assert len(reports) == 14
    assert sum(len(item["acquisitions"]) for item in flat.values()) == 18


@pytest.mark.parametrize(
    "change",
    [
        "arm",
        "discard",
        "engine",
        "profile",
        "pin",
        "two_same",
        "order",
        "missing",
        "late",
        "synthetic",
        "plan",
    ],
)
def test_cannot_cherry_pick_a_repetition(reports, change):
    r = reports["p81-ref-f-b-wla2"]
    side = r["after"]
    if change == "arm":
        side["options"]["arm"] = "variant"
    elif change == "discard":
        r["discard"] = True
    elif change == "engine":
        side["engine"] = "wla1"
    elif change == "profile":
        side["options"]["scene"] = "tie"
    elif change == "pin":
        side["acquisitions"][0]["pin"] = "0" * 64
    elif change == "two_same":
        for rep in reports.values():
            for block in ("before", "after"):
                if rep[block]["options"]["arm"] == "variant":
                    rep[block]["acquisitions"][1] = deepcopy(
                        rep[block]["acquisitions"][0]
                    )
    elif change == "order":
        reports["p81-ref-f-rep-base"]["after"]["options"]["order"] = "forward"
    elif change == "missing":
        reports.pop("p81-ref-r-b-wla1")
    elif change == "late":
        r["before"]["other"] = 1
    elif change == "synthetic":
        r["synthetic_only"] = 1
    elif change == "plan":
        r["plan"] = "e" * 64
    with pytest.raises(Invalid):
        source._sides(reports)


@pytest.fixture
def sample():
    cases = dict(
        b=dict(cohort="control"),
        a=dict(cohort="reference"),
        z=dict(cohort="variant"),
        c=dict(cohort="reference"),
    )

    def row(key, kind):
        return dict(
            bits=dict(command=bool(kind)),
            condition=dict(id=key),
            clip=dict(
                entry=dict(kind=kind, complete=True, key="a" * 64),
                item=dict(trace=dict(unrepresentable=[])),
            )
            if kind
            else None,
        )

    columns = {
        (g, e, o): (
            {"a": row("a", 5), "c": row("c", 1)}
            if g == "reference"
            else {"z": row("z", None)}
        )
        for g, e, o in itertools.product(source.COHORTS, source.ENGINES, source.ORDERS)
    }
    return cases, columns


def test_all_positions_appear_once_and_keep_unusable_scripts(sample):
    cases, columns = sample
    last = columns["reference", "wla2", "reverse"]["a"]["clip"]
    last["item"]["trace"]["unrepresentable"] = ["session"]
    result, counts = source._positions(cases, columns)
    assert [(r["id"], r["kind"], r["representable"]) for r in result] == [
        ("a", "secondary", False),
        ("z", "absent", True),
        ("c", "primary", True),
    ]
    assert result[0]["readings"]["wla2"]["reverse"]["clip"] == last
    assert counts == dict(secondary=1, absent=1, primary=1, secondary_unrepresented=1)


@pytest.mark.parametrize(
    "change", ["condition", "drop", "kind", "digest", "time", "incomplete", "counter"]
)
def test_intervals_are_joint_never_substituted(sample, change):
    cases, columns = sample
    row = columns["reference", "wla1", "reverse"]["a"]
    if change == "condition":
        row["condition"]["id"] = "z"
    elif change == "drop":
        row.update(clip=None, bits=dict(command=False))
    elif change == "counter":
        row["bits"]["command"] = 1
    else:
        field, value = {
            "digest": ("key", "c" * 64),
            "time": ("end", 145),
            "incomplete": ("complete", False),
            "kind": ("kind", 1),
        }[change]
        row["clip"]["entry"][field] = value
    with pytest.raises(Invalid):
        source._positions(cases, columns)


def test_records_are_parsed_only_after_seal_and_order_check(tmp_path, monkeypatch):
    folder = tmp_path / "wt136-score-p81-ref-f-b-wla2"
    folder.mkdir()
    for label, *_ in source._schedule():
        path = tmp_path / ("wt136-score-" + label)
        path.mkdir(mode=0o700, exist_ok=True)
        path.chmod(0o700)
        report = path / source.wt.pair.REPORT
        report.write_bytes(b"{")
        report.chmod(0o600)
    monkeypatch.setattr(
        source.stage, "record", lambda *args: pytest.fail("unverified input parsed")
    )
    with pytest.raises(Invalid, match="wt453_seals"):
        source._reports(tmp_path)


@pytest.mark.parametrize("kind", [True, 2])
def test_six_matching_entries_still_require_a_command_kind(sample, kind):
    cases, columns = sample
    for engine, order in itertools.product(source.ENGINES, source.ORDERS):
        columns["reference", engine, order]["a"]["clip"]["entry"]["kind"] = kind
    with pytest.raises(Invalid):
        source._positions(cases, columns)


def test_verify_checks_folder_before_opening_even_a_private_file(tmp_path, monkeypatch):
    root = tmp_path.resolve()
    root.chmod(0o700)
    folder = root / source.OUT
    body = source.encode(dict(synthetic=True))
    monkeypatch.setattr(source, "build", lambda *_: body)
    pin = source.run(root, root, root)
    assert pin == source.sha(body)
    assert source.run(root, root, root, pin) == pin

    # Only the folder changed. Check the order of access, not just whether
    # a final post-read permission check eventually rejects the result.
    folder.chmod(0o755)
    reads = []
    original = source.stage.locked

    def opened(path, *args, **kwargs):
        reads.append(path)
        return original(path, *args, **kwargs)

    monkeypatch.setattr(source.stage, "locked", opened)
    with pytest.raises(Invalid):
        source.run(root, root, root, pin)
    assert folder / source.FILE not in reads


def test_two_replies_for_one_guide_do_not_cover_both_categories(
    reports, tmp_path, monkeypatch
):
    root = tmp_path.resolve()
    root.chmod(0o700)
    cases = {k: dict(expected="ask_climate", reply=k) for k in ("one", "two")}
    monkeypatch.setattr(source, "_driver", lambda: {})
    monkeypatch.setattr(source, "_reports", lambda _: reports)
    monkeypatch.setattr(source.wt.inputs, "bank", lambda _: cases)
    monkeypatch.setattr(source.wt.prompt, "oracle", lambda c: dict(reply=c["reply"]))
    monkeypatch.setattr(
        source,
        "_column",
        lambda *_: pytest.fail("incomplete guide set reached column replay"),
    )
    with pytest.raises(Invalid, match="wt453_guides"):
        source.build(root, root, root)
