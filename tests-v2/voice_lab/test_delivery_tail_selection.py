"""FT122. Freeze what changed in the control panel before any repeat."""

from types import SimpleNamespace as Obj

import pytest

import delivery_tail_selection as select
from experiment import Invalid
from hybrid_run import encode, sha


@pytest.fixture
def history(tmp_path, monkeypatch):
    root = tmp_path.resolve()
    root.chmod(0o700)
    folder = root / "fj1-score-pair260ctl"
    folder.mkdir(mode=0o700)
    keys = [f"guard-0-{i:03d}-0" for i in range(982)]
    cases = {
        k: dict(
            cohort="control",
            request=False,
            profile="near",
            split="guard",
            control="mention",
            samples=32000 + i,
        )
        for i, k in enumerate(keys)
    }
    targets = {53: ("a" * 40, "1" * 64), 260: ("b" * 40, "2" * 64)}

    def side(s):
        g, p = targets[s]
        return dict(
            binary=g,
            sha256=p,
            options=select.PARAMETERS.copy(),
            acquisitions=[dict(pin=sha(encode([s, i]))) for i in range(13)],
        )

    def view(yes):
        return dict(
            bits=dict(command=yes),
            labels=dict(denial="unverified_multi_rate_wake" if yes else "missing"),
        )

    doc = dict(
        schema="nexa-synthetic-fj2-pair-v2",
        synthetic_only=True,
        physical_actions_measured=False,
        production_authorized_by_report=False,
        matrix=select.inputs.MATRIX,
        before=side(53),
        after=side(260),
        routes=dict(
            waves=[
                dict(id=k, before=view(True), after=view(i >= 5))
                for i, k in enumerate(keys)
            ]
        ),
    )

    def publish():
        blob = encode(doc)
        path = folder / "comparison.json"
        path.write_bytes(blob)
        path.chmod(0o600)
        monkeypatch.setattr(select, "SELECTION", sha(blob))

    publish()
    h = Obj(keys=keys, cases=cases, publish=publish, doc=doc, folder=folder, fault=None)

    def verified(parent, batch, pin, c):
        assert parent == batch.parent == root and c is cases
        number, part = batch.name.removeprefix("fj1-ctl").split("f")
        s, i = int(number), int(part)
        assert pin == sha(encode([s, i]))
        g, p = targets[s]
        idx = dict(
            options=dict(select.PARAMETERS, batch=i),
            binary=dict(git=g, sha256=p, test=select.inputs.TEST),
        )
        rows = []
        for k in keys[i * 80 : (i + 1) * 80]:
            lost = s == 260 and k in keys[:5]
            meter = dict(
                id="escritorio",
                selected=1,
                detected=1,
                primary_high=0,
                extra_high=2,
                dropped=int(lost),
                published=int(not lost),
            )
            pubs = [] if lost else [dict(event="publication", body=dict(kind=5))]
            others = [
                dict(id=room, published=0, dropped=0) for room in select.ROOMS[1:]
            ]
            rows.append(
                dict(case=dict(id=k), audio=dict(rooms=[meter, *others]), events=pubs)
            )
        if s == 260 and i == 0 and h.fault:
            if h.fault == "lost":
                rows[0]["audio"]["rooms"][0]["dropped"] = 0
            elif h.fault == "count":
                rows.pop()
            elif h.fault == "room":
                rows[0]["audio"]["rooms"][0]["id"] = "hall"
            elif h.fault == "other":
                rows[0]["audio"]["rooms"][1]["published"] = 1
            elif h.fault == "empty":
                rows[0]["audio"]["rooms"].clear()
            elif h.fault == "duplicate":
                rows[3]["case"] = rows[1]["case"]
            elif h.fault == "test":
                idx["binary"]["test"] = "journey::first_context_ba1"
            elif isinstance(h.fault, tuple):
                rows[0]["events"].extend(
                    dict(event="publication", body=dict(kind=k)) for k in h.fault
                )
            else:
                idx["options"]["batch"] = 12
        return c, rows, None, idx

    monkeypatch.setattr(select.journey, "verified", verified)
    h.run = lambda: select.recover(root, cases, keys[:12], targets[260])
    return h


def test_pairs_recovered_from_26_anchored_batches_and_closed_rules(
    history, monkeypatch
):
    h = history
    expect = tuple(zip(h.keys[:5], h.keys[5:10], strict=True))
    assert h.run() == expect
    h.cases[h.keys[5]]["control"] = "different"
    assert h.run()[0] == (h.keys[0], h.keys[6])
    monkeypatch.setattr(select, "SELECTION", "0" * 64)
    with pytest.raises(Invalid, match="seal"):
        h.run()


@pytest.mark.parametrize(
    "fault,code",
    [
        ("lost", "lost"),
        ("count", "all"),
        ("room", "room"),
        ("side", "side"),
        ("duplicate", "control"),
        ("test", "side"),
        ("other", "room"),
        ("empty", "room"),
        ((4,), "packet"),
        ((0,), "packet"),
        ((True,), "packet"),
        ((1,), "publications"),
    ],
)
def test_no_substitution_for_a_damaged_native_batch(history, fault, code):
    history.fault = fault
    with pytest.raises(Invalid, match="ft122_" + code):
        history.run()


@pytest.mark.parametrize("fault", ["routes", "denial", "binary", "physical", "mixed"])
def test_even_a_resealed_mismatch_fails(history, fault):
    h = history
    if fault == "routes":
        h.doc["routes"]["waves"][5]["before"]["bits"]["command"] = False
    elif fault == "denial":
        h.doc["routes"]["waves"][1]["before"]["labels"]["denial"] = "missing"
    elif fault == "binary":
        h.doc["after"]["binary"] = "d" * 40
    elif fault == "physical":
        h.doc["physical_actions_measured"] = 0
    else:
        h.doc["before"]["options"]["order"] = "reverse"
    h.publish()
    code = {"routes": "route", "denial": "route", "mixed": "inputs"}.get(
        fault, "provenance"
    )
    with pytest.raises(Invalid, match="ft122_" + code):
        h.run()


def test_ambient_and_followup_are_not_an_order(history):
    history.fault = (2, 2, 3)
    assert len(history.run()) == 5


@pytest.mark.parametrize(
    "field,value",
    [
        ("production_authorized_by_report", 0),
        ("production_authorized_by_report", True),
        ("synthetic_only", 1),
        ("synthetic_only", False),
        ("matrix", "wrong"),
        ("schema", "other"),
    ],
)
def test_wrong_scope_stops_before_opening_any_batch(history, monkeypatch, field, value):
    history.doc[field] = value
    history.publish()
    monkeypatch.setattr(
        select.journey, "verified", lambda *_: pytest.fail("unexpected batch")
    )
    with pytest.raises(Invalid, match="ft122_provenance"):
        history.run()


@pytest.mark.parametrize(
    "issue",
    [
        "permissions",
        "open_folder",
        "noncanonical",
        "missing_batch",
        "digest",
        "request",
    ],
)
def test_reject_altered_source_and_scope(history, monkeypatch, issue):
    path = history.folder / "comparison.json"
    code = "ac7_private"
    if issue == "permissions":
        path.chmod(0o644)
    elif issue == "open_folder":
        history.folder.chmod(0o755)
    elif issue == "noncanonical":
        path.write_bytes(path.read_bytes() + b" ")
        monkeypatch.setattr(select, "SELECTION", sha(path.read_bytes()))
        code = "ft122_provenance"
    elif issue == "missing_batch":
        history.doc["before"]["acquisitions"].pop()
        history.publish()
        code = "ft122_inputs"
    elif issue == "request":
        history.cases[history.keys[-1]]["request"] = True
        code = "ft122_control"
    else:
        history.doc["after"]["sha256"] = "0" * 64
        history.publish()
        code = "ft122_provenance"
    with pytest.raises(Invalid, match=code):
        history.run()


def test_repeated_source_is_excluded_even_with_a_different_profile():
    delivered = (1, 1, 0, 2, 0, 1, (5,))
    pairs = tuple((f"lost{i}-0", f"keep{i}-0") for i in range(5))
    keys = [k for p in pairs for k in p] + ["lost0-1", "keep0-1"]
    cases = {
        k: dict(split="tune", profile="near", control="other", samples=100)
        for k in keys
    }
    # The sibling of the first loss matches its control class and would
    # win despite the profile mismatch. The other sibling would win only
    # for the second loss, after the first near reference has been used.
    cases["lost0-1"]["profile"] = "far"
    cases["keep0-1"].update(profile="far", control="different")
    cases["lost1-0"].update(profile="far", control="different")
    for key in keys:
        if key.startswith("keep") and key.endswith("-0"):
            cases[key]["control"] = "different"
    a = dict.fromkeys(keys, delivered)
    b = {**a, **{k: (1, 1, 0, 2, 1, 0, ()) for k, _ in pairs}}
    assert select._choose(cases, keys, a, b) == pairs
    with pytest.raises(Invalid, match="unpaired"):
        select._choose(cases, [k for k in keys if k != "keep4-0"], a, b)
    b.pop("lost0-1")
    with pytest.raises(Invalid, match="order"):
        select._choose(cases, keys, a, b)
