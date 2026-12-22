"""AR369 acquisition contract, constructed data only."""

from copy import deepcopy
import pytest
import array_admission as d
from experiment import Invalid
from hybrid_run import sha, encode


@pytest.fixture
def pair():
    empty = dict(hash="a" * 64, observed=dict(counts={}, publications=[], signals={}))
    past = [dict(empty, index=i) for i in range(1392)]
    event = dict(
        room="living", recovered=False, clipped=False, peers=list("abcd"), samples=10240
    )
    past[-1] = dict(past[-1], observed=dict(empty["observed"], publications=[event]))
    current = deepcopy(past)
    e = current[-1]["observed"]["publications"][0]
    m = dict(kind=1, rms=0.0, score=0.48, command_tail="unknown")
    e["receipt"] = m
    return current, past, e, m


def test_clip_indicator_may_change_and_new_flag_survives(pair):
    rows, past, e, m = pair
    e["clipped"] = True
    before = deepcopy(rows)
    stripped, meta, totals = d._separate(rows, past)
    assert stripped[-1]["observed"]["publications"][0]["clipped"] is True
    assert rows == before and meta == [[]] * 1391 + [[m]]
    assert totals == dict(
        flag_changed=1, now_clear=0, now_clipped=1, quiet=0, unknown=1, continued=0
    )
    assert "receipt" not in stripped[-1]["observed"]["publications"][0]


@pytest.mark.parametrize(
    "field,value",
    [
        ("rms", 0),
        ("rms", True),
        ("rms", -0.0),
        ("score", 2.0),
        ("score", float("nan")),
        ("kind", 4),
        ("kind", True),
        ("command_tail", "quietly"),
        ("other", "secret"),
    ],
)
def test_missing_or_invalid_independent_evidence(pair, field, value):
    rows, past, e, m = pair
    m[field] = value
    with pytest.raises(Invalid, match="^ar369_meta$"):
        d._separate(rows, past)


@pytest.mark.parametrize(
    "field,value",
    [
        ("peers", list("dbca")),
        ("samples", 10240.0),
        ("room", "hall"),
        ("clipped", 0),
        ("new", 1),
    ],
)
def test_reject_crossed_input_even_when_the_winner_is_identical(pair, field, value):
    rows, past, e, _ = pair
    e[field] = value
    with pytest.raises(Invalid):
        d._separate(rows, past)


def test_no_publication_is_added_to_fill_silence(pair):
    rows, past, e, m = pair
    rows[0]["observed"]["publications"] = [e]
    with pytest.raises(Invalid, match="^ar369_publications$"):
        d._separate(rows, past)


def test_two_identical_forged_copies_still_need_the_external_digest(tmp_path):
    root = tmp_path.resolve()
    root.chmod(0o700)
    files = {k: k.encode() for k in d.ARTIFACTS}
    for name in d.COPIES:
        d.store.store_new(root, root / name, files)
    stamps = {k: sha(v) for k, v in files.items()}
    seal = sha(encode(stamps))
    assert d._copies(root, seal) == (files, stamps)
    for name in d.COPIES[::-1]:
        (root / name / d.ARTIFACTS[2]).write_bytes(b"tampered")
        with pytest.raises(Invalid, match="^ar369_replication$"):
            d._copies(root, seal)


def test_recovered_event_no_longer_clipped(pair):
    current, past, e, m = pair
    old = past[-1]["observed"]["publications"][0]
    old["clipped"] = True
    e["recovered"] = old["recovered"] = True
    m["kind"] = 4
    _, meta, delta = d._separate(current, past)
    assert meta[-1] == [m] and delta["now_clear"] == delta["flag_changed"] == 1
    old["receipt"] = m
    with pytest.raises(Invalid, match="^ar369_shape$"):
        d._separate(current, past)


@pytest.mark.parametrize("field", ["index", "observed", "counts", "signals", "size"])
def test_malformed_record_or_modified_counters(pair, field):
    current, past, _, _ = pair
    if field == "size":
        current.pop()
    elif field in ("index", "observed"):
        del current[0][field]
    else:
        current[0]["observed"][field] = {"extra": 1}
    with pytest.raises(Invalid, match="^ar369_(positions|record|position_change)$"):
        d._separate(current, past)
