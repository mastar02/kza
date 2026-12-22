"""AR228. Test order, window binding and one physical voice per rival."""

from pathlib import Path
import numpy as np
import pytest
import array_challenge as study
from experiment import Invalid
from test_array_alternate_score import _Fixture


def scene(role=1):
    pcm = []
    for level in (0.09, 0.022, 0.008, 0.005):
        x = np.full(40 * 1280, 0.001, dtype="<f4")
        x[19 * 1280 : 24 * 1280] = level
        x.flags.writeable = False
        pcm.append(x)
    vads = [[1.0 if 19 <= i <= 23 else 0.0 for i in range(40)] for _ in range(4)]
    slot = dict(
        id="tune-0-001-0",
        profile="impact",
        order="forward",
        detected=[i == role for i in range(4)],
        events=[
            dict(
                start=10 * 1280,
                samples=25 * 1280,
                winner=role,
                recovered=False,
                ambiguous=False,
                clipped=False,
            )
        ],
    )
    hits = [[20, 24] if d else [] for d in slot["detected"]]
    return slot, pcm, hits, vads


@pytest.mark.parametrize("winner", range(4))
def test_exact_role_and_no_activation_flags(winner):
    data = scene(winner)
    names, row = study._classify(
        data[0], dict(request=True, text="Nexa, apagá la luz"), *data[1:]
    )
    assert names == ["request", "literal_off"]
    kind = "clear_other" if winner else "clear_source"
    assert row[kind] == row["cases"] == row["published"] == 1
    assert row[kind + "_single_joint"] == row[kind + "_relative"] == int(winner > 0)
    assert row[kind + "_eligible"] == 1


@pytest.mark.parametrize(
    "change",
    [
        "not_triggered",
        "began_after",
        "ended_before",
        "window",
        "wrong_role",
        "unpublished",
        "multiple",
        "ambiguous",
        "clipped",
        "recovered",
        "tie",
        "both",
    ],
)
def test_non_candidates_never_use_a_new_publication(change):
    s, m, h, v = scene()
    e = s["events"][0]
    if change == "not_triggered":
        h[1] = []
    elif change == "began_after":
        e["start"] = 21 * 1280
    elif change == "ended_before":
        e["samples"] = 10 * 1280
    elif change == "window":
        h[1] = [12]
    elif change == "wrong_role":
        e["winner"] = 0
    elif change == "unpublished":
        s["events"] = []
    elif change == "multiple":
        s["events"].append(e)
    elif change in ("ambiguous", "clipped", "recovered"):
        e[change] = True
    elif change == "tie":
        s["profile"] = "tie"
    elif change == "both":
        s["detected"][0] = True
        h[0] = [21]
    if change in ("not_triggered", "began_after", "ended_before", "wrong_role"):
        with pytest.raises(Invalid, match="ar228_hit|ar228_time|ar228_winner"):
            study._observe(s, m, h, v)
        return
    label, value = study._observe(s, m, h, v)
    if change == "window":
        assert not any(value.values())
    elif change == "tie":
        assert label == "clear_tie"
    elif change == "both":
        assert value["eligible"] and not value["relative"]
    else:
        assert value is None
        assert label == ("protected" if change in ("clipped", "recovered") else change)


@pytest.mark.parametrize("bad", [-4, 4, True, "0", None])
def test_no_python_index_aliases_on_a_winner(bad):
    slot, signals, hits, vads = scene(0)
    slot["events"][0]["winner"] = bad
    with pytest.raises(Invalid, match="ar228_winner"):
        study._observe(slot, signals, hits, vads)


def test_partition_preserves_every_profile_and_direction(monkeypatch):
    f = _Fixture()
    mocked = scene()

    def gen(*args):
        for s in f.slots:
            yield (
                dict(profile=s["profile"]),
                dict(id=s["id"]),
                mocked[1],
                [[20] if k else [] for k in s["detected"]],
                mocked[3],
            )

    monkeypatch.setattr(study, "_stream", gen)
    monkeypatch.setattr(study.a, "plan", lambda _: None)
    f.slots[8]["events"] = mocked[0]["events"]
    f.slots[8]["detected"] = mocked[0]["detected"]
    data = (f.cases, f.slots, {})
    d = study._summarize(Path("."), data, {})
    assert d["forward"]["request"]["clear"]["clear_other_joint"] == 1
    assert d["forward"]["literal_off"]["all"]["unpublished"] == 11
    assert d["reverse"]["literal_off"]["all"]["unpublished"] == 12
    assert d["reverse"]["without_name"]["all"]["unpublished"] == 468
    f.slots[0]["order"] = "reverse"
    with pytest.raises(Invalid, match="ar228_pair"):
        study._summarize(Path("."), data, {})


def test_reverification_rejects_changed_aggregate(tmp_path, monkeypatch):
    root = tmp_path.resolve()
    root.chmod(0o700)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    monkeypatch.setattr(study, "build", lambda root: b'{"cases":1392}')
    pin = study.run(root)
    assert study.run(root, pin) == pin
    with pytest.raises(Invalid, match="ar228_exists"):
        study.run(root)
    monkeypatch.setattr(study, "build", lambda root: b'{"cases":1391}')
    with pytest.raises(Invalid, match="ar228_verify"):
        study.run(root, pin)
    assert study.main([str(root), "--verify", pin, "--verify", pin]) == 1
