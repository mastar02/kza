"""OF2 must keep the old readings byte-for-byte except for a new PCM interval."""

from copy import deepcopy

import pytest

from experiment import Invalid
import onset_pairs as op
from hybrid_run import encode, sha
from test_endpoint_reads import inputs, fake


def plan(path):
    manifest, data = inputs(path)
    x = data["a"][0]
    before = dict(cur=[x], h90=[deepcopy(x)])
    after = deepcopy(before)
    # The last interval only moves its left edge. The PCM pattern repeats,
    # so a check based on sample level alone would miss the new interval.
    for rows in after.values():
        rows[0]["clips"][1]["start"] = 0
    columns, totals = op.ep.compare(manifest, before, path, infer=fake)
    assert totals["unique_pairs"] == 2
    return (manifest, path, before, columns, after, dict(source="test"))


def replay(monkeypatch, path):
    state = plan(path)
    calls = []

    def infer(k, i, x):
        calls.append((k, i, len(x)))
        obs = fake(k, i, x)
        obs["reads"][0]["text"] = "distinto"
        return obs

    def synth(root, bank, manifest, pending):
        return op.ep.compare(manifest, pending, bank, infer=infer)

    monkeypatch.setattr(op.sp, "_decode", synth)
    result = op._assemble(path, state)
    assert calls == [("cur", 0, 19200)]
    return state, result


def test_reuse_and_rebind(monkeypatch, tmp_path):
    state, result = replay(monkeypatch, tmp_path)
    columns, body = result
    assert columns["cur"] == columns["h90"]
    rows = columns["cur"].splitlines()
    assert rows[0] == state[3]["cur"].splitlines()[0]
    assert op.parse(rows[1])["clip"] == 1
    assert op.parse(rows[1])["samples"] == 19200
    assert op.parse(rows[1])["reads"][0]["text"] == "distinto"
    assert op.parse(body)["unique_pairs"] == 1

    def check(wire, initial, totals, files):
        assert wire == encode(dict(**initial, **totals, files=files))

    monkeypatch.setattr(op.ep, "validate", check)
    monkeypatch.setattr(op.sp, "_decode", None)
    assert result == op._assemble(tmp_path, state, result)


@pytest.mark.parametrize(
    "field,value",
    [
        ("start", 640),
        ("start", 2560),
        ("end", 20480),
        ("kind", 5),
        ("shadow", "a"),
        ("command_tail", "quiet"),
        ("solo", False),
        ("leading_speech_cut", True),
        ("score", 0.55),
        ("rms", 0.25),
    ],
)
def test_not_a_simple_prefix(tmp_path, field, value):
    _, _, before, raw, after, _ = plan(tmp_path)
    after["cur"][0]["clips"][1][field] = value
    with pytest.raises(Invalid, match="of2_(onset|clip)"):
        op._plan(before, raw, after)


def test_never_extend_a_secondary_even_if_other_columns_agree(tmp_path):
    _, _, before, raw, after, _ = plan(tmp_path)
    for bundle in before, after:
        bundle["cur"][0]["clips"][1].update(kind=5, shadow="prueba")
    with pytest.raises(Invalid, match="of2_onset"):
        op._plan(before, raw, after)


def test_trace_and_slot_count_cannot_change(tmp_path):
    _, _, before, raw, after, _ = plan(tmp_path)
    after["cur"][0]["trace"] = []
    with pytest.raises(Invalid, match="of2_trace"):
        op._plan(before, raw, after)
    after["cur"][0].pop("trace")
    after["cur"][0]["clips"].pop()
    with pytest.raises(ValueError):
        op._plan(before, raw, after)


def test_changed_unchanged_input_rejected_even_with_new_seal(monkeypatch, tmp_path):
    state, (columns, body) = replay(monkeypatch, tmp_path)
    revised = op.parse(body)
    for name, wire in columns.items():
        rows = wire.splitlines()
        changed = op.parse(rows[0])
        changed["reads"][0]["text"] = "nuevo"
        columns[name] = encode(changed) + rows[1] + b"\n"
        revised["files"][name] = sha(columns[name])
    with pytest.raises(Invalid, match="of2_preserved"):
        op._assemble(tmp_path, state, (columns, encode(revised)))


def test_two_surfaces_cannot_supply_different_pairs(tmp_path):
    _, _, before, raw, _, _ = plan(tmp_path)
    raw["cur"] = raw["cur"].replace(b"prueba", b"otra")
    with pytest.raises(Invalid, match="of2_reused"):
        op._extract(before, raw)


def test_identical_no_experiment(tmp_path):
    _, _, before, raw, _, _ = plan(tmp_path)
    with pytest.raises(Invalid, match="of2_unchanged"):
        op._plan(before, raw, before)


@pytest.mark.parametrize(
    "name", ["other", "of2-../bad", "of2-", "of2-CANARY", "of2-unsafe.txt"]
)
def test_paths_closed(name, tmp_path):
    with pytest.raises(Invalid):
        op.run(tmp_path, tmp_path / name, "guard", ())
