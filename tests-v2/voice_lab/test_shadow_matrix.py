"""SV1 validates a single-column intervention before the mock accepts it."""

import copy
from itertools import product

import pytest

import shadow_matrix as sv
from experiment import Invalid
from verifier_io import encode, sha


def sample():
    engines = {
        k: dict(
            text="Nexa" if k == "base" else k, latency_ms=i * 300.0, cpu_ms=i * 600.0
        )
        for i, k in enumerate(sv.ARMS)
    }
    engines["moon"]["text"] = ""
    engines["adapted"]["text"] = "Nexa"
    events = [
        dict(id="a", clips=[dict(kind=1, shadow="")]),
        dict(id="b", clips=[dict(kind=5, shadow="Nexa")]),
        dict(id="c", clips=[]),
    ]
    reads = [
        dict(id=e["id"], reads=[{"text": "ensayo"}], **e["clips"][0])
        for e in events[:2]
    ]
    return {}, events, reads, {"b": engines}


@pytest.mark.parametrize("engine", sv.ARMS)
def test_only_verifier_text_moves(engine):
    raw = sample()
    copy0 = copy.deepcopy(raw)
    bound, files = sv.bind(raw, engine)
    assert raw == copy0 and bound[:3] == raw[:3]
    expected = raw[3]["b"][engine]["text"]
    assert bound[3]["b"]["candidate"]["text"] == expected
    _, events, reads, _ = copy0
    events[1]["clips"][0]["shadow"] = expected
    reads[1]["shadow"] = expected
    assert files == {
        "capture.jsonl": b"".join(map(encode, events)),
        "reads.jsonl": b"".join(map(encode, reads)),
    }
    if engine == "moon":
        assert not expected


@pytest.mark.parametrize(
    "fault",
    ["kind", "shadow", "extra", "all", "missing", "size", "row", "mutate", "alias"],
)
def test_unbound_bank_is_rejected(fault, monkeypatch):
    data = sample()
    _, events, reads, alters = data
    if fault == "kind":
        events[1]["clips"][0]["kind"] = 1
    if fault == "shadow":
        reads[1]["shadow"] = "x"
    if fault == "extra":
        alters["c"] = alters["b"]
    if fault == "all":
        alters["b"]["unsupported"] = {}
    if fault == "missing":
        del alters["b"]["omni"]
    if fault == "size":
        alters["b"]["moon"]["text"] = "á" * 8193
    if fault == "row":
        reads.append(reads[0])
    if fault == "alias":
        events[1]["clips"][0]["shadow"] = ""
    if fault == "mutate":
        original = sv.io.variant

        def replace(*args):
            ans = original(*args)
            ans["reads.jsonl"] = ans["reads.jsonl"].replace(b"ensayo", b"x")
            return ans

        monkeypatch.setattr(sv.io, "variant", replace)
    with pytest.raises(Invalid):
        sv.bind(data, "moon")


def test_timings_are_observed_not_imputed():
    values = [sample()[3]["b"]]
    assert sv.timing(values, "base")["cpu_ms"] is None
    assert sv.timing(values, "moon")["empty"] == 1
    assert sv.timing(values, "omni")["at_budget"] == 0
    assert sv.timing(values, "nano")["at_budget"] == 1
    assert sv.timing(values, "adapted")["same_text"] == 1
    assert sv.timing(values, "nano")["cpu_ms"]["p50"] == 3600


def test_direct_and_identical_secondary_are_checked(monkeypatch):
    rows = {"a": 1, "b": 2}

    def check(a, b):
        if a != b:
            raise Invalid("changed")

    monkeypatch.setattr(sv.scoring, "require_unchanged", check)
    altered = sample()[3]
    after = dict(rows, b=4)
    assert sv.invariant(rows, after, altered, "nano") == 1
    for k in ["adapted", "base"]:
        with pytest.raises(Invalid):
            sv.invariant(rows, after, altered, k)
    with pytest.raises(Invalid):
        sv.invariant(rows, dict(after, a=3), altered, "nano")
    with pytest.raises(Invalid):
        sv.invariant(rows, {"a": 1}, altered, "nano")


def test_profiles_and_concurrency(monkeypatch, tmp_path):
    requests = []

    def fake(run, stage, out, variables):
        assert stage == "synthetic_voice_decisions" and variables["RECEIPTS"] == out
        assert variables["CONCURRENCY"] == 4
        requests.append(variables)
        run["steps"].append(stage)
        out.write_bytes(b"test")
        run["artifacts"][out.name] = sha(b"test")

    monkeypatch.setattr(sv.exp, "rust", fake)
    for k in sv.PROFILES:
        sv.simulate(tmp_path, k)
    assert "SUGGESTION" not in requests[0]
    assert [r.get("SUGGESTION") for r in requests] == [None, "turn_on", "turn_off"]


def test_count_all_profiles_without_treating_them_as_independent(tmp_path, monkeypatch):
    root = tmp_path.resolve()
    monkeypatch.setattr(sv, "source", lambda: {})
    monkeypatch.setattr(sv, "seal", lambda r: None)

    def load(root, split):
        n = sv.io.INPUTS[split][-1]
        return {}, [], [], {str(i): sample()[3]["b"] for i in range(n)}

    seen = []

    def fake(items, folder, engine, reference, execute):
        seen.append((folder.name, engine))
        (folder / engine).mkdir()
        n = sv.io.INPUTS[folder.name][-2]
        return dict(profiles={k: dict(n=n) for k in sv.PROFILES}, blockers=[])

    monkeypatch.setattr(sv.data, "load", load)
    monkeypatch.setattr(sv, "cell", fake)
    result = sv.matrix(root, root / "sv1-test", True)
    assert seen == list(product(sv.SPLITS, sv.ARMS))
    assert result["receipts"] == 12123 and result["latency_ms"]["base"]["n"] == 202
    assert result["blockers"]["nano"] == ["latency"]
    assert result["blockers"]["canary"] == ["eos_fallback"]
    assert not result["production_authorized_by_report"]
    for path in [root / "sv1-test", root / "outside", root.parent / "sv1-else"]:
        with pytest.raises(Invalid):
            sv.matrix(root, path, True)
