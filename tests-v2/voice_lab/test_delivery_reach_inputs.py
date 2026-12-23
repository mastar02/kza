"""FT73-I. Tiny synthetic signals on a complete BA1 schedule and six sealed doubles."""

from copy import deepcopy
import json
import sys
from types import SimpleNamespace

import pytest

import delivery_reach_inputs as reach
from experiment import Invalid
from hybrid_run import encode, sha
from test_causal_transfer import _scores
from test_delivery_edges import _frames
from test_delivery_margins import YES, NO
from test_transfer_reads import sealed as sealed

ipa = reach.ipa
stage = reach.stage


def _offline(*args, **kwargs):
    pytest.fail("unexpected inference")


@pytest.fixture(scope="module")
def bank(tmp_path_factory, request):
    # FT58-R's fixture includes real forward/reverse ledgers with divergent
    # ASR outputs. Only three waves contain an interval, one ends at the cap.
    (cases, _, views), inventory, reports = request.getfixturevalue("sealed")
    root = tmp_path_factory.mktemp("ft73").resolve()
    root.chmod(0o700)
    edges = ipa.edges
    stage.store_new(root, root / edges.bank.FOLDER, inventory)
    pins = {}
    for name, files in reports.items():
        stage.store_new(root, root / ("ft57br-" + name), files)
        pins[name] = sha(files["index.json"])
    ledger, history, items, frames = {}, {}, {}, {}
    for i, k in enumerate(cases):
        detected = i < 312
        ledger[k] = dict(ambiguous=False, leading_cut=False) if detected else None
        history[k] = dict(bits=dict(command=detected, detected=detected, success=False))
        items[k] = {} if detected else None
        frames[k] = _frames(_scores(i))
    wave = edges.bank._wave

    def readonly(path, case):
        audio = wave(path, case)
        audio.flags.writeable = False
        return audio

    with pytest.MonkeyPatch.context() as bind:
        bind.setitem(sys.modules, "onnxruntime", None)
        source = dict(dirty=False, runners={"trial": "a" * 64, "audio": "c" * 64})
        bind.setattr(ipa.exp, "source", lambda: dict(source, git="b" * 40))
        bind.setattr(edges.bank, "_wave", readonly)
        for module in (edges.observation, reach.veto):
            bind.setattr(module, "INVENTORY", sha(inventory["index.json"]))
        bind.setattr(edges.echo, "load", lambda path: (cases, ledger, history, items))
        bind.setattr(edges.signals, "ITEMS", sha(encode(list(items.items()))))
        bind.setattr(reach.acoustic, "load", lambda path: frames)
        bind.setattr(ipa.ipa, "checked_models", lambda path: {})
        bind.setattr(ipa.margins.delivery_reads, "BASELINE", sha(encode(history)))
        bind.setattr(reach, "BASELINE", sha(encode(history)))
        _, _, _, pcm, layout = edges.load(root)
        bind.setattr(ipa, "COUNT", len(pcm))
        samples = ipa._samples(pcm)
        clips = [(s.key, sha(s.pcm), len(s.pcm) // 2) for s in samples]
        inputs = sha(encode([cases, ledger, history, clips, list(layout.items())]))
        bind.setattr(ipa, "EVIDENCE", inputs)
        _, current = ipa._source(root)
        assert current["source"]["git"] != reach.PRODUCER
        bind.setattr(reach, "BASIS", sha(encode(dict(current, source=source))))
        plan = dict(current, source=dict(source, git=reach.PRODUCER))

        def engine(paths, threads, output):
            output["runtime"] = dict(provider="CPUExecutionProvider", threads=threads)
            return lambda x: NO if reverse and x == samples[0].pcm else YES

        bind.setattr(ipa.phonetic.ipa, "Engine", engine)
        runs = []
        for reverse in (False, True):
            runs.append(ipa.phonetic.pass_once(samples, {}, reverse))
        bind.setattr(ipa.phonetic.ipa, "Engine", _offline)
        bind.setattr(ipa.phonetic, "pass_once", _offline)
        data = cases, history, layout, samples
        totals = ipa._metrics(*data, runs)
        assert len(totals["changes"]["decisions"]) == 1
        bodies = ipa._files(plan, runs, 123, totals)
        stage.store_new(root, root / ipa.FOLDER, bodies)
        yield SimpleNamespace(
            root=root,
            pins=pins,
            pin=sha(bodies[ipa.INDEX]),
            data=data,
            views=views,
            plan=plan,
            files=bodies,
        )


def test_complete_receipts_keep_absent_capped_fragmented_and_disagreements(
    bank, capsys
):
    pins = dict(reversed(bank.pins.items()))
    cases, base, flags, views, clock, tails, readings = reach.load(
        bank.root, bank.pin, pins
    )
    assert (cases, base) == bank.data[:2] and views == bank.views
    assert (
        len(cases) == 1204 and sum(r["bits"]["command"] for r in base.values()) == 312
    )
    assert list(cases) == list(flags) == list(base)
    first, split, cap, absent = list(flags.values())[:4]
    assert first == dict(single=True, default=True, long=True, all=False)
    assert not any(split.values())
    assert not any(cap.values()) and not any(absent.values())
    assert clock["pause"][0].closed_at == tails["pause"][0].closed_at == 33
    assert len(views["pause"][1]) == 2
    assert clock["pause"][2].closed_at is None and clock["pause"][3] is None
    assert tails["pause"][2:] == [None] * 1202
    assert tuple(readings) == reach.readers.NAMES
    forward, backward = readings["q17"]
    key = next(iter(forward))
    assert forward[key]["status"] == "ok" and backward[key]["status"] == "truncated"
    assert list(pins) == list(reversed(bank.pins)) and pins == bank.pins
    assert capsys.readouterr() == ("", "")


@pytest.mark.parametrize(
    "fault", "producer rule code report samples order direction decisions extra".split()
)
def test_resealing_cannot_replace_the_producer_or_its_results(
    bank, tmp_path, monkeypatch, fault
):
    root = tmp_path.resolve()
    root.chmod(0o700)
    files = dict(bank.files)
    index = json.loads(files[ipa.INDEX])
    name = ipa.REPORT if fault == "report" else ipa.ORDERS[1]
    body = json.loads(files[name])
    if fault == "producer":
        index["plan"]["source"]["git"] = "b" * 40
    elif fault in ("rule", "code"):
        index["plan"][fault] = {}
    elif fault == "report":
        body["groups"]["all"]["n"] -= 1
    elif fault == "samples":
        next(iter(body["readings"].values()))["pcm"] = "0" * 64
    elif fault == "order":
        body["timing"]["pcm16_sequence_sha256"] = "1" * 64
    elif fault == "direction":
        body["reverse"] = False
    elif fault == "decisions":
        vote = next(iter(body["readings"].values()))["kept"]
        vote["selected"] = not vote["selected"]
    else:
        index["extra"] = False
    files[name] = encode(body)
    index["outputs"][name] = sha(files[name])
    files[ipa.INDEX] = encode(index)
    stage.store_new(root, root / ipa.FOLDER, files)
    monkeypatch.setattr(ipa, "_inventory", lambda path: bank.data)
    with pytest.raises(Invalid):
        reach._phonetic(root, sha(files[ipa.INDEX]), bank.plan)


@pytest.mark.parametrize("fault", "files dirty revision model runner".split())
def test_only_a_real_checkout_id_may_change(bank, monkeypatch, fault):
    paths, plan = ipa._source(bank.root)
    if fault == "files":
        plan["code"]["delivery_ipa.py"] = "0" * 64
    elif fault == "dirty":
        plan["source"]["dirty"] = True
    elif fault == "runner":
        plan["source"]["runners"] = {}
    elif fault == "revision":
        plan["source"]["git"] = "not-a-revision"
    else:
        plan["models"] = {}
    monkeypatch.setattr(ipa, "_source", lambda path: (paths, plan))
    with pytest.raises(Invalid, match="ft73i_source"):
        reach.load(bank.root, bank.pin, bank.pins)


@pytest.mark.parametrize("fault", "ipa missing extra duplicate malformed".split())
def test_external_pins_are_required_before_reconstruction(bank, monkeypatch, fault):
    pins = bank.pins.copy()
    if fault == "missing":
        pins.pop("nano")
    elif fault == "extra":
        pins["other"] = "0" * 64
    elif fault == "duplicate":
        pins["nano"] = pins["turbo"]
    elif fault == "malformed":
        pins["nano"] = None
    monkeypatch.setattr(ipa, "_inventory", _offline)
    with pytest.raises(Invalid):
        reach.load(bank.root, "1" * 64 if fault == "ipa" else bank.pin, pins)


@pytest.mark.parametrize(
    "fault", "order case cap absent later length pair missing sequence".split()
)
def test_join_rejects_misalignment_even_without_a_vote(bank, fault):
    cases, _, layout, _ = bank.data
    other = dict(cases)
    views = deepcopy(bank.views)
    pause = views["pause"]
    keys = dict.fromkeys(
        p["key"]
        for row in zip(*views.values(), strict=True)
        for parts in row
        for p in parts
    )
    readings = {k: (keys, keys.copy()) for k in reach.readers.NAMES}
    reach._join(cases, layout, other, views, readings)
    if fault == "order":
        other = dict(reversed(other.items()))
    elif fault == "case":
        k = next(iter(other))
        other[k] = dict(other[k], request=int(other[k]["request"]))
    elif fault == "cap":
        pause[2][0]["key"] = "4" * 64
    elif fault == "absent":
        pause[3] = pause[0]
    elif fault == "later":
        pause[1].reverse()
    elif fault == "length":
        pause[1].pop()
    elif fault == "pair":
        readings["nano"] = (keys,)
    elif fault == "missing":
        readings["nano"][1].popitem()
    else:
        readings["nano"] = (keys, dict(reversed(keys.items())))
    with pytest.raises(Invalid):
        reach._join(cases, layout, other, views, readings)


def test_first_reader_pin_cannot_be_exchanged_with_the_second(bank, monkeypatch):
    pins = bank.pins.copy()
    pins["rnnte"], pins["ctces"] = pins["ctces"], pins["rnnte"]
    monkeypatch.setattr(ipa, "_inventory", lambda path: bank.data)
    with pytest.raises(Invalid, match="ac7_seal"):
        reach.load(bank.root, bank.pin, pins)


def test_history_pin_covers_rows_without_a_native_publication(bank, monkeypatch):
    cases, base, layout, samples = bank.data
    base = base.copy()
    absent = next(k for k, v in base.items() if not v["bits"]["command"])
    base[absent] = dict(bits=dict(base[absent]["bits"], detected=True))
    monkeypatch.setattr(ipa, "_inventory", lambda path: (cases, base, layout, samples))
    with pytest.raises(Invalid, match="ft73i_history"):
        reach.load(bank.root, bank.pin, bank.pins)


def test_final_checkout_check_uses_the_actual_reader_revision(bank, monkeypatch):
    original = ipa._source

    def moved(root):
        paths, plan = original(root)
        plan["source"]["git"] = next(revisions)
        return paths, plan

    revisions = iter(("b" * 40, "c" * 40))
    monkeypatch.setattr(ipa, "_source", moved)
    with pytest.raises(Invalid, match="ft73i_drift"):
        reach.load(bank.root, bank.pin, bank.pins)
