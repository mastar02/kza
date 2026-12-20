"""FT70-I. Synthetic FT64 views, FJ2 deliveries and in-memory lookup doubles."""

from copy import deepcopy
import struct

import numpy as np
import pytest

import delivery_script_inputs as scripts
from experiment import Invalid
from hybrid_run import encode, sha
import test_delivery_signals as synthetic

campaign = synthetic.campaign
archive = synthetic.archive
sealed = synthetic.sealed
distinct_waves = synthetic.distinct_waves
recorded = synthetic.recorded
ROOT = synthetic.ROOT


@pytest.fixture(scope="module")
def fixture(recorded):
    data = scripts.signals.load(ROOT)
    cases, _, _, items, views = data
    assert data[:4] == recorded[0]
    labels = [
        [k, [(name, sha(pcm.tobytes())) for name, pcm in group.items()]]
        for k, group in views.items()
    ]
    with pytest.MonkeyPatch.context() as m:
        # Only pins for this invented matrix change. Rebuild the inventory
        # from the 16 batches again through the normal FT64 loader.
        m.setattr(scripts.runs, "WAVES", sha(encode(labels)))
        m.setattr(scripts.runs.echo, "CASES", sha(encode(cases)))
        m.setattr(scripts.runs.echo, "INVENTORY", sha(encode(list(items.items()))))
        loaded = scripts.load(ROOT)
        assert loaded[:4] == data[:4]
        yield data, loaded[-1]


def _stats(read):
    return struct.pack(
        "<fff", read["avg_logprob"], read["compression_ratio"], read["no_speech_prob"]
    )


def test_every_digest_and_case_matches_the_sealed_delivery(fixture, capsys):
    (cases, ledger, baseline, items, views), books = fixture
    assert len(cases) == 1204 and tuple(books) == ("recorded", "reference")
    ids = [k for k in cases if ledger[k]]
    assert len(ids) == 312 and all(list(b) == ids for b in books.values())
    seen, copies, changed, partial = set(), set(), set(), set()
    for k in ids:
        item, entry = items[k], ledger[k]
        first = item["reads"][0]
        complete = entry["complete"]
        assert baseline[k]["bits"]["coverage"] is complete
        assert complete is (
            entry["begin"] <= cases[k]["onset"] and entry["end"] >= cases[k]["end"]
        )
        if not complete:
            partial.add(cases[k]["cohort"])
        raw = views[k]["native"].tobytes()
        pins = [sha(bytes(4 * pad) + raw) for pad in (0, 2560, 5120)]
        assert entry["key"] == pins[0] and seen.isdisjoint(pins)
        seen.update(pins)
        for arm in books:
            packet = books[arm][k]
            assert list(packet) == pins
            text = (
                cases[k]["text"] if arm == "reference" and complete else first["text"]
            )
            if text != first["text"]:
                changed.add(k)
            for pin, profile, pad in zip(
                pins, ("native", "left160", "left320"), (0, 2560, 5120), strict=True
            ):
                row = packet[pin]
                assert row == dict(
                    id=k,
                    samples=item["samples"] + pad,
                    profile=profile,
                    read=dict(first, text=text),
                )
                assert _stats(row["read"]) == _stats(first)
                assert row["read"] is not first
                copies.add(id(row["read"]))
    assert len(seen) == 936 and len(copies) == 1872
    assert changed and changed == {
        k
        for k in ids
        if ledger[k]["complete"] and cases[k]["text"] != items[k]["reads"][0]["text"]
    }
    assert partial == {"reference", "variant", "control"}
    # The packet set has no array, extra trace, tail or permission field.
    assert b"command_tail" not in encode(books)
    assert capsys.readouterr() == ("", "")


@pytest.mark.parametrize("cohort", ["reference", "variant", "control"])
def test_first_read_and_signed_zero_survive_a_different_retry(fixture, cohort):
    (cases, ledger, _, items, views), _ = fixture
    for complete in (True, False):
        k = next(
            k
            for k in views
            if ledger[k]["complete"] is complete and cases[k]["cohort"] == cohort
        )
        first = dict(
            text="", avg_logprob=-0.0, compression_ratio=1.25, no_speech_prob=0.875
        )
        retry = dict(first, text="sólo reintento", avg_logprob=-0.25)
        item = dict(items[k], reads=[first, retry])
        packets = scripts._pack(cases[k], ledger[k], item, views[k])
        for arm, packet in packets.items():
            expected = cases[k]["text"] if arm == "reference" and complete else ""
            assert len(packet) == 3
            for row in packet.values():
                assert row["read"]["text"] == expected and _stats(
                    row["read"]
                ) == _stats(first)
        next(iter(packets["reference"].values()))["read"]["text"] = "changed"
        assert all(not row["read"]["text"] for row in packets["recorded"].values())
        assert first["text"] == ""


def test_block_order_limits_and_fresh_copies(fixture):
    _, books = fixture
    original = encode(books)
    keys = list(reversed(books["recorded"]))[:80]
    result = scripts.batch(books, "reference", keys)
    assert len(result) == 240
    assert list(result) == [pin for k in keys for pin in books["reference"][k]]
    assert [row["profile"] for row in result.values()] == [
        "native",
        "left160",
        "left320",
    ] * 80
    k = keys[0]
    first = next(iter(result.values()))
    first["read"].update(text="mutated", avg_logprob=-0.125)
    first["id"] = "mutated"
    assert encode(books) == original
    assert scripts.batch(books, "reference", (k,)) == books["reference"][k]
    assert scripts.batch(books, "recorded", [k]) == books["recorded"][k]


@pytest.mark.parametrize(
    "flaw", ["empty", "duplicate", "oversized", "unknown", "absent", "arm", "unordered"]
)
def test_bad_batch_requests_are_not_silently_reduced(fixture, flaw):
    (cases, ledger, _, _, _), books = fixture
    first = next(iter(books["recorded"]))
    keys = {
        "empty": [],
        "duplicate": [first, first],
        "oversized": list(books["recorded"])[:81],
        "unknown": [first, "other"],
        "absent": [next(k for k in cases if ledger[k] is None)],
        "arm": [first],
        "unordered": {first},
    }
    with pytest.raises(Invalid):
        scripts.batch(books, "record" if flaw == "arm" else "recorded", keys[flaw])


@pytest.mark.parametrize(
    "flaw",
    [
        "unknown_field",
        "unknown_read",
        "profile",
        "size",
        "id",
        "cross",
        "drift",
        "swapped",
        "extra",
        "numeric",
        "partial",
    ],
)
def test_corrupted_books_fail_before_a_flattened_lookup_is_exposed(fixture, flaw):
    _, original = fixture
    books = deepcopy(original)
    a, b = list(books["reference"])[:2]
    packet = books["reference"][a]
    pin = next(iter(packet))
    row = packet[pin]
    if flaw == "unknown_field":
        row["command_tail"] = "quiet"
    elif flaw == "unknown_read":
        row["read"]["retry"] = True
    elif flaw == "profile":
        row["profile"] = "left160"
    elif flaw == "size":
        row["samples"] += 1
    elif flaw == "id":
        row["id"] = b
    elif flaw == "cross":
        for book in books.values():
            book[b] = {p: dict(v, id=b) for p, v in book[a].items()}
    elif flaw == "drift":
        row["read"]["text"] += "!"
    elif flaw == "swapped":
        books["reference"][a] = dict(reversed(packet.items()))
    elif flaw == "extra":
        packet["e" * 64] = row
    elif flaw == "numeric":
        for v in packet.values():
            v["read"]["avg_logprob"] = (
                -0.03125 if v["read"]["avg_logprob"] != -0.03125 else -0.0625
            )
    else:
        del packet[pin]
    with pytest.raises(Invalid):
        scripts.batch(books, "reference", [a, b])


@pytest.mark.parametrize(
    "flaw", ["right", "s16", "nonfinite", "negative_zero", "tail", "size", "native"]
)
def test_profiles_are_prefix_only_and_require_bit_exact_f32(fixture, flaw):
    (_, ledger, _, items, views), _ = fixture
    k = next(iter(views))
    group = dict(views[k])
    x = group["left320"].copy()
    if flaw == "right":
        x = np.roll(x, -5120)
    elif flaw == "s16":
        x[0] = 1 / 32768
    elif flaw == "nonfinite":
        x[-1] = np.nan
    elif flaw == "negative_zero":
        x[1] = -0.0
    elif flaw == "tail":
        x[-1] += 1 / 32768
    elif flaw == "size":
        x = x[:-1280]
    else:
        group["native"] = views[next(reversed(views))]["native"]
    group["left320"] = np.frombuffer(x.tobytes(), dtype="<f4")
    with pytest.raises(Invalid):
        scripts._identities(ledger[k], items[k]["samples"], group)


@pytest.mark.parametrize(
    "flaw", ["history", "coverage", "tail", "flag", "inventory", "unrelated_wave"]
)
def test_reject_changed_history_or_even_unused_view(fixture, monkeypatch, flaw):
    (cases, ledger, history, items, views), _ = fixture
    k = next(iter(views))
    if flaw == "history":
        history = dict(history, **{k: {}})
    elif flaw == "coverage":
        ledger = dict(
            ledger, **{k: dict(ledger[k], complete=not ledger[k]["complete"])}
        )
    elif flaw in ("tail", "flag"):
        changed = dict(items[k])
        if flaw == "tail":
            changed["command_tail"] = "changed"
        else:
            changed["leading_speech_cut"] = not changed["leading_speech_cut"]
        items = dict(items, **{k: changed})
    elif flaw == "inventory":
        cases = dict(reversed(cases.items()))
    else:
        views = dict(views, **{k: dict(views[k], hp100=views[k]["left320"])})
    data = cases, ledger, history, items, views
    monkeypatch.setattr(scripts.signals, "load", lambda path: data)
    with pytest.raises(Invalid):
        scripts.load(ROOT)
