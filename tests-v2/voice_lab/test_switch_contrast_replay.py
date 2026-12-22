"""WK427. Neither a current checkout nor an adjacent capture can stand in for its parent."""

from copy import deepcopy

import pytest

from experiment import Invalid
from hybrid_run import encode, sha
import lost_replay
import switch_contrast_replay as lab
import test_switch_contrast_run as old

data = old.data
bank = old.bank


def _live():
    return dict(
        reader=lab.wk.a.READER,
        runner="c" * 40,
        replay=dict(driver="c" * 40, files={"engine": "d" * 64}),
        threads=4,
        offline=True,
    )


def _recorded(live):
    return dict(
        live,
        runner=lab.wk.ACQUISITION,
        replay=dict(live["replay"], driver=lab.wk.ACQUISITION),
    )


@pytest.mark.parametrize(
    "bad",
    ["runner", "driver", "runtime", "here", "reader", "file", "bool", "add", "body"],
)
def test_preserve_exact_runtime_and_receipt_revisions(bad):
    spec = _live()
    receipt = _recorded(deepcopy(spec))
    doc = dict(reader=receipt)
    copy = deepcopy(spec)
    assert lab._bind_reader(encode(doc), spec, "c" * 40) == receipt
    assert spec == copy
    if bad == "runner":
        receipt["runner"] = lab.CATALOG_REV
    if bad == "driver":
        receipt["replay"]["driver"] = "c" * 40
    if bad == "runtime":
        spec["runner"] = lab.wk.ACQUISITION
    if bad == "here":
        spec["replay"]["driver"] = lab.CATALOG_REV
    if bad == "reader":
        spec["reader"] = receipt["reader"] = "a" * 40
    if bad == "file":
        receipt["replay"]["files"]["engine"] = "b" * 64
    if bad == "bool":
        receipt["offline"] = 1
    if bad == "add":
        receipt["unused"] = 1
    if bad == "body":
        doc = {}
    with pytest.raises(Invalid, match="wk427_(reader|runtime|first)"):
        lab._bind_reader(encode(doc), spec, "c" * 40)


@pytest.mark.parametrize("bad", ["ancestor", "modify", "more", "less"])
def test_no_unaudited_change_can_separate_the_checkouts(monkeypatch, bad):
    diff = "A\ttests-v2/voice_lab/x.py\nA\ttests-v2/voice_lab/test_x.py"
    ancestor = "before"
    monkeypatch.setattr(
        lab.wk.a, "_git", lambda op, *_: diff if op == "diff" else ancestor
    )
    lab._edge("before", "after", ["x"])
    if bad == "ancestor":
        ancestor = "other"
    if bad == "modify":
        diff = diff.replace("A\t", "M\t")
    if bad == "more":
        diff += "\nA\ttests-v2/voice_lab/y.py"
    if bad == "less":
        diff = diff.splitlines()[0]
    with pytest.raises(Invalid, match="wk427_history"):
        lab._edge("before", "after", ["x"])


@pytest.mark.parametrize("bad", ["alter", "runtime", "none"])
def test_replay_binds_all_six_independent_reader_headers(
    bank, tmp_path, monkeypatch, bad
):
    source, pcm, spec, raw = bank
    root = tmp_path.resolve()
    root.chmod(0o700)
    revision = "a" * 40
    live = dict(spec, runner=revision, replay=dict(driver=revision))
    captured = _recorded(live)
    for i, (order, arm) in enumerate(lab.wk.a.STEPS):
        header = deepcopy(captured)
        if i == 5 and bad == "alter":
            header["runner"] = revision
        key = lab.wk.a.PAGES + order + "-" + arm
        raw[key] = old._ct2(pcm, header, order, arm)
    for title, body in raw.items():
        lab.wk.stage.store_new(root, root / title, {lab.wk.a.DOCUMENT: body})
    pins = [sha(v) for v in raw.values()]
    monkeypatch.setattr(lab.wk, "_start", lambda _: dict(driver=revision))
    monkeypatch.setattr(lab, "_bind", lambda _: deepcopy(source))
    monkeypatch.setattr(lab.wk.a, "load", lambda _: pcm)
    values = iter([(0, live), (int(bad == "runtime"), live)] * 2)
    monkeypatch.setattr(lost_replay, "_source", lambda *_: next(values))
    if bad != "none":
        with pytest.raises(
            Invalid, match="wk356_rebuilt" if bad == "alter" else "wk427_changed"
        ):
            lab.evaluate(root, None, pins)
        assert not (root / lab.OUT).exists()
        return
    pin = lab.evaluate(root, None, pins)
    assert pin == lab.evaluate(root, None, pins, pin)
    result = lab.wk.stage.record(lab.wk.a._open(root / lab.OUT, pin), "result")
    assert result["source"] == source and result["reader_sha256"] == sha(
        encode(captured)
    )
    assert result["replay"]["driver"] == revision
    assert not result["production_authorized_by_report"]
    assert not result["physical_actions_measured"]
