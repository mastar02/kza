"""Independent replay, sealing before exposure, no model or audio persistence."""

import json
import os
from types import SimpleNamespace

import pytest

import adapt_eval as lab
from experiment import Invalid


def group(name):
    arms = lab.ARMS if name != "hf2" else ("adapt", "union", "intersection")
    return dict(results_sha256="4" * 64, blockers={a: [name + "_unsafe"] for a in arms})


def test_require_every_method_and_every_bank():
    groups = {k: group(k) for k in lab.SPLITS}
    expect = {k: [k + "_unsafe"] for k in lab.SPLITS}
    assert lab.verdict(groups) == {a: expect for a in lab.ARMS}
    with pytest.raises(Invalid):
        lab.verdict(dict(list(groups.items())[:-1]))
    for name in lab.SPLITS:
        for value in [{}, {"union": ["x"]}, {a: "x" for a in lab.ARMS}]:
            with pytest.raises(Invalid):
                lab.verdict(dict(groups, **{name: dict(groups[name], blockers=value)}))


@pytest.mark.parametrize("anchor,decision", [(None, None), (3, None), (1, 16)])
def test_observe_only_invokes_prediction_on_a_complete_window(anchor, decision):
    np = pytest.importorskip("numpy")
    pcm = np.frombuffer(bytes(16 * 1280 * 4), np.float32)
    x = np.ones(lab.window.SHAPE, np.float32)
    when = lab.window.Window(anchor, decision)
    encoder = SimpleNamespace(window=lambda p: (when, x))
    called = []

    def predict(t, valid):
        called.append(t.shape)
        assert valid.tolist() == [True]
        return [0.2]

    model = SimpleNamespace(predict=predict)
    expected = dict(anchor=anchor, decision=decision, margin=0.2 if decision else None)
    assert lab.observe(encoder, model, pcm) == expected
    assert called == ([(1, 3, 20, 512)] if decision else [])
    with pytest.raises(Invalid):
        lab.observe(encoder, model, pcm.copy())
    if decision:
        model.predict = lambda *_: [float("nan")]
        with pytest.raises(Invalid):
            lab.observe(encoder, model, pcm)


def test_train_is_fixed_before_any_evaluation_and_verified_again(tmp_path, monkeypatch):
    folder = tmp_path / "sc2-test"
    src = dict(program="example")
    encoder = SimpleNamespace(verify=lambda: {"graph": lab.GRAPH})
    model = SimpleNamespace(fingerprint=lambda: "sealed")
    history = []
    changes = set()

    def train(root, clock):
        history.append("train")
        return (
            encoder,
            model,
            dict(
                **lab.BASE,
                source=src,
                encoder=encoder.verify(),
                fit=dict(model=dict(sha256="sealed")),
                drift=("refit" in changes),
            ),
        )

    def evaluation(root, split, input_encoder, predictor, reverse):
        assert (root, input_encoder, predictor) == (tmp_path, encoder, model)
        assert (folder / lab.TRAIN).is_file()
        assert (folder / lab.REPORT).exists() == reverse
        history.append(split)
        current = group(split)
        if "row" in changes:
            current["results_sha256"] = "1" * 64
        if "model" in changes:
            model.fingerprint = lambda: "changed"
        return current, dict(wall=2 if reverse else 1)

    monkeypatch.setattr(lab, "identity", lambda: src)
    monkeypatch.setattr(lab, "train", train)
    monkeypatch.setattr(lab, "evaluate", evaluation)
    pin = lab.run(tmp_path, folder, None)
    a = lab.artifact(folder / lab.REPORT, pin)
    assert (
        a["evidence"]["opens_reserve"]
        is a["evidence"]["production_authorized_by_report"]
        is False
    )
    assert not ((folder / lab.TRAIN).stat().st_mode & 0o077)
    assert set(p.name for p in folder.iterdir()) == {lab.TRAIN, lab.REPORT}
    assert lab.run(tmp_path, folder, pin) == pin
    assert history == ["train", *lab.SPLITS, "train", *reversed(lab.SPLITS)]
    assert a == lab.artifact(folder / lab.REPORT, pin)
    for bad in [None, "1" * 64, "invalid"]:
        with pytest.raises(Invalid):
            lab.run(tmp_path, folder, bad)
    for fault, reason in [
        ("refit", "sc2_refit"),
        ("row", "sc2_order_drift"),
        ("model", "sc2_changed"),
    ]:
        changes.clear()
        changes.add(fault)
        history.clear()
        with pytest.raises(Invalid, match=reason):
            lab.run(tmp_path, folder, pin)
        if fault == "refit":
            assert history == ["train"]
    assert a == lab.artifact(folder / lab.REPORT, pin)
    (folder / lab.TRAIN).write_text("{}")
    with pytest.raises(Invalid):
        lab.prepare(tmp_path, folder, pin)


def test_no_overwrite_no_links_and_no_reencoded_json(tmp_path):
    path = tmp_path / "evidence"
    pin = lab.publish(path, {"id": 1})
    with pytest.raises(FileExistsError):
        lab.publish(path, {"id": 2})
    assert lab.artifact(path, pin) == {"id": 1}
    alias = tmp_path / "alias"
    alias.symlink_to(path)
    with pytest.raises(Invalid):
        lab.artifact(alias, pin)
    os.link(path, tmp_path / "hard")
    with pytest.raises(Invalid):
        lab.artifact(path, pin)
    second = tmp_path / "other"
    for body in [b'{"v":1,"v":1}\n', b'{"v": 1}', b"[]\n"]:
        second.write_bytes(body)
        with pytest.raises(Invalid):
            lab.artifact(second, lab.sha(body))
    with pytest.raises(Invalid):
        lab.prepare(tmp_path, tmp_path / "hf2", None)
    with pytest.raises(Invalid):
        lab.prepare(tmp_path, tmp_path / "inner/sc2-test", None)


def test_fresh_reverse_reconstructs_exact_row_order_without_saving_keys(
    tmp_path, monkeypatch
):
    np = pytest.importorskip("numpy")
    from test_adapt_score import synth

    entries, old = {}, {}
    for i, case in enumerate(lab.hf2.fw.grid()):
        meta, _ = lab.hf2.fw.render(case, synth)
        entries[case.key] = dict(metadata=meta, i=i)
        old[case.key] = dict(
            frames=meta["samples"] // 1280,
            first=dict.fromkeys(lab.adapt_score.hf2.hf.ARMS),
        )
    prior = dict(
        cases=512,
        rows=old,
        bank=dict(manifest_sha256=lab.BANK, waves_sha256=lab.hf2.WAVES),
    )
    path = tmp_path / "rc36hf2eval1/compare.json"
    path.parent.mkdir()
    monkeypatch.setattr(lab, "ORIGINAL", lab.publish(path, prior))

    def inventory(assets, weights, bank, pin):
        assert assets == tmp_path / "assets"
        assert weights == tmp_path / "rc35lma/mel.weights"
        assert bank == tmp_path / "rc36hf2bank1/bank" and pin == lab.BANK
        return None, None, entries, None

    monkeypatch.setattr(lab.hf2, "inventory", inventory)

    def signal(path, case, entry):
        pcm = np.array([entry["i"]], np.float32)
        pcm.flags.writeable = False
        return pcm

    monkeypatch.setattr(lab.hf2, "signal", signal)
    seen = []

    def process(pcm):
        seen.append(int(pcm[0]))
        return dict(anchor=None, decision=None, margin=None)

    first = lab.fresh(tmp_path, process, False)
    assert first == lab.fresh(tmp_path, process, True)
    assert first["cases"] == 512 and first["summary"]["full"]["requests"] == 192
    assert seen == list(range(512)) + list(reversed(range(512)))
    raw = json.dumps(first)
    assert all(k not in raw for k in entries)

    def mutate(pcm):
        pcm.flags.writeable = True
        pcm[0] += 1
        pcm.flags.writeable = False
        return process(pcm)

    with pytest.raises(Invalid, match="sc2_hf_pcm"):
        lab.fresh(tmp_path, mutate, False)
    path.write_bytes(path.read_bytes() + b" ")
    with pytest.raises(Invalid, match="sc2_pin"):
        lab.fresh(tmp_path, process, True)


@pytest.mark.parametrize("platform,peak", [("linux", 2049), ("darwin", 3)])
def test_memory_units(monkeypatch, platform, peak):
    monkeypatch.setattr(
        lab.resource, "getrusage", lambda *_: SimpleNamespace(ru_maxrss=2049)
    )
    monkeypatch.setattr(lab.sys, "platform", platform)
    assert lab.peak_kib() == peak


@pytest.mark.parametrize(
    "err", [Invalid("private argument"), RuntimeError("private error")]
)
def test_cli_does_not_echo_input_on_errors(tmp_path, monkeypatch, capsys, err):
    def stop(*a):
        raise err

    monkeypatch.setattr(lab, "run", stop)
    assert lab.main([str(tmp_path), str(tmp_path / "private")]) == 2
    streams = capsys.readouterr()
    assert "private" not in streams.out + streams.err
