"""FT92-W. Synthetic FT89-R pairs, actual worker options, no native models."""

import json
from pathlib import Path
import sys
from types import SimpleNamespace as Obj

import pytest

from experiment import Invalid
from hybrid_run import encode, sha
import prefix_whisper as lab
from test_prefix_words import _bank


def forbidden(*args, **kwargs):
    pytest.fail("unexpected engine, weight access or GPU probe")


@pytest.fixture
def rig(monkeypatch, tmp_path):
    root = tmp_path.resolve()
    root.chmod(0o700)
    for k, v in lab.ENV.items():
        monkeypatch.setenv(k, v)
    monkeypatch.syspath_prepend(str(lab.rw.WORKER))
    from nexa_ml import review

    monkeypatch.setattr(lab, "sys", Obj(platform="linux", stderr=sys.stderr))
    monkeypatch.setattr(lab, "_source", lambda: dict(revision="fixture"))
    monkeypatch.setattr(
        lab.fa,
        "_packages",
        lambda: dict(versions=lab.fa.VERSIONS, vad_sha256=lab.fa.VAD),
    )
    monkeypatch.setattr(lab.fa, "_sample", forbidden)
    monkeypatch.setattr(lab.vd, "_infer", forbidden)
    for suite in lab.bank.FOLDERS:
        folder = root / ("ft85r-" + suite)
        folder.mkdir(mode=0o700)
        lab.store.publish(folder / "summary.json", encode(summary(suite)))

    def inputs(path, suite, ordered):
        assert path == root and ordered == list(summary(suite)["streams"].values())
        return *fabricated(suite), summary(suite)

    monkeypatch.setattr(lab.bank, "_read", inputs)
    r = Obj(
        root=root,
        loaded=[],
        reads=[],
        checked=[],
        released=[],
        stamp=1,
        divergent=False,
    )
    r.backend = Obj(
        device="cpu",
        compute_type="int8_float32",
        is_multilingual=True,
        unload_model=lambda: r.released.append(1),
    )
    monkeypatch.setattr(lab.rw, "model_files", lambda path: {"bundle": path})
    monkeypatch.setattr(lab.exp, "stamps", lambda files: {"bundle": r.stamp})
    monkeypatch.setattr(
        lab.rw,
        "weights",
        lambda files: r.checked.append(("review-cpu", files["bundle"])),
    )

    def turbo_weights(path):
        r.checked.append(("turbo-cpu", path))
        return {"bundle": r.stamp}

    monkeypatch.setattr(lab.fa.si, "weights", turbo_weights)

    def transcribe(x, **options):
        assert not x.flags.writeable
        r.reads.append((sha(x), options))
        if len(r.reads) == 1 or (len(r.reads) == 10 and not r.divergent):
            return iter(()), None
        return iter(
            [
                Obj(
                    text="uno",
                    compression_ratio=1.0,
                    avg_logprob=-0.21,
                    no_speech_prob=0.0,
                )
            ]
        ), None

    r.model = Obj(model=r.backend, transcribe=transcribe)

    def load(path, **kw):
        r.loaded.append((path, kw))
        return r.model

    monkeypatch.setattr(
        review, "review_loader", lambda path, **kw: lambda: load(path, **kw)
    )
    monkeypatch.setitem(
        sys.modules, "faster_whisper", Obj(__file__=__file__, WhisperModel=load)
    )

    def digest(path):
        assert path == Path(__file__).parent / "assets/silero_vad_v6.onnx"
        return lab.fa.VAD

    monkeypatch.setattr(lab.exp, "digest", digest)
    return r


def fabricated(suite):
    return _bank(dict(extra=2), {}, dict(request=False, extra=1), ba1=suite == "ba1")


def summary(suite):
    return dict(
        streams={k: sha(k.encode()) for k in lab.bank._paths(suite)},
        synthetic_only=True,
    )


def args(r, suite="vd54", name="turbo-cpu"):
    return r.root, suite, sha(encode(summary(suite))), name


def output(r, suite="vd54", name="turbo-cpu"):
    return r.root / ("ft92w-" + suite + "-" + name)


@pytest.mark.parametrize(
    ("name", "suite", "beam"), [("review-cpu", "ba1", 1), ("turbo-cpu", "vd54", 5)]
)
def test_worker_recipes_two_orders_no_padding_or_gpu(
    rig, name, suite, beam, monkeypatch, capsys
):
    r = rig
    call = args(r, suite, name)
    receipt = lab.run(*call)
    out = output(r, suite, name)
    assert r.checked == [(name, r.root)] * 2
    models = r.root / "assets/models"
    if name == "review-cpu":
        assert r.loaded == [(str(models), dict(offline=True))]
    else:
        assert r.loaded == [
            (
                str(models / "whisper-v3-turbo"),
                dict(
                    device="cpu",
                    compute_type="int8",
                    cpu_threads=4,
                    num_workers=1,
                    local_files_only=True,
                ),
            )
        ]
    assert r.released == [1]
    ordered = list(lab.base.words.matrix(*fabricated(suite)))
    assert [k for k, _ in r.reads] == [*ordered, *reversed(ordered)]
    for _, opts in r.reads:
        assert opts["language"] == "es" and opts["beam_size"] == beam
        assert opts["temperature"] == 0 and not opts["condition_on_previous_text"]
        assert (
            not opts["vad_filter"]
            and opts["initial_prompt"] is None
            and "hotwords" not in opts
        )
    idx = json.loads(lab.store.locked(out / "index.json", receipt))
    assert idx["schema"] == lab.SCHEMA and idx["name"] == name
    assert idx["engine"]["decoder"]["backend"] == "int8_float32"
    assert idx["engine"]["decoder"]["beam"] == beam
    assert (
        not idx["production_authorized_by_report"]
        and not idx["functional_success_measured"]
    )
    assert idx["count"] == 5 and idx["order_sha256"] == sha(encode(ordered))
    costs = idx["summary"]
    assert costs["load_ns"] > 0 and costs["rss_kib"] > 0 and costs["divergent"] == 0
    for key in ("forward", "reverse"):
        assert costs[key]["states"] == dict(empty=1, ok=4)
        assert costs[key]["wall_ns"] > 0 and costs[key]["cpu_ns"] >= 0
    monkeypatch.setattr(lab, "_runtime", forbidden)
    monkeypatch.setattr(lab, "_imports", forbidden)
    assert (
        lab.main(
            [
                str(r.root),
                suite,
                "--geometry",
                call[2],
                "--name",
                name,
                "--verify",
                receipt,
            ]
        )
        == 0
    )
    assert capsys.readouterr().out.strip() == receipt
    with pytest.raises(Invalid, match="^ft92w_exists$"):
        lab.run(*call)


def test_keep_divergent_and_empty_separate(rig):
    rig.divergent = True
    rig.backend.compute_type = "int8"
    pin = lab.run(*args(rig))
    idx = json.loads(lab.store.locked(output(rig) / "index.json", pin))
    assert idx["summary"]["divergent"] == 1
    assert idx["summary"]["differences"] == dict(status=1, text=1, tokens=0)
    assert idx["files"]["forward.json"] != idx["files"]["reverse.json"]
    assert lab.run(*args(rig), pin) == pin


@pytest.mark.parametrize(
    "field",
    [
        "schema",
        "name",
        "source",
        "geometry",
        "weights",
        "packages",
        "precision",
        "threads",
        "beam",
        "device",
        "backend",
        "order",
        "rss",
        "clock",
        "empty",
        "digest",
        "extra",
        "raw",
    ],
)
def test_verification_rebuilds_all_fields_even_with_an_updated_index(
    rig, field, monkeypatch
):
    pin = lab.run(*args(rig))
    out = output(rig)
    idx = json.loads(lab.store.locked(out / "index.json", pin))
    if field in ("order", "rss", "clock", "empty"):
        body = json.loads(lab.store.locked(out / "passes.json"))
        if field == "order":
            body["passes"][1].reverse()
        elif field == "empty":
            body["passes"][0][0]["read"]["status"] = "ok"
        elif field == "rss":
            body["rss_kib"] = True
        else:
            body["passes"][0][0]["wall_ns"] = 0
        idx["files"]["passes.json"] = sha(encode(body))
        (out / "passes.json").write_bytes(encode(body))
    elif field in ("schema", "name", "source", "geometry"):
        idx[field] = "turbo"
    elif field in ("weights", "packages"):
        idx["engine"][field] = {}
    elif field == "digest":
        idx["files"]["forward.json"] = "0" * 64
    elif field == "extra":
        lab.store.publish(out / "other", b"unexpected")
    elif field == "raw":
        (out / "reverse.json").write_bytes(b"{}")
    else:
        idx["engine"]["decoder"][field] = {"threads": 2, "beam": 1}.get(field, "cuda")
    (out / "index.json").write_bytes(encode(idx))
    monkeypatch.setattr(lab, "_runtime", forbidden)
    monkeypatch.setattr(lab, "_imports", forbidden)
    with pytest.raises(Invalid):
        lab.run(*args(rig), sha(encode(idx)))


@pytest.mark.parametrize(
    "field",
    [
        "geometry",
        "reader",
        "preflight",
        "packages",
        "drift",
        "gpu",
        "precision",
        "language",
        "score",
        "call",
    ],
)
def test_failure_before_publication_never_turned_into_empty(rig, monkeypatch, field):
    call = args(rig)
    if field == "geometry":
        call = (*call[:2], "0" * 64, call[3])
    if field == "reader":
        call = (*call[:3], "turbo")
    if field == "preflight":
        monkeypatch.setenv("HF_HUB_OFFLINE", "0")
    if field == "packages":
        monkeypatch.setattr(lab.fa, "_packages", lambda: {})
    if field == "drift":
        monkeypatch.setattr(
            rig.backend, "unload_model", lambda: setattr(rig, "stamp", 2)
        )
    if field == "gpu":
        rig.backend.device = "cuda"
    if field == "precision":
        rig.backend.compute_type = "float16"
    if field == "language":
        rig.backend.is_multilingual = False
    if field == "score":
        rig.model.transcribe = lambda *a, **kw: (
            [
                Obj(
                    text="X",
                    compression_ratio=1.0,
                    avg_logprob=float("nan"),
                    no_speech_prob=0.0,
                )
            ],
            None,
        )
    if field == "call":

        def fail(*a, **kw):
            raise RuntimeError("private")

        rig.model.transcribe = fail
    with pytest.raises(Invalid) as err:
        lab.run(*call)
    assert "private" not in str(err.value)
    if field in ("geometry", "reader", "preflight", "packages"):
        assert not rig.loaded and not rig.reads
    elif field == "drift":
        assert len(rig.reads) == 10 and str(err.value) == "ft92w_drift"
    else:
        assert rig.released == [1] and str(err.value) == "ft92w_decode"
    assert not output(rig).exists()


@pytest.mark.parametrize("flag", lab.ENV)
def test_cpu_budget_and_offline_guards_precede_loading(rig, monkeypatch, flag):
    monkeypatch.delenv(flag)
    with pytest.raises(Invalid, match="^ft92w_environment$"):
        lab.run(*args(rig))
    assert not rig.checked and not rig.loaded and not rig.reads


def test_failure_on_last_call_is_opaque_and_discards_first_pass(rig, capsys):
    read = rig.model.transcribe

    def failing(x, **kw):
        if len(rig.reads) == 9:
            raise ValueError("unpublished decoder details")
        return read(x, **kw)

    rig.model.transcribe = failing
    root, suite, pin, name = args(rig)
    lab.sys.stderr = sys.stderr
    assert lab.main([str(root), suite, "--geometry", pin, "--name", name]) == 2
    captured = capsys.readouterr()
    assert captured.out == "" and "unpublished" not in captured.err
    assert captured.err.endswith("FT92-W invalid\n")
    assert len(rig.reads) == 9 and rig.released == [1] and not output(rig).exists()
