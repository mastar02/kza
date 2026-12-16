"""Q17-T. In-memory signals and fake CPU components. No model or bank access."""

import sys
from contextlib import nullcontext
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

import q17_cpu as cpu
import q17_tape as tape
from experiment import Invalid
from hybrid_run import encode, sha

EOS = 151643
SECRET = "private-synthetic-canary"


def signal(*values):
    return np.frombuffer(np.array(values, dtype="<f4").tobytes(), dtype="<f4")


def decode(ids, *, skip_special_tokens):
    assert skip_special_tokens is True
    return "".join(str(i) for i in ids if i not in (EOS, 151645))


@pytest.fixture
def lab(tmp_path, monkeypatch):
    root = tmp_path.resolve()
    # Equal bytes at distinct indices must survive both passes independently.
    pcm = signal(0.25, -0.125), signal(0.5), signal(0.25, -0.125)
    keys = tuple(map(sha, pcm))
    data = tape.bank.Inputs(pcm, keys, ({"label": SECRET},), {"signals": 3})
    decoder = SimpleNamespace(tokenizer=range(151646), decode=decode)
    reader = Mock(
        processor=decoder,
        side_effect=[
            ([1, EOS], "1"),
            RuntimeError(SECRET),
            ([151645], ""),
            ([3] * 64, "3" * 64),
            ([4, EOS], "4"),
            ([1, EOS], "1"),
        ],
    )
    monkeypatch.setattr(tape, "source", Mock(return_value={"git": "test"}))
    monkeypatch.setattr(tape, "inventory", Mock(return_value=data))
    monkeypatch.setattr(cpu, "contract", Mock(return_value={"device": "cpu"}))
    monkeypatch.setattr(cpu, "Reader", Mock(return_value=reader))
    monkeypatch.setattr(cpu, "processor", Mock(return_value=decoder))
    ticks = iter(range(100, 107))
    monkeypatch.setattr(
        tape, "elapsed", lambda _: dict(wall_ns=2, cpu_ns=1, peak_rss_kib=next(ticks))
    )
    return root, root / SECRET, root / "q17-readings-test.json"


def test_complete_schedule_no_retry_blank_and_capped_preserved(lab, capsys):
    _, model, out = lab
    pin, obj, data = tape.run(*lab)
    assert capsys.readouterr() == ("", "forward 3 3\nreverse 3 3\n")
    assert out.read_bytes() == encode(obj)
    assert pin == sha(out.read_bytes()) and SECRET.encode() not in out.read_bytes()
    assert out.stat().st_mode & 0o777 == 0o600 and out.stat().st_nlink == 1
    assert obj["load"]["peak_rss_kib"] == 100
    assert obj["synthetic_only"] is True
    assert obj["production_authorized_by_report"] is False
    rows = obj["records"]
    assert [(r["order"], r["position"], r["index"]) for r in rows] == [
        ("forward", 0, 0),
        ("forward", 1, 1),
        ("forward", 2, 2),
        ("reverse", 0, 2),
        ("reverse", 1, 1),
        ("reverse", 2, 0),
    ]
    assert [r["status"] for r in rows] == ["ok", "error", "ok", "ok", "ok", "ok"]
    assert [r["text"] for r in rows] == ["1", "", "", "3" * 64, "4", "1"]
    assert rows[1]["tokens"] == [] and rows[2]["tokens"] == [151645]
    cpu.processor.assert_not_called()
    assert tape.main([*map(str, lab), "--verify", pin]) == 0
    assert capsys.readouterr() == (pin + "\n", "")
    assert out.read_bytes() == encode(obj)
    cpu.processor.assert_called_once_with(model)
    cpu.Reader.assert_called_once_with(model)
    calls = cpu.Reader.return_value.call_args_list
    assert [id(c.args[0]) for c in calls] == list(map(id, data.pcm + data.pcm[::-1]))
    assert all(len(c.args) == 1 and not c.kwargs for c in calls)


@pytest.mark.parametrize(
    "change, reason",
    [
        ({"index": False}, "q17_schedule"),
        ({"position": 1}, "q17_schedule"),
        ({"order": "forward"}, "q17_schedule"),
        ({"signal": "0" * 64}, "q17_schedule"),
        ({"samples": 1}, "q17_schedule"),
        ({"pcm": []}, "q17_schedule"),
        ({"peak_rss_kib": 104}, "q17_timing"),
        ({"cpu_ns": True}, "q17_timing"),
        ({"wall_ns": 0}, "q17_timing"),
        ({"status": "error"}, "q17_error"),
        ({"status": "error", "tokens": []}, "q17_error"),
        ({"status": "error", "text": ""}, "q17_error"),
        ({"tokens": [], "text": ""}, "q17_tokens"),
        ({"tokens": None}, "q17_text"),
        ({"text": None}, "q17_text"),
        ({"text": "á" * 4097}, "q17_text"),
        ({"status": "skipped"}, "q17_tokens"),
        ({"text": "2"}, "q17_tokens"),
        ({"tokens": [1]}, "q17_tokens"),
        ({"tokens": [1, EOS, EOS]}, "q17_tokens"),
        ({"tokens": [True, EOS], "text": "True"}, "q17_tokens"),
        ({"tokens": [-1, EOS], "text": "-1"}, "q17_tokens"),
        ({"tokens": [1.0, EOS], "text": "1.0"}, "q17_tokens"),
        ({"tokens": [151646, EOS], "text": "151646"}, "q17_tokens"),
        ({"tokens": [1] * 65, "text": "1" * 65}, "q17_tokens"),
    ],
)
def test_reverse_row_is_checked_even_with_recomputed_pin(lab, change, reason):
    _, obj, _ = tape.run(*lab)
    obj["records"][-1].update(change)
    raw = encode(obj)
    lab[-1].write_bytes(raw)
    with pytest.raises(Invalid, match=reason):
        tape.run(*lab, verify=sha(raw))


@pytest.mark.parametrize(
    "fault",
    [
        "remove",
        "duplicate",
        "replace",
        "no_status",
        "wire",
        "source",
        "config",
        "inputs",
    ],
)
def test_no_omissions_replacements_or_context_changes(lab, fault):
    _, obj, _ = tape.run(*lab)
    rows = obj["records"]
    reason = "q17_context"
    if fault == "remove":
        rows.pop()
        reason = "q17_count"
    elif fault == "duplicate":
        rows.append(rows[-1])
        reason = "q17_count"
    elif fault == "replace":
        # Same PCM and index at the turn, different position and pass.
        rows[3] = rows[2]
        reason = "q17_schedule"
    elif fault == "no_status":
        # A failed read with no tokens or text still needs its explicit status.
        del rows[1]["status"]
        reason = "q17_schedule"
    elif fault in ("source", "config", "inputs"):
        obj[fault] = {}
    raw = encode(obj) + (b" " if fault == "wire" else b"")
    lab[-1].write_bytes(raw)
    with pytest.raises(Invalid, match=reason):
        tape.run(*lab, verify=sha(raw))


@pytest.mark.parametrize(
    "key,value",
    [
        ("production_authorized_by_report", True),
        ("production_authorized_by_report", 0),
        ("synthetic_only", False),
        ("synthetic_only", 1),
    ],
)
def test_resealed_tape_requires_exact_synthetic_only_booleans(lab, key, value):
    _, obj, _ = tape.run(*lab)
    raw = encode(obj | {key: value})
    lab[-1].write_bytes(raw)
    with pytest.raises(Invalid, match="q17_context"):
        tape.run(*lab, verify=sha(raw))


@pytest.mark.parametrize("fail", [False, True])
def test_pcm_verified_before_and_after_even_on_reader_failure(fail, capsys):
    pcm = signal(0.25).copy()
    data = tape.bank.Inputs((pcm,), (sha(pcm),), (), {})

    def mutate(array):
        array[0] = 0
        if fail:
            raise ValueError(SECRET)
        return [EOS], ""

    reader = Mock(side_effect=mutate)
    with pytest.raises(Invalid, match=r"\Aq17_changed\Z"):
        tape.collect(data, reader)
    with pytest.raises(Invalid, match=r"\Aq17_signal\Z"):
        tape.collect(data, reader)
    assert reader.call_count == 1
    assert capsys.readouterr() == ("", "")


def test_inventory_count_and_digest_are_both_required(monkeypatch):
    meta = {"signals": 881}
    data = tape.bank.Inputs((signal(0),) * 881, (), (), meta)
    monkeypatch.setattr(tape, "INVENTORY", sha(encode(meta)))
    monkeypatch.setattr(tape.bank, "load", Mock(return_value=data))
    assert tape.inventory(None) is data
    for bad in [replace(data, pcm=data.pcm[:-1]), replace(data, meta={})]:
        tape.bank.load.return_value = bad
        with pytest.raises(Invalid, match="q17_inventory"):
            tape.inventory(None)


@pytest.mark.parametrize("fault", ["source", "config", "inputs", "decode"])
def test_no_publication_before_final_checks(lab, fault):
    reason = "q17_drift"
    if fault == "source":
        tape.source.side_effect = [{"git": "old"}, {"git": "new"}]
    elif fault == "config":
        cpu.contract.side_effect = [{"device": "cpu"}, {"device": "other"}]
    elif fault == "inputs":
        data = tape.inventory.return_value
        tape.inventory.side_effect = [data, replace(data, meta={})]
        reason = "q17_changed"
    else:
        cpu.Reader.return_value.processor.decode = Mock(return_value="mismatch")
        reason = "q17_tokens"
    with pytest.raises(Invalid) as exc:
        tape.run(*lab)
    assert str(exc.value) == reason
    assert not lab[-1].exists()


def test_no_clobber_on_late_collision_and_no_read_on_bad_pin(lab, monkeypatch):
    publish = tape.publish

    def arrive(path, raw):
        publish(path, b"other")
        publish(path, raw)

    monkeypatch.setattr(tape, "publish", arrive)
    with pytest.raises(FileExistsError):
        tape.run(*lab)
    with pytest.raises(Invalid, match="q17_existing"):
        tape.run(*lab)
    with pytest.raises(Invalid, match="q17_pin"):
        tape.run(*lab, verify="0" * 64)
    lab[-1].chmod(0o644)
    with pytest.raises(Invalid, match="q17_private"):
        tape.run(*lab, verify=sha(b"other"))
    cpu.Reader.assert_called_once()
    cpu.processor.assert_not_called()
    assert list(lab[0].iterdir()) == [lab[-1]] and lab[-1].read_bytes() == b"other"


def test_dangling_marker_or_output_alias_fails_before_loading(lab):
    root, _, out = lab
    out.symlink_to(root / "missing")
    with pytest.raises(Invalid, match="q17_location"):
        tape.run(*lab)
    assert out.is_symlink() and not out.exists()
    out.unlink()
    (root / ".git").symlink_to(root / "missing")
    with pytest.raises(Invalid, match="q17_location"):
        tape.run(*lab)
    cpu.Reader.assert_not_called()
    tape.inventory.assert_not_called()


@pytest.mark.parametrize(
    "failure, reason",
    [
        (ValueError(SECRET), "q17_failed"),
        (Invalid(SECRET), "q17_failed"),
        (Invalid("q17_load: " + SECRET), "q17_failed"),
        (Invalid("q17_changed\n" + SECRET), "q17_failed"),
        (RuntimeError("q17_tokens"), "q17_failed"),
        (Invalid("q17_tokens"), "q17_tokens"),
    ],
)
def test_cli_redacts_everything_but_public_invalid_codes(lab, failure, reason, capsys):
    cpu.Reader.side_effect = failure
    args = list(map(str, lab))
    assert tape.main(args) == 1
    assert capsys.readouterr() == ("", reason + "\n")
    assert not lab[-1].exists()


def test_unknown_cli_option_never_repeats_its_value(lab, capsys):
    with pytest.raises(SystemExit) as exc:
        tape.main([*map(str, lab), "--" + SECRET])
    out, err = capsys.readouterr()
    assert exc.value.code == 2 and out == "" and SECRET not in err
    cpu.Reader.assert_not_called()
    assert not lab[-1].exists()


def test_offline_cpu_contract_requires_exact_files_and_environment(
    tmp_path, monkeypatch
):
    model = tmp_path.resolve() / "stub"
    model.mkdir()
    for name in cpu.FILES:
        (model / name).write_bytes(name.encode())
    lines = sorted(f"{sha(name.encode())}  {name}\n" for name in cpu.FILES)
    monkeypatch.setattr(cpu, "WEIGHTS", sha("".join(lines).encode()))
    monkeypatch.setattr(cpu, "sys", SimpleNamespace(platform="linux"))
    monkeypatch.setattr(
        cpu,
        "platform",
        SimpleNamespace(machine=lambda: "x86_64", python_version=lambda: "3.13.18"),
    )
    packages = cpu.PACKAGES.copy()
    monkeypatch.setattr(cpu, "importlib", Mock(metadata=Mock(version=packages.get)))
    for key, value in cpu.ENV.items():
        monkeypatch.setenv(key, value)
    config = cpu.contract(model)
    assert config["device"] == "cpu" and config["offline"] is True
    assert config["prompt"] is None and config["batch"] == 1
    for key, value in [("CUDA_VISIBLE_DEVICES", "0"), ("HF_HUB_OFFLINE", "0")]:
        with monkeypatch.context() as change:
            change.setenv(key, value)
            with pytest.raises(Invalid, match="q17_environment"):
                cpu.contract(model)
    with monkeypatch.context() as change:
        change.setitem(packages, "torch", "other")
        with pytest.raises(Invalid, match="q17_environment"):
            cpu.contract(model)
    (model / "tokenizer.json").write_bytes(b"changed")
    with pytest.raises(Invalid, match="q17_weights"):
        cpu.contract(model)
    (model / "extra").touch()
    with pytest.raises(Invalid, match="q17_files"):
        cpu.contract(model)


def test_reader_cpu_only_fresh_anonymous_audio_and_exact_prefix(monkeypatch, capsys):
    # Invoke the real Reader, replacing even the imports of the heavyweight modules.
    torch, transformers, model, processor = Mock(), Mock(), Mock(), Mock()
    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setitem(sys.modules, "transformers", transformers)
    torch.get_num_threads.return_value = 4
    torch.get_num_interop_threads.return_value = 1
    torch.cuda.is_available.return_value = True
    with pytest.raises(Invalid, match="q17_device"):
        cpu.Reader("stub")
    torch.cuda.is_available.return_value = False
    torch.inference_mode.side_effect = nullcontext
    torch.equal = np.array_equal
    torch.bfloat16 = "bf16"
    load = transformers.Qwen3ASRForConditionalGeneration.from_pretrained
    load.assert_not_called()
    local = transformers.Qwen3ASRProcessor.from_pretrained
    local.return_value = processor
    model.training = False
    model.device.type = "cpu"
    model.dtype = "bf16"
    model.config._attn_implementation = "sdpa"
    model.num_parameters.return_value = 2038052480
    model.generation_config.eos_token_id = (EOS, 151645)
    info = dict(error_msgs=[], missing_keys=[], mismatched_keys=[], unexpected_keys=[])
    load.return_value = model, info
    reader = cpu.Reader("stub")
    local.assert_called_once_with(
        "stub", local_files_only=True, trust_remote_code=False
    )
    load.assert_called_once_with(
        "stub",
        local_files_only=True,
        trust_remote_code=False,
        use_safetensors=True,
        dtype="bf16",
        output_loading_info=True,
    )
    prefix = np.array([[12, 34]])
    features = processor.apply_transcription_request.return_value
    features.to.return_value = {"input_ids": prefix}
    processor.decode.side_effect = decode
    model.generate.side_effect = [
        np.array([[12, 34, 7, EOS]]),
        np.array([[12, 33, 7, EOS]]),
    ]
    pcm = signal(0.25)
    assert reader(pcm) == ([7, EOS], "7")
    features.to.assert_called_once_with(device="cpu", dtype="bf16")
    model.generate.assert_called_once_with(
        input_ids=prefix, num_beams=1, do_sample=False, max_new_tokens=64
    )
    with pytest.raises(Invalid, match="q17_prefix"):
        reader(pcm)
    requests = processor.apply_transcription_request.call_args_list
    assert len(requests) == 2
    for request in requests:
        audio = request.kwargs["audio"]
        assert np.array_equal(audio, pcm) and not np.shares_memory(audio, pcm)
        assert not request.args and request.kwargs == dict(
            audio=audio, language="Spanish", prompt=None, return_tensors="pt"
        )
    assert requests[0].kwargs["audio"] is not requests[1].kwargs["audio"]
    for bad in [
        pcm.copy(),
        signal(0.25, np.nan),
        signal(0.25, np.inf),
        signal(-np.inf, 0.25),
        pcm.reshape(1, 1),
        pcm.view("<i2"),
        pcm.view(">f4"),
        signal(0.25, 0.125).view("<f8"),
    ]:
        with pytest.raises(Invalid, match="q17_pcm"):
            reader(bad)
    assert processor.apply_transcription_request.call_count == 2
    for issues in info.values():
        issues.append(SECRET)
        with pytest.raises(Invalid, match=r"\Aq17_load\Z"):
            cpu.Reader("stub")
        issues.clear()
    assert capsys.readouterr() == ("", "")
