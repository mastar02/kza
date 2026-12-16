"""OF6 checks. Synthetic integer samples, native metadata and CPU-only ASR doubles."""

from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pytest

import corpus
import followup_audio as of
import followup_brain as bridge
from experiment import Invalid
from fresh_bank import to_wave
from hybrid_run import encode, sha

F = corpus.FRAME
GIT = "3" * 40


def _signal():
    pcm = np.repeat(np.arange(104, dtype=np.int16), F)
    pcm[30 * F + 640 : 38 * F - 480] = -1024
    return pcm.astype("<i2")


def _bits(value):
    return int(np.float32(value).view(np.uint32))


def _row(case, pcm, gap, paced):
    a, b = case["onset"], case["end"]
    origin = a - gap * 16
    start = max(a - 4 * F, origin)
    view = pcm[start:b]
    return dict(
        schema="nexa.of6.v1",
        id=case["id"],
        sha256=case["sha256"],
        paced=paced,
        gap_ms=gap,
        origin=origin,
        frames=(len(pcm) - origin) // F,
        vad_sha256=sha(pcm[origin:]),
        first_vad=gap // 80,
        worst_lag_us=300 if paced else None,
        clip=dict(
            start=start,
            end=b,
            pcm=sha(view),
            kind=3,
            room="living",
            epoch=0,
            parent_match=True,
            score=0.0,
            solo=False,
            ambiguous_source=False,
            continues_segment=False,
            leading_speech_cut=False,
            rms_bits=_bits(np.sqrt((view.astype(np.float64) ** 2).mean())),
            speech_ratio_bits=_bits(0.5),
            tail="quiet",
            received_ms=gap + 1280,
            captured_ms=gap + 80,
            resolved_ms=gap + 3200,
            monotonic_resolved_ms=gap + 3200,
            bound_ms=gap - 400,
        ),
    )


@pytest.fixture(scope="module")
def bank():
    # Use the complete tune labeling grid and a separate, substituted test
    # digest. Only the twelve selected waves need the 66-frame post-roll.
    with TemporaryDirectory() as d:
        root = Path(d).resolve()
        folder = root / "tune"
        folder.mkdir(mode=0o700)
        manifest, native = [], []
        for v, (name, speaker, speed) in enumerate(corpus.VOICES["tune"]):
            for item, (text, expected) in enumerate(corpus.phrases("tune")):
                for profile in (0, 1):
                    key = f"tune-{v}-{item:03}-{profile}"
                    selected = key in of.KEYS
                    raw = _signal() if selected else np.zeros(9 * F, dtype="<i2")
                    raw[0] = len(manifest)
                    wav = to_wave(raw.tobytes())
                    case = dict(
                        id=key,
                        schema="nexa-synthetic-v1",
                        split="tune",
                        room="escritorio",
                        text=text,
                        expected=expected,
                        request=expected != "none",
                        action=expected in corpus.EFFECTS,
                        named=text.startswith("Nexa, "),
                        voice=name,
                        speaker=speaker,
                        length_scale=speed,
                        voice_sha256=corpus.VOICE_HASHES[name],
                        profile=("near", "far")[profile],
                        samples=len(raw),
                        sha256=sha(wav),
                        onset=30 * F if selected else 4 * F,
                        end=38 * F if selected else 5 * F,
                    )
                    manifest.append(case)
                    (folder / (key + ".wav")).write_bytes(wav)
                    if selected:
                        pcm = raw.astype("<f4") / np.float32(32768)
                        native.extend(
                            _row(case, pcm, gap, paced)
                            for paced, gap in of.TRIALS.values()
                        )
        data = b"".join(map(encode, manifest))
        (folder / "manifest.jsonl").write_bytes(data)
        yield (
            root,
            sha(data),
            {c["id"]: c for c in manifest if c["id"] in of.KEYS},
            native,
        )


def _settings(monkeypatch, pin):
    # No access to GPU, neural weights, real recordings or machine telemetry.
    monkeypatch.setitem(of.ep.BANKS, "tune", pin)
    monkeypatch.setattr(
        of.exp, "version", lambda argv: "" if argv[1] == "status" else GIT
    )
    br = of.ep.br
    monkeypatch.setattr(br.si, "weights", lambda root: {"dummy": 1})
    monkeypatch.setattr(br.fa, "_environment", lambda: None)
    monkeypatch.setattr(br.fa, "_packages", lambda: {"dummy": 1})
    monkeypatch.setattr(
        br.fa,
        "_model",
        lambda _: (1, dict(before=[4400, 42, 15], ready=[1800, 49, 15], load_ms=2.0)),
    )
    monkeypatch.setattr(br.fa, "_worker", lambda: 2)
    monkeypatch.setattr(br.fa, "_sample", lambda: [1700, 55, 27])
    monkeypatch.setattr(br.recognize, "gpu_mib", lambda: 700)
    calls = []

    def infer(model, worker, view, cell):
        assert model == 1 and worker == 2 and cell == "000"
        assert view.dtype == np.float32
        if len(calls) % 2:
            assert np.all(view[: 4 * F] == 0)
            np.testing.assert_array_equal(view[4 * F :], calls[-1])
        calls.append(view.copy())
        score = dict(
            text="Nexa, apagá la luz",
            avg_logprob=-0.3,
            compression_ratio=1.1,
            no_speech_prob=0.05,
        )
        return score, dict(worker_ms=1, wall_ms=2.0, cpu_ms=0.1)

    monkeypatch.setattr(br.fa, "_invoke", infer)
    return calls


def test_cli_complete_and_offline_verification(bank, monkeypatch, capsys):
    root, pin, _, rows = bank
    calls = _settings(monkeypatch, pin)
    src = root / "of6-native-a.jsonl"
    frozen = b"".join(map(encode, rows))
    src.write_bytes(frozen)
    out = root / "of6-reads-a"
    capture = (str(src), GIT, sha(frozen))
    argv = [str(root), str(out), "--capture", *capture]
    assert of.main(argv) == 0
    seal = capsys.readouterr().out.strip()
    assert seal == sha((out / "report.json").read_bytes())
    assert len(calls) == 12 * 3 * 2
    for target in ("_model", "_invoke", "_environment", "_sample"):
        monkeypatch.setattr(
            of.ep.br.fa, target, lambda *_: pytest.fail("unexpected inference")
        )
    assert of.main([*argv, "--verify", seal]) == 0
    cases, events, columns, report = of.load_verified(root, out, capture, seal)
    assert (
        len(cases) == 12 and report["deliveries"] == 84 and report["unique_pairs"] == 36
    )
    assert events["reference"][0]["energy"] == [30 * F + 640, 38 * F - 480]
    assert len(report["assessment"]["slots"]) == 72
    for group, n in [("explore", 8), ("validation", 4)]:
        info = report["assessment"]["groups"][group]
        assert info["fast160"]["strict_bound"] == 0 and info["paced560"]["both"] == n
        assert info["paced1120"]["reads"][1]["added_name"] == n // 4
        assert info["paced160"]["reads"][0]["missing_no"] == n // 4
    first = of.parse(columns["paced160"].splitlines()[0])
    assert first["kind"] == 3 and first["solo"] is False
    dest = root / "of6-brain-a.jsonl"
    bridge_args = [str(root), str(out), str(dest), "--capture", *capture, "--verify"]
    capsys.readouterr()
    assert bridge.main([*bridge_args, "0" * 64]) == 2
    assert not dest.exists()
    capsys.readouterr()
    assert bridge.main([*bridge_args, seal]) == 0
    assert capsys.readouterr().out.strip() == sha(dest.read_bytes())
    cells = [of.parse(line) for line in dest.read_bytes().splitlines()]
    assert len(cells) == 72
    assert {(t["id"], t["arm"]) for t in cells} == {
        (key, arm) for key in of.KEYS for arm in of.TRIALS
    }
    assert cells[0]["item"] == "named_on" and cells[-1]["item"] == "negated"
    assert cells[0]["clip"] == events["fast160"][0]["clip"]
    assert cells[0]["reads"] == of.parse(columns["fast160"].splitlines()[0])["reads"]
    assert bridge.main([*bridge_args, seal]) == 2
    dropped = deepcopy(events)
    dropped["fast160"][0]["clip"] = None
    with pytest.raises(Invalid, match="of6b_missing_native"):
        bridge.matrix(cases, dropped, columns, report)
    assert of.parse(columns["reference"].splitlines()[0])["kind"] == 0
    assert of.main(argv) == 2
    assert of.main([*argv, "--verify", "0" * 64]) == 2
    assert of.main([*argv, "--verify", ""]) == 2
    src.write_bytes(frozen + b"\n")
    with pytest.raises(Invalid, match="of6_seal"):
        of.load_verified(root, out, capture, seal)
    src.write_bytes(frozen)
    (out / "extra").write_bytes(b"x")
    with pytest.raises(Invalid, match="of6_inventory"):
        of.load_verified(root, out, capture, seal)
    (out / "extra").unlink()
    (out / "paced160.jsonl").write_bytes(columns["reference"])
    with pytest.raises(Invalid):
        of.load_verified(root, out, capture, seal)


@pytest.mark.parametrize(
    "field,value",
    [
        ("kind", 1),
        ("kind", True),
        ("epoch", False),
        ("score", 0.1),
        ("solo", True),
        ("parent_match", False),
        ("room", "hall"),
        ("continues_segment", True),
        ("ambiguous_source", True),
        ("start", 27 * F),
        ("end", 38 * F - 1),
        ("pcm", "f" * 64),
        ("rms_bits", 99),
        ("speech_ratio_bits", 1),
        ("tail", "Quiet"),
        ("unknown", 0),
        ("captured_ms", 1800),
        ("bound_ms", 241),
        ("bound_ms", -20_001),
        ("monotonic_resolved_ms", 0),
        ("received_ms", -1),
        ("leading_speech_cut", 0),
    ],
)
def test_native_fault(bank, field, value):
    root, _, cases, native = bank
    damaged = deepcopy(native)
    damaged[0]["clip"][field] = value
    with pytest.raises(Invalid):
        of._events(root / "tune", cases, damaged)


@pytest.mark.parametrize(
    "field,value",
    [
        ("id", "tune-0-018-0"),
        ("sha256", "0" * 64),
        ("gap_ms", 560),
        ("frames", 1),
        ("first_vad", None),
        ("first_vad", 3),
        ("paced", False),
        ("vad_sha256", "0" * 64),
        ("worst_lag_us", 80000),
        ("origin", 0),
        ("extra", True),
    ],
)
def test_reject_different_clocks_or_positions(bank, field, value):
    root, _, cases, native = bank
    damaged = deepcopy(native)
    damaged[3][field] = value
    with pytest.raises(Invalid):
        of._events(root / "tune", cases, damaged)


def test_absence_and_negative_transport_are_measured(bank):
    root, _, cases, native = bank
    with pytest.raises(Invalid):
        of._events(root / "tune", cases, native[:-1])
    rows = deepcopy(native)
    rows[0]["clip"] = None
    rows[1]["clip"].update(bound_ms=None, tail="unknown")
    rows[2]["clip"].update(tail="continued")
    events = of._events(root / "tune", cases, rows)
    columns = {}
    for arm, values in events.items():
        columns[arm] = b"".join(
            encode(dict(id=e["id"], reads=[dict(text=cases[e["id"]]["text"])] * 2))
            for e in values
            if e["clips"]
        )
    report = of._summary(cases, events, columns)
    fast = report["groups"]["explore"]
    assert fast["paced160"]["delivery_difference"] == 1
    assert fast["fast160"]["missing"] == 1
    assert fast["fast160"]["reads"][0]["name_loss"] == 0
    assert fast["fast560"]["strict_bound"] == 7
    assert fast["fast1120"]["timely_quiet"] == 7
    assert report["slots"][0]["loss_samples"] is None
    assert report["slots"][0]["reads"] == []


def test_paired_metrics_reveal_compensating_changes():
    named = dict(text="Nexa, apagá la luz", named=True, request=True)
    yes, no = dict(text="¡Nexa, apaga la luz!"), dict(text="apagá la luz")
    loss = of._flags(named, yes, no)
    gain = of._flags(named, no, yes)
    assert loss["request_name_loss"] and not loss["verb_loss"]
    assert gain["request_name_gain"] and gain["exact_gain"]
    bare = dict(text="Apagá la luz", named=False, request=False)
    assert of._flags(bare, no, yes)["new_added_name"]
    with pytest.raises(Invalid, match="of6_request"):
        of._flags(dict(bare, request=True), no, yes)
    with pytest.raises(Invalid, match="of6_reference_verb"):
        of._check("hola", dict(text="Nexa, seguí"))
    neg = dict(text="Nexa, no prendas la luz", named=True, request=False)
    assert of._flags(neg, neg, yes)["no_loss"]


def test_onset_energy_and_tail_do_not_credit_recorded_padding():
    pcm = _signal().astype("<f4") / 32768
    a, b = 30 * F, 38 * F
    case = dict(onset=a, end=b)
    assert of._energy(pcm, case) == [a + 640, b - 480]
    clip = dict(start=a + 320, end=b - 160)
    assert of._loss(a, b, clip) == [320, 160]
    assert of._loss(a + 640, b - 480, clip) == [0, 0]
    clip = dict(start=a + 800, end=b - 640)
    assert of._loss(a + 640, b - 480, clip) == [160, 160]
    assert of._loss(a, b, dict(start=b, end=b + F)) == [b - a, 0]
    pcm.fill(0)
    pcm[a : a + 160] = 0.8
    assert of._energy(pcm, case) is None
