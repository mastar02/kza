"""OF10-P. Lengthen a fixed part of a synthetic utterance in the duration graph."""

from __future__ import annotations

import stat
import sys
from pathlib import Path

import numpy as np

import corpus
import experiment as exp
import followup_duration as timing
import followup_phones as ph
import followup_phones_signal as sig
from boundary_audit import read
from experiment import require
from fresh_bank import publish
from hybrid_run import encode, sha
from phase_repeat_inputs import parse

PLAN = "58052c47257e227a5e9e25879826782036fccc178f66d66a30b208a7f3ec6733"
ORIGINAL = "194ce65df06f347e1f80ec031f02cf2534e42183b44d25e3e31c99d227375135"
DURATION = "eec367149e94b6d2d27baab8db81b0fbeefebf489ec74485a37307880dec5d35"
ARMS = ("original", "verb", "lamp", "both")
COHORT = tuple((key, arm) for key in ph.of.KEYS for arm in ARMS)
PATTERN = r"of10-stretch-[a-z0-9-]{1,48}"


def _extra(phones, arm):
    """One frame per symbol and separator. No increment at BOS or EOS."""
    text = "".join(phones)
    words = text.split(" ")
    require(
        arm in ARMS
        and len(text) == len(phones)
        and len(words) >= 3
        and words[-1] in ("lˈus", "lˈuθ")
        and words[-2] == "la"
        and words[-3] in (timing.WORD, "pɾendˈe", "pɾˈɛndas"),
        "of10_symbols",
    )
    cutoff = len(text) - len(" la ") - len(words[-1])
    values = [0] * (2 * len(text) + 3)
    for end, target in ((cutoff, "verb"), (len(text), "lamp")):
        if arm in (target, "both"):
            last = 2 + 2 * end
            values[last - 8 : last] = [1] * 8
    return values


def _model(data, pin):
    import onnx
    import onnxruntime as ort

    require(sha(data) == pin, "of10_model")
    model = onnx.load_model_from_string(data)
    graph = model.graph
    output = timing._tap(graph)
    i = next(j for j, node in enumerate(graph.node) if output in node.output)
    unmodified, extra = "of10_rounded", "of10_extra"
    graph.node[i].output[0] = unmodified
    graph.node.insert(
        i + 1, onnx.helper.make_node("Add", [unmodified, extra], [output])
    )
    for name, container in ((extra, graph.input), (output, graph.output)):
        container.append(
            onnx.helper.make_tensor_value_info(
                name, onnx.TensorProto.FLOAT, [1, 1, None]
            )
        )
    options = ort.SessionOptions()
    options.log_severity_level = 3
    return ort.InferenceSession(
        model.SerializeToString(),
        sess_options=options,
        providers=["CPUExecutionProvider"],
    )


class _Alter:
    """Do not pass the text, timings or target word to a recognizer."""

    def __init__(self, session, chunk, base, arm):
        self.session, self.chunk, self.base = session, chunk, base
        self.delta = _extra(chunk["phonemes"], arm)

    def run(self, *args, **kwargs):
        feed = args[1] if len(args) > 1 else kwargs["input_feed"]
        require(
            feed["input"].tolist() == [self.chunk["effective_ids"]]
            and len(self.delta) == len(self.base) == feed["input"].shape[1],
            "of10_input",
        )
        added = np.array([[self.delta]], dtype=np.float32)
        measured, actual = self.session.run(None, dict(feed, of10_extra=added))
        expected = np.array([[self.base]], dtype=np.float32) + added
        require(
            np.array_equal(actual, expected)
            and measured.size == timing.STEP * int(expected.sum()),
            "of10_schedule",
        )
        return [measured]


def _render(session, config, recipe, part, base, text, arm):
    from piper_tts import PiperVoice, SynthesisConfig

    require(
        len(part["chunks"]) == len(base) == 1 and config.sample_rate == 22050,
        "of10_chunk",
    )
    probe = sig._Probe(_Alter(session, part["chunks"][0], base[0], arm))
    model = PiperVoice(session=probe, config=config)
    options = SynthesisConfig(
        speaker_id=recipe[1], length_scale=recipe[2], noise_scale=0, noise_w_scale=0
    )
    pcm, meta = sig.render(model, probe, options, text)
    require(len(meta["chunks"]) == 1, "of10_chunk")
    a, b = part["chunks"][0], meta["chunks"][0]
    require(
        all(
            a[k] == b[k]
            for k in a
            if k not in ("graph_samples", "samples", "active", "pcm")
        )
        and (arm != "original" or meta == part),
        "of10_input_drift",
    )
    return pcm


def _synthesize(inputs):
    from piper_tts import PiperConfig
    from importlib.metadata import version

    cases, paths, reference, durations = inputs
    require(
        ph._runtime() == reference["receipt"]["runtime"]
        and version("onnx") == durations["onnx"],
        "of10_runtime",
    )
    waves, lengths = {}, {}
    for v, recipe in enumerate(corpus.VOICES["tune"]):
        name = recipe[0] + ".onnx"
        config_name = name + ".json"
        config_data = read(paths[config_name], ph.LIMIT)
        require(sha(config_data) == reference["voices"][config_name], "of10_config")
        config = PiperConfig.from_dict(parse(config_data))
        session = _model(read(paths[name], 512 << 20), reference["voices"][name])
        parts = reference["receipt"]["observed"][str(v)]["parts"]
        for key, case in cases.items():
            if ph._identity(key)[0] != v:
                continue
            text = case["text"]
            base = durations["voices"][v]["durations"][str(sorted(parts).index(text))]
            signals = {
                arm: _render(session, config, recipe, parts[text], base, text, arm)
                for arm in ARMS
            }
            rendered, detail = sig.paired_mix(signals, case)
            require(not any(detail["clipped"].values()), "of10_clipped")
            for arm, sound in signals.items():
                waves[key + "-" + arm] = rendered[arm]
                lengths[key + "-" + arm] = len(sound)
        del session
    return waves, lengths


def _inputs(root):
    _, original = ph.load_verified(root, root / "of8-phones-rc43of8p1", ORIGINAL)
    raw = read(root / "of9-duration-rc43of9a3" / "report.json", ph.LIMIT)
    require(sha(raw) == DURATION, "of10_clock")
    durations = parse(raw)
    require(
        durations["phones"] == ORIGINAL
        and durations["synthetic_only"] is True
        and corpus.digest(exp.LAB / "FOLLOWUP_STRETCH.md") == PLAN,
        "of10_plan",
    )
    cases, paths, _, _ = ph._inputs(root)
    return cases, paths, original, durations


def _report(cases, waves, lengths):
    rows = []
    for key, arm in COHORT:
        case = cases[key]
        voice, item = ph._identity(key)
        name = key + "-" + arm
        n = lengths[name]
        require(type(n) is int and 0 < n <= 7 * corpus.HZ, "of10_length")
        onset = case["onset"]
        end = onset + n
        row = dict(
            id=name,
            source=key,
            condition=arm,
            item=item,
            voice=voice,
            text=case["text"],
            applicable=True,
            samples=sig.count(end),
            onset=onset,
            end=end,
            sha256=sha(waves[name]),
        )
        pcm = ph.of.ep.pcm(waves[name], row)
        if arm == "original":
            require(
                row["sha256"] == case["sha256"] and end == case["end"], "of10_reference"
            )
            original = pcm
        tail = max(end, case["end"])
        stop = min(len(original), len(pcm))
        require(
            0 < onset < tail < stop
            and (arm == "original" or end > case["end"])
            and np.array_equal(pcm[:onset], original[:onset])
            and np.array_equal(pcm[tail:stop], original[tail:stop]),
            "of10_noise",
        )
        rows.append(row)
    require(
        len(set(waves)) == len(rows) == 48
        and set(lengths) == set(waves)
        and len({r["sha256"] for r in rows}) == 48,
        "of10_size",
    )
    table = b"".join(map(encode, rows))
    report = dict(
        schema="nexa-of10-stretch-v1",
        synthetic_only=True,
        production_authorized_by_report=False,
        manifest=sha(table),
        phones=ORIGINAL,
        duration=DURATION,
        plan=PLAN,
        source=exp.source(),
        lengths=lengths,
    )
    return rows, table, report


def _files(folder):
    bank = folder / "bank"
    dirs = [ph.of.ks.ks._directory(d) for d in (folder, bank)]
    ids = [key + "-" + arm for key, arm in COHORT]
    require(
        {f.name for f in folder.iterdir()} == {"report.json", "bank"}
        and {f.name for f in bank.iterdir()}
        == {"manifest.jsonl", *(i + ".wav" for i in ids)},
        "of10_inventory",
    )

    def get(f):
        require(stat.S_IMODE(f.lstat().st_mode) == 0o600, "of10_permissions")
        return read(f, ph.LIMIT)

    files = (
        {i: get(bank / (i + ".wav")) for i in ids},
        get(bank / "manifest.jsonl"),
        get(folder / "report.json"),
    )
    require(
        dirs == [ph.of.ks.ks._directory(d) for d in (folder, bank)], "of10_directory"
    )
    return files


def _run(root, folder, seal, *, generate):
    with ph.of.ks._destination(root, folder, seal, PATTERN):
        source = exp.source()
        if seal is not None:
            files = _files(folder)
            require(sha(files[2]) == seal, "of10_seal")
        inputs = _inputs(root)
        if generate:
            waves, lengths = _synthesize(inputs)
        else:
            require(seal is not None, "of10_verify")
            waves, lengths = files[0], parse(files[2])["lengths"]
        rows, table, report = _report(inputs[0], waves, lengths)
        raw = encode(report)
        require(_inputs(root) == inputs and source == report["source"], "of10_drift")
        if seal is None:
            folder.mkdir(mode=0o700)
            bank = folder / "bank"
            bank.mkdir(mode=0o700)
            for name, wav in waves.items():
                publish(bank / (name + ".wav"), wav)
            publish(bank / "manifest.jsonl", table)
            publish(folder / "report.json", raw)
        else:
            require(files == (waves, table, raw), "of10_replica")
        require(_files(folder) == (waves, table, raw), "of10_outputs")
        return rows, report


def load_verified(root: Path, folder: Path, pin: str):
    """Authenticate the entire bank without running or importing ONNX."""
    require(ph._hash(pin), "of10_pin")
    return _run(root, folder, pin, generate=False)


def main(argv=None):
    p = exp.Parser(description=__doc__, allow_abbrev=False)
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--verify", metavar="SHA256")
    args = p.parse_args(argv)
    try:
        _, report = _run(args.root, args.out, args.verify, generate=True)
        print(sha(encode(report)))
        return 0
    except exp.Invalid as exc:
        print(
            "OF10-P rejected",
            str(exc) if str(exc).startswith("of10_") else "input",
            file=sys.stderr,
        )
    except Exception as exc:
        print("OF10-P rejected", type(exc).__name__, file=sys.stderr)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
