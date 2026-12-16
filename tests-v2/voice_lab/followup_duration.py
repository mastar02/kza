"""OF9-A. Check the duration path of the three pinned synthetic Piper voices."""

from pathlib import Path
import sys

import numpy as np

import corpus
import experiment as exp
import followup_phones as phones
import followup_phones_signal as sig
import followup_pronunciation as pron
from boundary_audit import read
from experiment import require
from fresh_bank import publish
from hybrid_run import encode, sha

PLAN = "bb29ad540444a29e2caa2d1e1009299ddb365f92893f44c2b9bad6c9a0afd475"
PROTOCOL = "210e3d83da1c9df8d55650eb7ca0a1b05f94bfa8"
STEP = 256
WORD = "ˌapaɣˈa"
PARTS = ("Nexa, apagá la luz", "apagá la luz", "Apagá la luz", "Nexa. apagá la luz")


def _tap(graph):
    """Return the only duration vector consumed directly by CumSum."""
    targets = {n.input[0] for n in graph.node if n.op_type == "CumSum"}
    matches = [
        n.output[0]
        for n in graph.node
        if n.op_type == "Ceil" and n.output[0] in targets
    ]
    require(len(matches) == 1 and len(graph.output) == 1, "of9_topology")
    return matches[0]


def _instrument(path, pin):
    import onnx
    import onnxruntime as ort

    data = read(path, 512 << 20)
    require(sha(data) == pin, "of9_model")
    model = onnx.load_model_from_string(data)
    name = _tap(model.graph)
    model.graph.output.append(
        onnx.helper.make_tensor_value_info(name, onnx.TensorProto.FLOAT, [1, 1, None])
    )
    options = ort.SessionOptions()
    # Match PiperVoice.load's ORT threading defaults. A different reduction
    # order changes float bits, even when durations and lengths are identical.
    options.log_severity_level = 3
    return ort.InferenceSession(
        model.SerializeToString(),
        sess_options=options,
        providers=["CPUExecutionProvider"],
    )


def _frames(raw, reference, measured, tokens):
    require(
        reference.dtype == measured.dtype == np.float32
        and reference.size == reference.shape[-1] > 0
        and reference.shape == measured.shape
        and reference.tobytes() == measured.tobytes(),
        "of9_changed_audio",
    )
    require(
        raw.dtype == np.float32
        and raw.shape == (1, 1, tokens)
        and np.isfinite(raw).all()
        and (raw >= 0).all()
        and (raw <= 30 * 48000 // STEP).all()
        and np.array_equal(raw, np.floor(raw)),
        "of9_duration",
    )
    counts = [int(n) for n in raw[0, 0]]
    require(sum(counts) * STEP == reference.size, "of9_extent")
    return counts


class _Pair:
    def __init__(self, original, extra):
        self.original = original
        self.extra = extra
        self.rows = []

    def run(self, *args, **kwargs):
        feed = args[1] if len(args) > 1 else kwargs["input_feed"]
        out = self.original.run(*args, **kwargs)
        measured, raw = self.extra.run(None, feed)
        self.rows.append(_frames(raw, out[0], measured, feed["input"].shape[1]))
        return out


def _span(chunks, durations, mapping):
    require(len(chunks) == len(durations) > 0, "of9_chunks")
    spans = []
    for ch, counts in zip(chunks, durations, strict=True):
        text = "".join(ch["phonemes"])
        require(len(text) == len(ch["phonemes"]), "of9_symbols")
        ids = []
        for symbol in "^" + text:
            require(len(mapping[symbol]) == 1, "of9_symbol_width")
            ids.extend(mapping[symbol] + mapping["_"])
        ids.extend(mapping["$"])
        require(
            ch["ids"] == ch["effective_ids"] == ids
            and len(ids) == len(counts) == 2 * len(text) + 3,
            "of9_alignment",
        )
        if WORD not in text:
            continue
        require(text.count(WORD) == 1, "of9_repeated")
        require(WORD in text.split(), "of9_word_boundary")
        first = 2 + 2 * text.index(WORD)
        symbol = counts[first : first + 2 * len(WORD) : 2]
        pairs = [
            counts[i] + counts[i + 1] for i in range(first, first + 2 * len(WORD), 2)
        ]
        require(sum(pairs) > 0, "of9_word")
        spans.append(
            dict(
                symbol=symbol,
                with_separator=pairs,
                center=sum(pairs[3:]),
                total=sum(pairs),
            )
        )
    return spans


def _voice(path, pin, recipe, baseline):
    from piper_tts import PiperVoice, SynthesisConfig

    loaded = PiperVoice.load(path)
    pair = _Pair(loaded.session, _instrument(path, pin))
    probe = sig._Probe(pair)
    model = PiperVoice(session=probe, config=loaded.config)
    cfg = SynthesisConfig(
        speaker_id=recipe[1], length_scale=recipe[2], noise_scale=0, noise_w_scale=0
    )
    require(
        loaded.session.get_providers() == ["CPUExecutionProvider"]
        and loaded.config.sample_rate == baseline["hz"],
        "of9_cpu",
    )
    counts, spans = {}, {}
    for index, (text, expected) in enumerate(sorted(baseline["parts"].items())):
        pair.rows = []
        _, meta = sig.render(model, probe, cfg, text)
        require(meta == expected, "of9_replay")
        found = _span(meta["chunks"], pair.rows, model.config.phoneme_id_map)
        require(len(found) == int(text in PARTS), "of9_presence")
        counts[str(index)] = pair.rows
        if found:
            spans[str(PARTS.index(text))] = {"durations_key": str(index), **found[0]}
    require(len(spans) == len(PARTS), "of9_forms")
    return dict(hz=baseline["hz"], durations=counts, spans=spans)


def _compare(left, right):
    result = {}
    for part, b in right["spans"].items():
        a = left["spans"][part]
        result[part] = dict(
            shorter=a["center"] * right["hz"] < b["center"] * left["hz"],
            smaller_share=a["center"] * b["total"] < b["center"] * a["total"],
        )
    return result


def _prediction(comparisons):
    # Exactly two forms were pre-registered for the two less intelligible
    # renders. The other capitalization and period remain descriptive.
    require(
        len(comparisons) == 2
        and all(set(c) == {"0", "1", "2", "3"} for c in comparisons),
        "of9_predictions",
    )
    return all(c[k]["shorter"] for c in comparisons for k in ("0", "1"))


def compute(root, folder, pin):
    from importlib.metadata import version

    source = exp.source()
    require(corpus.digest(exp.LAB / "FOLLOWUP_DURATION.md") == PLAN, "of9_plan")
    _, report = phones.load_verified(root, folder, pin)
    baseline = report["receipt"]
    _, paths, _, _ = phones._inputs(root)
    require(phones._runtime() == baseline["runtime"], "of9_runtime")
    voices = []
    for i, recipe in enumerate(corpus.VOICES["tune"]):
        name = recipe[0] + ".onnx"
        voices.append(
            _voice(
                paths[name],
                report["voices"][name],
                recipe,
                baseline["observed"][str(i)],
            )
        )
    require(
        phones.load_verified(root, folder, pin)[1] == report and exp.source() == source,
        "of9_drift",
    )
    require(len(voices) == 3, "of9_voices")
    comparisons = [_compare(voice, voices[2]) for voice in voices[:2]]
    return dict(
        schema="nexa-of9-duration-v1",
        synthetic_only=True,
        source=source,
        protocol=PROTOCOL,
        plan=PLAN,
        phones=pin,
        onnx=version("onnx"),
        voices=voices,
        vs_third=comparisons,
        original_and_lowercase_shorter_in_both=_prediction(comparisons),
    )


def run(args):
    folder, pin = args.phones
    root, out, seal = args.root, args.out, args.verify
    with phones.of.ks._destination(root, out, seal, r"of9-duration-[a-z0-9-]{1,48}"):
        f = out / "report.json"
        if seal is not None:
            require(sha(read(f, 1 << 20)) == seal, "of9_pin")
        data = encode(compute(root, Path(folder), pin))
        require(len(data) <= 1 << 20, "of9_size")
        if seal is None:
            out.mkdir(mode=0o700)
            publish(f, data)
        require(
            set(out.iterdir()) == {f}
            and read(f, 1 << 20) == data
            and seal in (None, sha(data)),
            "of9_output",
        )
        return sha(data)


def main(argv=None):
    args = pron.parser(__doc__).parse_args(argv)
    try:
        print(run(args))
        return 0
    except exp.Invalid as e:
        print(
            "OF9-A rejected",
            str(e) if str(e).startswith("of9_") else "input",
            file=sys.stderr,
        )
    except Exception as e:
        print("OF9-A rejected", type(e).__name__, file=sys.stderr)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
