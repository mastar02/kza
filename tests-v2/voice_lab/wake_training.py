"""Experimental wake head trained on synthetic speech only. No release writes."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
from pathlib import Path

from corpus import FRAME, HZ, VOICES, digest, render

# Neither validation templates nor validation speakers are used for fitting.
POSITIVES = [
    "Nexa",
    "Nexa, hay alguien",
    "Nexa vení un rato",
    "Nexa, cuánto demora",
    "Nexa, vamos a empezar",
    "Nexa guardá esto",
    "Nexa, es muy tarde",
    "Nexa, hablame",
    "Nexa, está por llover",
    "Nexa respondé",
    "Nexa, primero vamos a pensar",
    "Nexa, tenés un segundo",
    "Nexa por acá",
    "Nexa, escuchame bien",
    "Nexa, andá a buscar eso",
    "Nexa comprá café",
    "Nexa, ¿vamos a salir?",
    "Nexa, ¿faltan cinco minutos?",
    "Nexa, esta es una prueba",
    "Nexa, contame algo nuevo",
    "Nexa, apenas llegues",
    "Nexa, ¿qué pasó?",
    "Nexa, poneme un rato de música",
    "Nexa avísame mañana",
    "Nexa, ¿tenés alguna novedad?",
    "Nexa, pará un minuto",
    "Nexa repetilo",
    "Nexa, está lloviendo afuera",
    "Nexa, encendé el ventilador",
    "Nexa, prendé la radio",
    "Nexa, sacá la cuenta",
    "Nexa, bajá el volumen",
    "Nexa, ¿cuántos años tiene?",
    "Nexa, dame la fecha",
    "Nexa, mirá por la ventana",
    "Nexa, mañana hay que madrugar",
]
NEGATIVES = [
    "No, exacto",
    "Necesito",
    "De esa forma",
    "Con esa taza",
    "En esa casa",
    "La mesa",
    "Mezclá bien",
    "Ninguna de esas",
    "Es acá",
    "En el anexo",
    "Tienen que empezar",
    "No seas así",
    "¿Cómo decís?",
    "No es así",
    "México está lejos",
    "Piensa en eso",
    "Esa es mi idea",
    "La conexión es lenta",
    "Esa es la hora",
    "¿Me podés esperar?",
    "Vamos a salir",
    "Encendé el ventilador",
    "Prendé la radio",
    "Dejá la puerta abierta",
    "Apagá eso",
    "Activá el teléfono",
    "Jugamos de noche",
    "¿Cuándo arranca?",
    "Llevame el paraguas",
    "Apagaron las luces",
    "De nuevo",
    "No llegamos",
    "Esta mañana en el programa",
    "Esa letra es mía",
    "A veces pienso",
    "El agua está hirviendo",
    "Ponete a estudiar",
    "¿Cuánto sale?",
    "Exactamente a las ocho",
    "¿Hay otra porción?",
    "¿Quién ganó?",
    "Pedimos una pizza",
    "Se fue la luz",
    "Casi siempre",
    "Hacemos la siguiente pausa",
    "¿Qué te parece?",
    "Me explicás",
    "No podemos",
    "Vení, te ayudo",
    "Traé la caja",
    "Próxima salida",
    "A esa persona",
    "Me pasás la sal",
    "Nena, prendé la radio",
    "Esa silla está rota",
    "Acá atrás",
    "Vení a ver esto",
    "¿Qué tal?",
    "Tengo que esperar",
    "No sé si va a funcionar",
    "¿Qué edad tiene?",
    "Me parece que va a llover",
]
MAC = ["Paulina", "Mónica", "Eddy (Español (México))", "Reed (Español (España))"]


def samples():
    """Return only the fixed training inventory, without a folder glob."""
    yield from enumerate(POSITIVES + NEGATIVES)


def mac_voices(folder: Path) -> None:
    """Render to local files on a Mac without speaker playback."""
    folder.mkdir(mode=0o700, parents=True, exist_ok=False)
    for speaker, name in enumerate(MAC):
        for i, phrase in samples():
            path = folder / f"speaker-{speaker}-{i}.wav"
            subprocess.run(
                [
                    "say",
                    "-v",
                    name,
                    "-r",
                    str(145 + ((i + speaker) % 4) * 15),
                    "--file-format=WAVE",
                    "--data-format=LEI16@16000",
                    "-o",
                    str(path),
                    phrase,
                ],
                check=True,
            )
    (folder / "training.json").write_text(
        json.dumps(
            {
                "source": digest(Path(__file__)),
                "voices": MAC,
                "utterances": list(samples()),
            }
        )
    )


def source_audio(voices: Path, mac: Path | None):
    """Synthesize training keywords and confusable everyday speech."""
    from piper_tts import PiperVoice, SynthesisConfig

    for name, speaker, _ in VOICES["tune"]:
        voice = PiperVoice.load(voices / f"{name}.onnx")
        for i, phrase in samples():
            cfg = SynthesisConfig(
                speaker_id=speaker, length_scale=1, noise_scale=0, noise_w_scale=0
            )
            yield name, i, render(voice, phrase, cfg)
    if mac:
        import numpy as np
        import soundfile as sf

        meta = json.loads((mac / "training.json").read_text())
        if meta["voices"] != MAC or meta["utterances"] != [
            list(row) for row in samples()
        ]:
            raise ValueError("different synthetic training inventory")
        for speaker, name in enumerate(MAC):
            for i, _ in samples():
                audio, hz = sf.read(mac / f"speaker-{speaker}-{i}.wav", dtype="float32")
                if hz != HZ or audio.ndim != 1:
                    raise ValueError("invalid training format")
                active = np.flatnonzero(np.abs(audio) > 0.002)
                yield name, i, audio[max(0, active[0] - 480) : active[-1] + 481]


def augment(pcm, rng):
    """Vary level, position within a block, rate, room response and noise."""
    import numpy as np
    from scipy.signal import lfilter, resample_poly

    pcm = resample_poly(pcm, int(rng.integers(80, 125)), 100)
    onset = 31 * FRAME + int(rng.integers(0, FRAME))
    count = 63 * FRAME
    signal = np.zeros(count)
    pcm = pcm[: count - onset]
    level = 10 ** rng.uniform(-2.1, -0.88)
    signal[onset : onset + len(pcm)] = pcm * min(
        level / max(np.std(pcm), 0.0001), 0.98 / max(abs(pcm))
    )
    direct = signal.copy()
    for _ in range(int(rng.integers(0, 6))):
        delay = int(rng.integers(220, 2000))
        signal[delay:] += rng.uniform(-0.27, 0.27) * direct[:-delay]
    noise = lfilter([1], [1, -rng.uniform(0.12, 0.95)], rng.normal(size=count))
    signal += noise / np.std(noise) * 10 ** rng.uniform(-3.7, -2.3)
    return np.round(np.clip(signal, -1.0, 0.99996) * 32768).astype(np.int16).astype(
        "float32"
    ) / 32768, onset


class Extractor:
    """The shipped openWakeWord frontend, vectorized across the synthetic batch."""

    def __init__(self, models: Path):
        import onnxruntime as ort

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 1
        opts.inter_op_num_threads = 1

        def load(name):
            return ort.InferenceSession(
                str(models / name), opts, providers=["CPUExecutionProvider"]
            )

        self.mel = load("melspectrogram.onnx")
        self.embedding = load("embedding_model.onnx")

    def __call__(self, pcm):
        import numpy as np

        x = np.pad(np.trunc(np.clip(pcm, -1, 1) * 32767).astype("float32"), (480, 0))
        mel = self.mel.run(None, {"input": x[None]})[0].reshape(-1, 32) / 10 + 2
        history = np.pad(mel, ((76, 0), (0, 0)), constant_values=1)
        frames = np.stack([history[i : i + 76] for i in range(8, len(mel) + 1, 8)])
        return self.embedding.run(None, {"input_1": frames[..., None]})[0].reshape(
            -1, 96
        )


def features(
    models: Path, voices: Path, mac: Path | None, output: Path, repeats: int
) -> None:
    """Label a short region after the name, before most of the request."""
    import numpy as np

    extractor = Extractor(models)
    rng = np.random.default_rng(20261215)
    data = []
    labels = []
    names = []
    indices = []
    for name, i, raw in source_audio(voices, mac):
        for _ in range(repeats):
            pcm, onset = augment(raw, rng)
            x = extractor(pcm)
            for j in range(26, len(x), 2):
                elapsed = (j + 1) * FRAME - onset
                # Do not label uncertain transitions as negatives.
                keyword = i < len(POSITIVES) and 0.56 * HZ <= elapsed <= 1.04 * HZ
                if (
                    i < len(POSITIVES)
                    and not keyword
                    and 0.24 * HZ < elapsed < 1.65 * HZ
                ):
                    continue
                data.append(x[j - 15 : j + 1])
                labels.append(keyword)
                names.append(name)
                indices.append(i)
    with output.open("xb") as handle:
        np.savez(
            handle,
            x=np.stack(data),
            y=np.array(labels),
            voices=np.array(names),
            phrase=np.array(indices),
        )


def export_head(weight, bias, path, window) -> None:
    """A single sigmoid over pretrained embeddings, without custom operators."""
    import numpy as np
    import onnx
    from onnx import TensorProto, helper, numpy_helper

    nodes = [
        helper.make_node("Flatten", ["x"], ["flat"], axis=1),
        helper.make_node("Gemm", ["flat", "weight", "bias"], ["logit"]),
        helper.make_node("Sigmoid", ["logit"], ["score"]),
    ]
    graph = helper.make_graph(
        nodes,
        "nexa-keyword-probe",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, window, 96])],
        [helper.make_tensor_value_info("score", TensorProto.FLOAT, [1, 1])],
        initializer=[
            numpy_helper.from_array(weight.reshape(-1, 1).astype(np.float32), "weight"),
            numpy_helper.from_array(np.array([bias], dtype=np.float32), "bias"),
        ],
    )
    model = helper.make_model(
        graph,
        producer_name="nexa-voice-lab",
        opset_imports=[helper.make_opsetid("", 17)],
    )
    model.ir_version = 9
    onnx.checker.check_model(model)
    with path.open("xb") as handle:
        handle.write(model.SerializeToString())


def fit(input_path: Path, output: Path, window: int, strength: float) -> None:
    """Fit on the synthetic training set only, using unbalanced class priors."""
    import numpy as np
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler

    with np.load(input_path, allow_pickle=False) as data:
        x = data["x"][:, -window:, :].reshape(len(data["x"]), -1)
        y = data["y"]
    scaler = StandardScaler()
    z = scaler.fit_transform(x)
    classifier = LogisticRegression(
        alpha=1.0 / strength, max_iter=500, tol=1e-6, random_state=20261215
    ).fit(z, y)
    weight = classifier.coef_[0] / scaler.scale_
    bias = classifier.intercept_[0] - weight @ scaler.mean_
    export_head(weight, bias, output, window)
    output.with_suffix(".json").write_text(
        json.dumps(
            {
                "status": "experimental",
                "examples": len(y),
                "positive_frames": int(sum(y)),
                "features": digest(input_path),
                "classifier": digest(output),
                "C": strength,
                "window": window,
            },
            sort_keys=True,
        )
    )


def main():
    """Keep all audio, embeddings and model weights in a private temporary workspace."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("operation", choices=["mac", "features", "fit"])
    p.add_argument("output", type=Path)
    p.add_argument("--assets", type=Path)
    p.add_argument("--mac", type=Path)
    p.add_argument("--input", type=Path)
    p.add_argument("--window", type=int, choices=[4, 8, 12, 16], default=8)
    p.add_argument("--strength", type=float, default=0.004)
    p.add_argument("--repeats", type=int, default=3)
    args = p.parse_args()
    if not 0.0 < args.strength <= 1.0 or not 1 <= args.repeats <= 32:
        p.error("invalid regularization or augmentation count")
    os.umask(0o077)
    if args.output.resolve().is_relative_to(Path(__file__).resolve().parents[2]):
        raise ValueError("output must be outside the repository")
    if args.operation == "mac":
        mac_voices(args.output)
    elif args.operation == "features":
        features(
            args.assets / "models/wakeword",
            args.assets / "voices",
            args.mac,
            args.output,
            args.repeats,
        )
    else:
        fit(args.input, args.output, args.window, args.strength)


if __name__ == "__main__":
    main()
