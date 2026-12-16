"""Offline SM1 model loading. File identities come from the pinned public exports."""

from pathlib import Path

import experiment as exp
from corpus import digest
from experiment import require

VERSION = "2.0.4"
BASE = "https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/"
# Compressed asset name, GitHub release digest, extracted resource digests.
MODELS = {
    "moon": [
        "sherpa-onnx-moonshine-base-es-quantized-2026-02-27.tar.bz2",
        "850c3dcc5dfccc8b1feb10bb221b11d6039b6f5c626241729f46863771016383",
        {
            "decoder_model_merged.ort": "8e6513ad66a3a71ca86824746a09051eeb60468940eaf8201ce758e8919e2b5d",
            "encoder_model.ort": "331aafa2fc7f7e55ba28376eef08eaf919ae105bb719cd64ba6875505dca72b3",
            "tokens.txt": "c6e35883ba038f70ceea8b4a21cf79742adbda7e6730cbff27460857e0667a02",
        },
    ],
    "ctces": [
        "sherpa-onnx-nemo-fast-conformer-ctc-es-1424-int8.tar.bz2",
        "75053ea480a95eb9df7831cf085e016dbde34fb99d017a85faec964bef395b6f",
        {
            "model.int8.onnx": "9539b206ba7cb46231e24eb1f1d7269370bfd45209c549d70e2bfd0e9f3b021a",
            "tokens.txt": "6191b4853e3654f053c42f6fd184ca53b402987aefdd6ff6baa68034d803ee85",
        },
    ],
    "rnnte": [
        "sherpa-onnx-nemo-fast-conformer-transducer-es-1424-int8.tar.bz2",
        "d6d29ffd560c366da1b177b71e79d8733a9a9910dd1ace282d9bfae94e056210",
        {
            "decoder.int8.onnx": "e759e0c04faa31526c34a96927bd8c69574e9b5e83360559b4f924be98f89f0e",
            "encoder.int8.onnx": "17bde3c5005f7a9d0614336ea13db7d2c3c1c4efcacfa380e962b36d768b907e",
            "joiner.int8.onnx": "78f941bcda8d7e3d43b89a8fd805a8e77e99d06bde4c6ceedc9ec423ee4d04bd",
            "tokens.txt": "6191b4853e3654f053c42f6fd184ca53b402987aefdd6ff6baa68034d803ee85",
        },
    ],
    "canary": [
        "sherpa-onnx-nemo-canary-180m-flash-en-es-de-fr-int8.tar.bz2",
        "7a38ed8b13f014ad632b09ff8d22e0c6f1359dd046af9235d281dfae841b9ab9",
        {
            "decoder.int8.onnx": "e41a2ab9c0c2fe81a1e8ade5a45fb02a74bc4db7d1f91b89a54a25e2cf79cba2",
            "encoder.int8.onnx": "7a75b4e2a5857a6dcc0819503bbe3fad66943db4a3ccf21d3f27c633667d303f",
            "tokens.txt": "2dae6fc7815f9640645e0c765522b278ee0cef49b482d91f6913e334628d3e77",
        },
    ],
    "omni": [
        "sherpa-onnx-omnilingual-asr-1600-languages-300M-ctc-v2-int8-2026-02-05.tar.bz2",
        "951b32409aade32bd525310bb39e9666773ba3fc611a39e817f620936d76c631",
        {
            "model.int8.onnx": "e3042b2f3b3ef0af2211bf99d2b4bf94a21f5ac0e9898827e7dd6d003a860e91",
            "tokens.txt": "7d99997ef207ff14c2cfe825f2aa037528ea250113cc3c6392bfe49326884ba6",
        },
    ],
    "nano": [
        "sherpa-onnx-cohere-transcribe-2.0-nano-int8.tar.bz2",
        "9ebcb7a6e2717f685111d515e39e872bc54e9c2bd45c2b16a52e8b619b9cafb3",
        {
            "cohere-decoder.int8.onnx": "2cf352c3c11f894d5bee528a5adbaa66751dd541655996085e3fb0d7a52ed706",
            "cohere-encoder.int8.onnx": "7625f9d004119645e2060e4838ac89eeece62b7908d69b210a4d33af56723104",
            "tokens.txt": "21ab6cd6f8e45f78021764f2e904e66434ff3a82508463a7f0a218eada320899",
        },
    ],
    "cohere": [
        "sherpa-onnx-cohere-transcribe-14-lang-int8-2026-04-01.tar.bz2",
        "bd582588d50685a795dcd2807ab77e11361b8312d96c53884682def45ab4206d",
        {
            "decoder.int8.onnx": "8372ca6c8ff4db8b916ca3592f5c757a715e691b9edec751ba19b29fc854baf9",
            "encoder.int8.onnx": "cf704f8cfa90e3f0a76f9ffc05998bdf00ba9ae983192c14a85a3a5eb008b367",
            "encoder.int8.onnx.data": "bcf1b7148c8518ae52df1ad2d2fc2b4e89261ea23e6c874eef1d9f55bcbaa4a3",
            "tokens.txt": "013ede043ae2480e3a9205cc34550d9686100cc682bacc90f702facdfbb93035",
        },
    ],
}


def verify(root: Path, name: str):
    require(
        name in MODELS and root == exp.outside(root) and root.is_dir(), "sm1_model_root"
    )
    alias, archive, pins = MODELS[name]
    folder = root / name
    require(folder.is_dir() and not folder.is_symlink(), "sm1_model_directory")
    files = {n: folder / n for n in pins}
    require(set(files.values()) == set(folder.iterdir()), "sm1_inventory")
    marks = exp.stamps(files)
    for key, path in files.items():
        require(
            path.is_file()
            and not path.is_symlink()
            and path.stat().st_nlink == 1
            and digest(path) == pins[key],
            "sm1_model_digest",
        )
    require(marks == exp.stamps(files), "sm1_model_changed")
    return dict(url=BASE + alias, archive_sha256=archive, files=pins), marks


def configure(name, root, factory):
    """Call the matching decoder once. No prompts, hotwords or reference labels."""
    require(name in MODELS, "sm1_unknown")

    def local(file):
        require(file in MODELS[name][2], "sm1_filename")
        return str(root / name / file)

    common = dict(
        tokens=local("tokens.txt"),
        num_threads=2,
        decoding_method="greedy_search",
        debug=False,
        provider="cpu",
    )
    if name == "moon":
        return factory.from_moonshine_v2(
            encoder=local("encoder_model.ort"),
            decoder=local("decoder_model_merged.ort"),
            **common,
        )
    if name == "ctces":
        return factory.from_nemo_ctc(
            model=local("model.int8.onnx"), sample_rate=16000, feature_dim=80, **common
        )
    if name == "omni":
        return factory.from_omnilingual_asr_ctc(
            model=local("model.int8.onnx"), **common
        )
    stem = "cohere-" if name == "nano" else ""
    common.update(
        encoder=local(stem + "encoder.int8.onnx"),
        decoder=local(stem + "decoder.int8.onnx"),
    )
    if name == "rnnte":
        return factory.from_transducer(
            model_type="nemo_transducer",
            joiner=local("joiner.int8.onnx"),
            sample_rate=16000,
            feature_dim=80,
            dither=0.0,
            **common,
        )
    if name == "canary":
        return factory.from_nemo_canary(
            src_lang="es", tgt_lang="es", sample_rate=16000, feature_dim=128, **common
        )
    require(name in {"cohere", "nano"}, "sm1_unknown")
    return factory.from_cohere_transcribe(
        language="es", use_punct=True, use_itn=True, **common
    )


def stream(recognizer, pcm):
    flow = recognizer.create_stream()
    flow.accept_waveform(16000, pcm)
    recognizer.decode_stream(flow)
    text = flow.result.text
    require(type(text) is str and len(text.encode()) <= 16384, "sm1_text")
    return text
