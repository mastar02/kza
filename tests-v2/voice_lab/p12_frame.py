"""VK663. One causal P12 probability per synthetic 80 ms frame, with no gate."""

from collections.abc import Callable
from pathlib import Path

import numpy as np

import causal_voice as voice
import experiment as exp
from experiment import Invalid, require
import wake_contrast as wake

FRAME = wake.FRAME
WINDOW = wake.fit.WINDOW
WIDTH = wake.fit.WIDTH
OVERLAP = 480


class Reader:
    """Share only the three pinned CPU sessions between independent signals."""

    def __init__(self, root: Path):
        try:
            require(
                isinstance(root, Path)
                and root.is_absolute()
                and root == exp.outside(root)
                and (FRAME, WINDOW, WIDTH) == (1280, 12, 96),
                "vk663_contract",
            )
            assets = root / "assets"
            paths, pins, before = wake.fixed_inputs(assets, False)
            import onnxruntime as ort

            ort.disable_telemetry_events()
            self._stream = wake.Stream(paths)
            self._score = wake.detector(paths[wake.REFERENCE])
            require(
                wake.fixed_inputs(assets, False) == (paths, pins, before),
                "vk663_inventory",
            )
        except Exception:
            # Neither file names nor native diagnostics belong in the result.
            raise Invalid("vk663_models") from None

    def start(self) -> Callable[[np.ndarray], float]:
        """Consume each frame once. After an error discard the affected stream."""
        overlap = np.zeros(OVERLAP, np.float32)
        history = np.ones((76, 32), np.float32)
        vectors = np.empty((WINDOW, WIDTH), np.float32)
        filled = 0

        def step(frame: np.ndarray) -> float:
            nonlocal filled
            require(filled >= 0, "vk663_aborted")
            try:
                require(
                    type(frame) is np.ndarray
                    and frame.shape == (FRAME,)
                    and not frame.flags.writeable,
                    "vk663_pcm",
                )
                voice._validate(frame)
                # Canonical S16 / 32768 is already in range. Preserve the
                # negative zero produced by truncating the -1 LSB sample.
                audio = np.empty((1, OVERLAP + FRAME), np.float32)
                audio[0, :OVERLAP] = overlap
                audio[0, OVERLAP:] = np.trunc(frame * np.float32(32767))
                overlap[:] = audio[0, -OVERLAP:]
                (mel,) = self._stream.mel.run(None, {"input": audio})
                require(
                    type(mel) is np.ndarray
                    and mel.dtype == np.float32
                    and mel.size == 256
                    and mel.shape[-1] == 32
                    and np.isfinite(mel).all(),
                    "vk663_mel",
                )
                history[:-8] = history[8:]
                history[-8:] = mel.reshape(8, 32) / 10 + 2
                (embedding,) = self._stream.embed.run(
                    None, {"input_1": history[None, ..., None]}
                )
                require(
                    type(embedding) is np.ndarray
                    and embedding.dtype == np.float32
                    and embedding.size == WIDTH
                    and np.isfinite(embedding).all(),
                    "vk663_embedding",
                )
                if filled == WINDOW:
                    vectors[:-1] = vectors[1:]
                else:
                    filled += 1
                vectors[filled - 1] = embedding.reshape(-1)
                return self._score(vectors) if filled == WINDOW else 0.0
            except Exception:
                filled = -1
                raise Invalid("vk663_frame") from None

        return step
