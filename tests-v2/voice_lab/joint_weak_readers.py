"""NV714. Three consecutive CPU reads of one closed synthetic WN4 window.

The caller supplies fit.base.runtime() once, excludes whole-wave overlaps
against exposures, times __call__ and applies the WN4 thresholds. Recheck
the sealed reader artifacts before accepting any results from a pass.
"""

from dataclasses import asdict
from pathlib import Path
import re

import numpy as np

import experiment as exp
from experiment import Invalid, require
from hybrid_run import encode, sha
import p12_phonetic as ba3
import wake_address_run as wn4

_ARMS = ("original", "augmented")


def _inventory(root, torch, ipa):
    require(
        torch.version.cuda is None
        and torch.get_num_threads() == 2
        and torch.get_num_interop_threads() == 1
        and torch.are_deterministic_algorithms_enabled()
        and wn4.fit.data.ARMS == _ARMS
        and (wn4.score.front.FRAMES, wn4.score.front.FRAME) == (19, 1280)
        and ba3.results.RULE == ba3.ipa.Rule(0.025, 8, 0.25),
        "nv714_contract",
    )
    vad = root / "assets/models/vad/silero_vad.onnx"
    files = {
        **ipa,
        "vad": vad,
        ba3.FIT: root / ba3.FIT,
        ba3.EARLIER: root / ba3.EARLIER,
    }
    for replica in (1, 2):
        folder = wn4.fit._dir(root, replica)
        for name in (wn4.fit.REPORT, *wn4.fit.BLOBS.values()):
            files[f"{replica}/{name}"] = folder / name
    require(
        all(p == p.resolve() and p.is_file() for p in files.values()), "nv714_paths"
    )
    stamps = exp.stamps(files)
    ba3._history(root)
    require(
        all(exp.digest(p) == ba3.ipa.PINS[k] for k, p in ipa.items())
        and exp.digest(vad) == wn4.score.front.hf.VAD
        and wn4.fit.files(root, 1, wn4.FIT) == wn4.fit.files(root, 2, wn4.FIT)
        and stamps == exp.stamps(files),
        "nv714_inventory",
    )
    return stamps, sha(encode(wn4.fit.source()))


class Reader:
    """One WN4 replica and one pinned IPA session. Only synthetic S16LE input."""

    def __init__(self, root: Path, torch, replica: int):
        require(
            isinstance(root, Path)
            and root.is_absolute()
            and type(replica) is int
            and replica in (1, 2),
            "nv714_arguments",
        )
        try:
            wn4.store.private(root, folder=True)
            self._root, self._torch = root, torch
            self._paths = {k: root / "assets/ipa" / k for k in ba3.ipa.PINS}
            self._before = _inventory(root, torch, self._paths)
            nets, exposed = wn4.fit.verified(
                torch, root, wn4.FIT, wn4.PRODUCER, replica=replica
            )
            require(
                set(nets) == set(_ARMS)
                and type(exposed) in (set, frozenset)
                and exposed
                and all(
                    type(k) is str and re.fullmatch("[0-9a-f]{64}", k) for k in exposed
                ),
                "nv714_fit",
            )
            self._heads = tuple(nets[arm] for arm in _ARMS)
            self.exposures = frozenset(exposed)
            details = {}
            self._ipa = ba3.ipa.Engine(self._paths, 2, details)
            runtime = details["runtime"]
            require(
                runtime["provider"] == "CPUExecutionProvider"
                and type(runtime["threads"]) is int
                and runtime["threads"] == 2
                and runtime["onnxruntime"] == wn4.score.front.ORT,
                "nv714_backend",
            )
            self.recheck()
        except Invalid:
            raise
        except Exception:
            raise Invalid("nv714_load") from None

    def __call__(self, raw: bytes) -> tuple[float, float, bool]:
        require(type(raw) is bytes and len(raw) == 2 * 19 * 1280, "nv714_window")
        try:
            pcm = np.frombuffer(raw, dtype="<i2").astype(np.float32) / np.float32(32768)
            features = wn4.score.front.features(pcm)
            original, augmented = (
                wn4.fit.model.classify(self._torch, net, params, features)
                for params, net in self._heads
            )
            require(
                all(type(p) is float and 0 <= p <= 1 for p in (original, augmented)),
                "nv714_probability",
            )
            # BA3-C validates every probability and the cumulative coda before
            # applying its frozen rule. Even two low WN4 scores still reach IPA.
            vote = ba3.results.accepted(asdict(self._ipa(raw)))
            require(type(vote) is bool, "nv714_vote")
            return original, augmented, vote
        except Invalid:
            raise
        except Exception:
            raise Invalid("nv714_read") from None

    def recheck(self) -> None:
        """Reopen the pins and compare identities without rebuilding the fit."""
        try:
            require(
                self._before == _inventory(self._root, self._torch, self._paths),
                "nv714_drift",
            )
        except Invalid:
            raise
        except Exception:
            raise Invalid("nv714_recheck") from None
