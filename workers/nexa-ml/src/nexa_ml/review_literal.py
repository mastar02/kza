"""Optional model preparation on the single offline review thread, without PCM."""

from pathlib import Path

import numpy as np

from nexa_ml import literal_probe


class ReviewLiteralProbe(literal_probe.LiteralProbe):
    """Keep the WN10-R evaluator but prohibit lazy loading inside a replay."""

    __slots__ = ()

    @property
    def ready(self) -> bool:
        return self._session is not None

    def prepare(self, *, stop: literal_probe._Stop) -> bool:
        """Only a validated CPU session may survive a late native return."""
        try:
            if stop() is not False:
                return False
            if not self.ready:
                self._session = literal_probe._open(Path(self._root), stop)
            return self.ready and stop() is False
        except Exception:  # Fail the optional read only. Native exceptions can include local paths.
            return False

    def evaluate(self, pcm: np.ndarray, *, stop: literal_probe._Stop) -> literal_probe.LiteralReading | None:
        if not self.ready:
            return None
        return super().evaluate(pcm, stop=stop)
