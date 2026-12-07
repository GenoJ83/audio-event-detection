import math
from typing import List, Sequence


class AcousticDescriptors:
    """Computes fundamental acoustic descriptors for audio frames."""

    @staticmethod
    def zero_crossing_rate(frame: Sequence[float]) -> float:
        if len(frame) < 2:
            return 0.0
        crossings = sum(1 for i in range(1, len(frame)) if (frame[i - 1] >= 0) != (frame[i] >= 0))
        return crossings / (len(frame) - 1)

    @staticmethod
    def rms_energy(frame: Sequence[float]) -> float:
        if not frame:
            return 0.0
        return math.sqrt(sum(float(x) ** 2 for x in frame) / len(frame))

    @staticmethod
    def spectral_centroid(magnitudes: Sequence[float], freqs_hz: Sequence[float]) -> float:
        total = sum(magnitudes)
        if total <= 1e-12:
            return 0.0
        return sum(m * f for m, f in zip(magnitudes, freqs_hz)) / total
