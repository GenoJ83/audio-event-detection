import math
import random
from typing import List, Sequence


class AudioSignalAugmenter:
    """Waveform-level augmentations for acoustic event classification."""

    def __init__(self, seed: int = 42) -> None:
        self._rng = random.Random(seed)

    def time_mask(self, signal: Sequence[float], mask_len: int) -> List[float]:
        out = [float(x) for x in signal]
        if not out or mask_len <= 0:
            return out
        m = min(mask_len, len(out))
        start = self._rng.randint(0, len(out) - m)
        for i in range(start, start + m):
            out[i] = 0.0
        return out

    def mix_snr_noise(self, signal: Sequence[float], snr_db: float = 15.0) -> List[float]:
        if not signal:
            return []
        sig_power = sum(x * x for x in signal) / len(signal)
        if sig_power <= 1e-12:
            return [float(x) for x in signal]
        noise = [self._rng.gauss(0.0, 1.0) for _ in signal]
        noise_power = sum(n * n for n in noise) / len(noise)
        target_noise_power = sig_power / (10.0 ** (snr_db / 10.0))
        scale = math.sqrt(target_noise_power / max(noise_power, 1e-12))
        return [float(s) + scale * n for s, n in zip(signal, noise)]

    def gain_jitter(self, signal: Sequence[float], min_db: float = -3.0, max_db: float = 3.0) -> List[float]:
        db = self._rng.uniform(min_db, max_db)
        factor = 10.0 ** (db / 20.0)
        return [float(x) * factor for x in signal]
