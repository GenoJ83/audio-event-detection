from typing import List, Sequence


class OnsetPeakDetector:
    """Detects acoustic event onsets using positive energy flux and adaptive thresholds."""

    def __init__(self, window: int = 3, delta: float = 0.15) -> None:
        self.window = max(1, window)
        self.delta = delta

    def detect(self, frame_energies: Sequence[float]) -> List[int]:
        if len(frame_energies) < 2:
            return []
        flux = [0.0] + [max(0.0, frame_energies[i] - frame_energies[i - 1]) for i in range(1, len(frame_energies))]
        peaks: List[int] = []
        for i in range(1, len(flux) - 1):
            lo = max(0, i - self.window)
            hi = min(len(flux), i + self.window + 1)
            local_mean = sum(flux[lo:hi]) / (hi - lo)
            if flux[i] > flux[i - 1] and flux[i] >= flux[i + 1] and flux[i] > local_mean + self.delta:
                peaks.append(i)
        return peaks
