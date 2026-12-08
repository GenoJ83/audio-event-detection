from typing import List, Sequence


def slice_frames(signal: Sequence[float], frame_len: int, hop_len: int) -> List[List[float]]:
    """Slices a 1D waveform into overlapping analysis frames."""
    if frame_len <= 0 or hop_len <= 0:
        raise ValueError("frame_len and hop_len must be positive")
    if len(signal) < frame_len:
        return []
    return [list(signal[i : i + frame_len]) for i in range(0, len(signal) - frame_len + 1, hop_len)]
