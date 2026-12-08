from src.domain_extensions.acoustic_descriptors import AcousticDescriptors
from src.domain_extensions.onset_detector import OnsetPeakDetector


def test_acoustic_descriptors():
    frame = [-1.0, 1.0, -1.0, 1.0]
    assert AcousticDescriptors.zero_crossing_rate(frame) == 1.0
    assert abs(AcousticDescriptors.rms_energy(frame) - 1.0) < 1e-9
    centroid = AcousticDescriptors.spectral_centroid([1.0, 3.0], [100.0, 500.0])
    assert abs(centroid - 400.0) < 1e-9


def test_onset_peak_detector():
    energies = [0.05, 0.06, 0.05, 0.85, 0.40, 0.10, 0.08, 0.90, 0.30, 0.05]
    peaks = OnsetPeakDetector(window=2, delta=0.1).detect(energies)
    assert 3 in peaks and 7 in peaks
