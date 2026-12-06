from src.domain_extensions.audio_aug import AudioSignalAugmenter


def test_time_mask_and_snr_mixing():
    aug = AudioSignalAugmenter(seed=10)
    sig = [0.5] * 40
    masked = aug.time_mask(sig, mask_len=10)
    assert masked.count(0.0) == 10
    noisy = aug.mix_snr_noise(sig, snr_db=20.0)
    assert len(noisy) == len(sig)
    assert any(abs(a - b) > 1e-6 for a, b in zip(sig, noisy))
