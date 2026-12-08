from src.domain_extensions.frame_slicer import slice_frames


def test_slice_frames_count():
    frames = slice_frames([float(i) for i in range(10)], frame_len=4, hop_len=2)
    assert len(frames) == 4
    assert frames[0] == [0.0, 1.0, 2.0, 3.0]
    assert frames[-1] == [6.0, 7.0, 8.0, 9.0]
