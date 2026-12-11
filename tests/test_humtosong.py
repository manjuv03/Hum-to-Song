import numpy as np
import pytest

from humtosong import features as F
from humtosong.dtw import dtw, dtw_matrix, knn_proba


def tone_melody(notes_hz, sr=16000, note_s=0.5):
    t = np.arange(int(sr * note_s)) / sr
    return np.concatenate([0.5 * np.sin(2 * np.pi * f * t) for f in notes_hz]).astype(np.float32)


def test_crop_always_returns_10_seconds():
    d = {"f0": np.ones(100, np.float32), "chroma": np.ones((12, 100), np.float32)}
    w = F.crop(d)
    assert w["f0"].shape == (F.WIN,) and w["chroma"].shape == (12, F.WIN)
    assert np.isnan(w["f0"][-1])


def test_relative_pitch_ignores_key_and_octave():
    f0 = np.array([220, 247, 262, 294, 330, 294, 262, 247] * 10, dtype=float)
    a = F.dtw_sequence(f0)
    b = F.dtw_sequence(f0 * 2)            # one octave up, like a whistle
    c = F.dtw_sequence(f0 * 2 ** (3 / 12))  # three semitones up
    assert np.allclose(a, b) and np.allclose(a, c)


def test_feature_vector_length_and_finite():
    f0 = np.where(np.arange(F.WIN) % 50 < 40, 200.0, np.nan)
    w = {"f0": f0, "chroma": np.random.rand(12, F.WIN), "mfcc": np.random.rand(20, F.WIN)}
    v = F.window_vector(w)
    assert v.shape == (150,) and np.all(np.isfinite(v))


def test_silence_gives_zero_pitch_features():
    assert np.all(F.pitch_features(np.full(F.WIN, np.nan)) == 0)


def test_dtw_identity_and_symmetry():
    a = np.sin(np.linspace(0, 6, 100))
    b = np.cos(np.linspace(0, 6, 100))
    assert dtw(a, a, 6) == pytest.approx(0)
    assert dtw(a, b, 6) == pytest.approx(dtw(b, a, 6))
    assert dtw(a, b, 6) > 0


def test_dtw_absorbs_small_time_shift():
    a = np.repeat([0.0, 2, 4, 2, 0, -3], 17)[:100]
    b = np.roll(a, 3)
    assert dtw(a, b, 6) < np.mean(np.abs(a - b))


def test_knn_votes_for_nearest_class():
    dist = np.array([[0.1, 0.2, 5.0, 6.0]])
    p = knn_proba(dist, np.array([2, 2, 0, 1]), n_classes=8, k=3)
    assert p.argmax() == 2 and p.sum() == pytest.approx(1)


def test_pitch_tracking_on_synthetic_tune():
    x = tone_melody([262, 294, 330, 349, 392] * 4)
    d = F.frame_features(x, sr=16000)
    f0 = d["f0"][np.isfinite(d["f0"])]
    assert len(f0) > 0.5 * len(d["f0"])
    assert 250 < np.median(f0) < 400
