"""Pitch tracking and key-invariant melody features."""
import numpy as np
import librosa
from scipy.signal import medfilt

SONGS = ["Feeling", "Friend", "Happy", "Married", "Necessities", "NewYork", "RememberMe", "TryEverything"]

SR = 16000            # analysis sample rate (Hz)
HOP = 256             # 16 ms hop
FL = 2048             # 128 ms frames, long enough for 65 Hz
FPS = SR / HOP        # frames per second
WIN = int(round(10 * FPS))   # 10 s model input = 625 frames

N_PITCH = 98
PITCH_CHROMA = np.r_[0:110]  # columns used by the classifier (pitch + chroma)


def load_audio(path_or_array, sr=None):
    """Load a file, or take a (signal, sample_rate) pair, and return a 16 kHz peak-normalised mono signal."""
    if isinstance(path_or_array, (str, bytes)) or hasattr(path_or_array, "__fspath__"):
        x, _ = librosa.load(path_or_array, sr=SR, mono=True)
    else:
        x = np.asarray(path_or_array, dtype=np.float32)
        if x.ndim > 1:
            x = x.mean(axis=1) if x.shape[1] < x.shape[0] else x.mean(axis=0)
        if sr is not None and sr != SR:
            x = librosa.resample(x, orig_sr=sr, target_sr=SR)
    return x / (np.max(np.abs(x)) + 1e-9)


def frame_features(audio, sr=None):
    """Frame-level descriptors of a whole recording: pYIN f0, chroma and MFCC."""
    x = load_audio(audio, sr)
    f0, _, _ = librosa.pyin(x, fmin=65, fmax=2100, sr=SR, frame_length=FL, hop_length=HOP)
    chroma = librosa.feature.chroma_stft(y=x, sr=SR, n_fft=FL, hop_length=HOP)
    mfcc = librosa.feature.mfcc(y=x, sr=SR, n_mfcc=20, n_fft=FL, hop_length=HOP)
    n = min(len(f0), chroma.shape[1], mfcc.shape[1])
    return dict(f0=f0[:n].astype(np.float32), chroma=chroma[:, :n].astype(np.float32),
                mfcc=mfcc[:, :n].astype(np.float32))


def crop(d, start=0):
    """Take a 10 s window starting at frame `start`, padding short recordings."""
    out = {}
    for k, v in d.items():
        seg = v[..., start:start + WIN]
        if seg.shape[-1] < WIN:
            pad = [(0, 0)] * (seg.ndim - 1) + [(0, WIN - seg.shape[-1])]
            seg = np.pad(seg, pad, constant_values=np.nan if k == "f0" else 0)
        out[k] = seg
    return out


def relative_semitones(f0):
    """Pitch in semitones relative to the clip's median, so key and octave do not matter."""
    st = 12 * np.log2(f0 / 55.0)
    ok = np.isfinite(st)
    if ok.sum() < 5:
        return st, ok, np.nan
    med = np.nanmedian(st)
    return st - med, ok, med


def smooth_contour(rel, ok, n_out=None):
    """Median-filter the voiced frames, fill gaps by interpolation and optionally resample."""
    t = np.arange(len(rel))
    if ok.sum() < 5:
        c = np.zeros(len(rel))
    else:
        r = rel.copy()
        r[ok] = medfilt(rel[ok], 5)
        c = np.interp(t, t[ok], r[ok])
    c = np.clip(c, -18, 18)
    if n_out:
        c = np.interp(np.linspace(0, len(c) - 1, n_out), t, c)
    return c


def pitch_features(f0):
    """98 melody features: pitch, interval and pitch-class histograms, statistics and a 40-point contour."""
    rel, ok, med = relative_semitones(f0)
    if ok.sum() < 5:
        return np.zeros(N_PITCH)
    r = rel[ok]
    h_pitch = np.histogram(np.clip(r, -12, 12), bins=25, range=(-12.5, 12.5))[0].astype(float)
    c = smooth_contour(rel, ok)
    d = c[10::10] - c[:-10:10]
    h_int = np.histogram(np.clip(d, -7, 7), bins=15, range=(-7.5, 7.5))[0].astype(float)
    h_pc = np.bincount(np.mod(np.round(r), 12).astype(int), minlength=12).astype(float)
    changes = np.abs(np.diff(np.round(c))) >= 1
    stats = [ok.mean(), np.std(r), np.percentile(r, 95) - np.percentile(r, 5),
             changes.mean() * FPS, med / 12.0, np.mean(np.abs(d))]
    shape = smooth_contour(rel, ok, n_out=40) / 12.0
    return np.concatenate([h_pitch / h_pitch.sum(), h_int / h_int.sum(), h_pc / h_pc.sum(), stats, shape])


def chroma_features(chroma, f0):
    """Mean chroma rolled so the singer's median note sits at index 0."""
    m = chroma.mean(axis=1)
    _, _, med = relative_semitones(f0)
    if np.isfinite(med):
        m = np.roll(m, -(int(np.round(med + 9)) % 12))
    return m / (m.sum() + 1e-9)


def mfcc_features(mfcc):
    return np.concatenate([mfcc.mean(axis=1), mfcc.std(axis=1)])


def window_vector(w):
    """150-value vector for one 10 s window (the model uses the first 110)."""
    return np.nan_to_num(np.concatenate([pitch_features(w["f0"]), chroma_features(w["chroma"], w["f0"]),
                                         mfcc_features(w["mfcc"])]))


def dtw_sequence(f0, n_out=100, limit=8):
    """Relative pitch contour at 10 Hz for DTW matching, clipped to +-limit semitones."""
    rel, ok, _ = relative_semitones(f0)
    return np.clip(smooth_contour(rel, ok, n_out=n_out), -limit, limit)
