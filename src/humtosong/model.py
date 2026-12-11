"""The final model: random forest on melody features, averaged with DTW nearest neighbours."""
import numpy as np
import joblib
from sklearn.ensemble import RandomForestClassifier

from .features import SONGS, PITCH_CHROMA, frame_features, crop, window_vector, dtw_sequence
from .dtw import dtw_matrix, knn_proba


class HumToSong:
    def __init__(self, band=6, k=5, weight=0.5, n_trees=500, random_state=0):
        self.band, self.k, self.weight = band, k, weight
        self.rf = RandomForestClassifier(n_trees, min_samples_leaf=2, n_jobs=-1, random_state=random_state)

    def fit(self, frame_feats, y):
        """frame_feats: list of dicts from frame_features(); y: integer song labels."""
        self.X_ = np.stack([window_vector(crop(d, 0)) for d in frame_feats])[:, PITCH_CHROMA]
        self.S_ = np.stack([dtw_sequence(crop(d, 0)["f0"]) for d in frame_feats])
        self.y_ = np.asarray(y)
        self.rf.fit(self.X_, self.y_)
        return self

    def predict_proba_features(self, frame_feats):
        X = np.stack([window_vector(crop(d, 0)) for d in frame_feats])[:, PITCH_CHROMA]
        S = np.stack([dtw_sequence(crop(d, 0)["f0"]) for d in frame_feats])
        p_rf = self.rf.predict_proba(X)
        p_dtw = knn_proba(dtw_matrix(S, self.S_, self.band), self.y_, len(SONGS), self.k)
        return self.weight * p_rf + (1 - self.weight) * p_dtw

    def predict_proba(self, audio, sr=None):
        """Probabilities for one recording (file path, or signal plus sample rate). Uses the first 10 s."""
        return self.predict_proba_features([frame_features(audio, sr)])[0]

    def top_k(self, audio, sr=None, k=3):
        p = self.predict_proba(audio, sr)
        idx = np.argsort(-p)[:k]
        return [(SONGS[i], float(p[i])) for i in idx]

    def save(self, path):
        joblib.dump(self, path, compress=3)

    @staticmethod
    def load(path):
        return joblib.load(path)
