"""Train the final model on all 800 MLEnd recordings and save it to models/humtosong.joblib.

Usage: python scripts/train_final_model.py [audio_dir]
Frame features are cached in Data/MLEndHW/frame_features.pkl (created by the notebook).
"""
import os, sys, glob, pickle
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from humtosong import SONGS, frame_features, HumToSong

audio_dir = sys.argv[1] if len(sys.argv) > 1 else os.path.join("Data", "MLEndHW", "MLEndHWII_sample_800")
cache = os.path.join("Data", "MLEndHW", "frame_features.pkl")
files = sorted(glob.glob(os.path.join(audio_dir, "*.wav")))
names = [os.path.basename(f)[:-4] for f in files]
if os.path.exists(cache):
    ff = pickle.load(open(cache, "rb"))
else:
    from joblib import Parallel, delayed
    ff = dict(zip(names, Parallel(n_jobs=-1)(delayed(frame_features)(f) for f in files)))
    pickle.dump(ff, open(cache, "wb"))
feats = [ff[n] for n in names]
y = np.array([SONGS.index(n.split("_")[3]) for n in names])
model = HumToSong().fit(feats, y)
os.makedirs("models", exist_ok=True)
model.save(os.path.join("models", "humtosong.joblib"))
print(f"trained on {len(y)} recordings, saved to models/humtosong.joblib")
