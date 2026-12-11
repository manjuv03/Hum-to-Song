"""Guess which song a hum or whistle is.

Usage:  python predict.py my_hum.wav [more.wav ...]
Only the first 10 seconds of each file are used.
"""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "src"))
from humtosong import HumToSong

MODEL = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models", "humtosong.joblib")


def main(paths):
    if not paths:
        print(__doc__)
        sys.exit(1)
    model = HumToSong.load(MODEL)
    for p in paths:
        print(os.path.basename(p))
        for rank, (song, prob) in enumerate(model.top_k(p, k=3), 1):
            print(f"  {rank}. {song:<14s} {prob:5.1%}")


if __name__ == "__main__":
    main(sys.argv[1:])
