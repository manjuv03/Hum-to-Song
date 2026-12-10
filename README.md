# Hum to Song

Recognising which of eight songs someone is humming or whistling, from a 10-second recording.

This was my mini-project for ECS7020P Principles of Machine Learning at Queen Mary University of London. It uses the MLEnd Hums and Whistles II dataset (800 recordings from 187 people).

## Approach

The only thing two recordings of the same song share is the melody. People sing in different keys and octaves, at different speeds, and with very different voices. So the pipeline throws away absolute pitch and keeps the shape of the tune:

1. **Pitch tracking.** pYIN (librosa) tracks the pitch every 16 ms between 65 Hz and 2.1 kHz, wide enough for whistles.
2. **Key and octave invariance.** The pitch is converted to semitones and the clip's median pitch is subtracted.
3. **Two models.**
   - A random forest on summary features: relative pitch histogram, interval histogram, pitch-class profile and a coarse 40-point contour.
   - Nearest neighbours with dynamic time warping (DTW) on the 10 Hz contour, so different tempos can still match.
4. **Ensemble.** The two models' class probabilities are averaged.

All validation splits are grouped by participant, so the model is always tested on people it has never heard.

## Results

| | Accuracy | Top-3 |
|---|---|---|
| Held-out test set (164 clips, 38 unseen people) | 45.1% (95% CI 37–52%) | 74% |
| Newly collected recordings (320 clips, 10 people) | 60.3% | 79% |

Chance is 12.5%. Hums are much easier than whistles. Things that did not work, and why, are in the notebook:
- MFCC timbre features made results worse.
- Training on extra windows from later in the song made results worse.
- Letting DTW warp time too freely made results worse.

## Running it

```bash
pip install -r requirements.txt
jupyter notebook hum_to_song.ipynb
```

The notebook downloads the dataset (about 1.5 GB) into `Data/MLEndHW/`. Pitch tracking takes about 25 minutes on two CPU cores the first time, after which the features are cached.

The audio itself is not included in this repository.
