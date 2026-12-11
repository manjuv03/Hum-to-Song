# Hum to Song

[![tests](https://github.com/manjuv03/Hum-to-Song/actions/workflows/tests.yml/badge.svg)](https://github.com/manjuv03/Hum-to-Song/actions/workflows/tests.yml)
[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/manjuv03/Hum-to-Song/blob/main/hum_to_song.ipynb)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

Hum or whistle ten seconds of a song, and this model guesses which of eight songs it is. On people it has never heard, it gets the right song 45% of the time and has it in its top three 74% of the time. Random guessing would score 12.5%.

I built this for the Principles of Machine Learning module (ECS7020P) at Queen Mary University of London, using the MLEnd Hums and Whistles II dataset: 800 recordings from 187 people.

## Try it

```bash
pip install -r requirements.txt
python predict.py my_hum.wav
```

```
my_hum.wav
  1. Feeling        71.4%
  2. Necessities     8.6%
  3. Married         6.7%
```

That is a real run on one of my own hums of Feeling, which the model never saw during training. A trained model is included in `models/`, so this works straight away. `python app.py` opens a web page where you can record yourself in the browser.

The eight songs are labelled Feeling, Friend, Happy, Married, Necessities, NewYork, RememberMe and TryEverything.

## Why it is hard

The melody is the only thing two recordings of the same song share. Everyone starts on a different note, whistles are one or two octaves above hums, people change speed and pause for breath, and most of us are not perfectly in tune. The model has to recognise the shape of a tune while ignoring the voice, the key and the tempo.

![Pitch contours of four people singing the same two songs](docs/figures/contours.png)

*Four people humming or whistling Happy (left) and NewYork (right), with each contour shifted to its own median pitch. The shared shape is visible, along with a lot of noise.*

## How it works

1. **Track the pitch.** pYIN estimates the pitch every 16 ms between 65 Hz and 2.1 kHz, a range wide enough for whistles.
2. **Remove key and octave.** Pitch is converted to semitones and the clip's median is subtracted, so the same tune gives the same contour in any key.
3. **Two models look at the contour in different ways.**
   - A random forest on summary features: which notes are used, which intervals occur, and a coarse 40-point outline of the tune.
   - A nearest-neighbour search with dynamic time warping (DTW), which compares the contour note by note against every training recording, with a little give in timing.
4. **Average the two.**

Every validation split is grouped by participant, so the model is always scored on people it has never heard. Otherwise it could partly recognise voices instead of songs.

## Results

| Model | Test accuracy (95% CI) | Hums | Whistles |
|---|---|---|---|
| SVM on melody features | 43.9% (37–51%) | 54% | 33% |
| Random forest on melody features | 42.7% (35–51%) | 57% | 28% |
| DTW nearest neighbours | 45.7% (38–54%) | 55% | 35% |
| **Ensemble (final)** | **45.1% (37–52%)** | **59%** | **30%** |

164 test recordings from 38 unseen participants. The ensemble was chosen with cross-validation before the test set was used. On the test set the four models cannot be told apart, and I say so in the notebook rather than claim a winner.

<p float="left">
  <img src="docs/figures/confusion_matrix.png" width="49%" />
  <img src="docs/figures/dtw_band.png" width="49%" />
</p>

Happy and Feeling are recognised well, while NewYork and Friend are close to chance. For DTW, allowing about half a second of time warping works best. With no warping it cannot absorb tempo changes, and with seconds of warping almost any two tunes can be bent to match.

## What I learned

- **Timbre features made things worse.** MFCCs, a standard audio feature, scored barely above chance on their own and lowered accuracy when added. They describe who is singing, not what.
- **More training data made things worse,** when it came from the wrong place. Adding 10-second windows from later in each song lowered accuracy by up to 11 points, because the model is always tested on the first 10 seconds. Extra data only helps if it looks like the data the model will see in use.
- **The order of the notes matters.** Removing the contour outline cost 5–10 points, and DTW, which only looks at order, matches the best feature model.
- **More people would help.** The learning curve is still rising at 500 training recordings.

![Learning curve](docs/figures/learning_curve.png)

## Testing it on new people

For the second part of the coursework I tested the unchanged model on newly collected recordings: my own 32 and those of two other students. These recordings are private course data and are not in this repository.

| | Accuracy |
|---|---|
| All 96 new recordings | 50.0% (95% CI 41–60%) |
| Participant A | 97% |
| My own recordings | 31% |
| Participant B | 22% |

The average matched the test set, but it hid huge differences between people. I tested four reasons why it failed on my recordings: silence at the start, whistles above the pitch tracker's range, a different tempo, and a different melody shape. The first three did not hold up. My whistles are unusually high (around 3 kHz), but tracking them with a wider range made results worse, not better. The likeliest remaining cause is that I sing the tunes differently from most people in the training set.

Two changes would make a real app more useful. Adding a user's own first attempts as references raised my accuracy from 25% to 38%. And if the model only answers when it is at least 50% confident, it answers a third of the clips and is right on 91% of them.

## Repository layout

```
hum_to_song.ipynb        full analysis: data, features, experiments, results
src/humtosong/           feature extraction, DTW and the final model
predict.py               command-line prediction
app.py                   Gradio web demo
models/humtosong.joblib  final model trained on all 800 recordings
scripts/                 retrain the final model
tests/                   unit tests (run with pytest)
docs/figures/            figures used in this README
```

## Reproducing the results

The notebook downloads the dataset (about 1.5 GB) into `Data/MLEndHW/`. Pitch tracking takes about 25 minutes on two CPU cores the first time, and the features are then cached. `python scripts/train_final_model.py` retrains the model in `models/`.

To put the web demo online for free, create a Gradio Space on Hugging Face and upload `app.py`, `requirements.txt`, `src/` and `models/`.

## References

- M. Mauch and S. Dixon, "pYIN: A fundamental frequency estimator using probabilistic threshold distributions," ICASSP 2014.
- H. Sakoe and S. Chiba, "Dynamic programming algorithm optimization for spoken word recognition," IEEE Trans. ASSP, 1978.
- A. Ghias et al., "Query by humming: musical information retrieval in an audio database," ACM Multimedia 1995.
- MLEnd Hums and Whistles II dataset, Queen Mary University of London.
