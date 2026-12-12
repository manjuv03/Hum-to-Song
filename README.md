# Hum to Song

Hum or whistle ten seconds of a song, and this model guesses which of eight songs it is. On people it has never heard, it gets the right song 54% of the time and has it in its top three 79% of the time. Random guessing would score 12.5%.

I built this for the Principles of Machine Learning module (ECS7020P) at Queen Mary University of London, using the MLEnd Hums and Whistles II dataset: 800 recordings from 187 people.

## Why it is hard

The melody is the only thing two recordings of the same song share. Everyone starts on a different note, whistles are one or two octaves above hums, people change speed and pause for breath, and most of us are not perfectly in tune. The model has to recognise the shape of a tune while ignoring the voice, the key and the tempo.

![Pitch contours of four people singing the same two songs](docs/figures/contours.png)

*Four people humming or whistling Happy (left) and NewYork (right), with each contour shifted to its own median pitch. The shared shape is visible, along with a lot of noise.*

## How it works

1. **Track the pitch.** pYIN estimates the pitch every 16 ms between 65 Hz and 2.1 kHz, a range wide enough for whistles. The 10-second window starts at the first sung note.
2. **Remove key and octave.** Pitch is converted to semitones and the clip's median is subtracted, so the same tune gives the same contour in any key.
3. **Two models look at the contour in different ways.**
   - A random forest on summary features: which notes are used, which intervals occur, and a coarse 40-point outline of the tune.
   - A nearest-neighbour search with dynamic time warping (DTW), which compares the contour note by note against every training recording, with a little give in timing. Contours are clipped at ±8 semitones so that a few huge pitch jumps cannot decide a match.
4. **Average the two.**

Every validation split is grouped by participant, so the model is always scored on people it has never heard. Otherwise it could partly recognise voices instead of songs.

## Results

| Model | Test accuracy (95% CI) | Hums | Whistles |
|---|---|---|---|
| SVM on melody features | 45.7% (38–53%) | 55% | 35% |
| Random forest on melody features | 51.2% (43–59%) | 68% | 33% |
| DTW nearest neighbours | 55.5% (48–63%) | 64% | 47% |
| **Ensemble (final)** | **53.7% (46–61%)** | **65%** | **42%** |

164 test recordings from 38 unseen participants. The ensemble was chosen with cross-validation before the test set was used. On the test set the four models cannot be told apart, and I say so in the notebook rather than claim a winner. Repeating the split ten times gives the ensemble an average of 55% with a spread of about 3 points.

<p float="left">
  <img src="docs/figures/confusion_matrix.png" width="49%" />
  <img src="docs/figures/dtw_band.png" width="49%" />
</p>

Happy (73%) and Feeling (72%) are recognised best, and Friend (29%) is the weakest. For DTW, allowing about half a second of time warping works best. With no warping it cannot absorb tempo changes, and with seconds of warping almost any two tunes can be bent to match.

## What I learned

- **Timbre features made things worse.** MFCCs, a standard audio feature, scored barely above chance on their own and lowered accuracy when added. They describe who is singing, not what.
- **More training data made things worse,** when it came from the wrong place. Adding 10-second windows from later in each song lowered accuracy by up to 12 points, because the model is always tested on the opening of the melody. Extra data only helps if it looks like the data the model will see in use.
- **The order of the notes matters.** Removing the contour outline cost 7–12 points, and DTW, which only looks at order, matches the best feature model.
- **Where the window starts matters.** Starting at the first sung note instead of at 0 seconds added about 4 points.
- **A few extreme pitches can decide a match.** Clipping the contours at ±8 semitones added about 3 points for DTW, because octave errors and squeaks otherwise dominate the distance.
- **More people would help.** The learning curve is still rising at 500 training recordings.

![Learning curve](docs/figures/learning_curve.png)

## Testing it on new people

For the second part of the coursework I tested the unchanged model on newly collected recordings: my own 32 and those of two other students. My own recordings are in [`data/my_recordings/`](data/my_recordings). The other students' recordings are private course data and are not included.

| | Accuracy |
|---|---|
| All 96 new recordings | 49.0% (95% CI 40–59%) |
| Participant A | 97% |
| My own recordings | 25% |
| Participant B | 25% |

The average matched the test set, but it hid huge differences between people. Across all ten new participants the model scored 63%, with individual results from 25% to 97%. I tested four reasons why it failed on my recordings: silence at the start, whistles above the pitch tracker's range, a different tempo, and a different melody shape. Silence was ruled out and tempo made only a small difference. My whistles are unusually high (median 1.7 kHz against about 1.3 kHz for everyone else), but tracking them with a wider range made results worse, not better. The likeliest remaining cause is that I sing the tunes differently from most people in the training set.

Two changes would make a real app more useful. Adding a user's own first attempts as references raised my accuracy on my second takes from 19% to 31%, and the average over all ten participants from 61% to 74%. And if the model only answers when it is at least 50% confident, it answers 39% of the clips and is right on 89% of them.

## Repository layout

```
hum_to_song.ipynb        full analysis: data, features, experiments, results
src/humtosong/           pitch features and DTW matching used by the notebook
docs/figures/            figures used in this README
data/my_recordings/      my own 32 hum and whistle recordings
```

## Reproducing the results

The dataset is not stored here. The notebook downloads it from the [MLEnd GitHub repository](https://github.com/thekmannn/MLEndHW_Sample) (about 1.5 GB) into `Data/MLEndHW/` the first time it runs. Pitch tracking then takes about 25 minutes on two CPU cores, and the features are cached for later runs.

```bash
pip install -r requirements.txt
jupyter notebook hum_to_song.ipynb
```

## References

- M. Mauch and S. Dixon, "pYIN: A fundamental frequency estimator using probabilistic threshold distributions," ICASSP 2014.
- H. Sakoe and S. Chiba, "Dynamic programming algorithm optimization for spoken word recognition," IEEE Trans. ASSP, 1978.
- MLEnd Hums and Whistles II dataset, Queen Mary University of London.
