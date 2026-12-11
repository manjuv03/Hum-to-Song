# My recordings

32 recordings of me humming and whistling the eight songs, two takes each: 8 songs × 2 interpretations (hum, whistle) × 2 takes.

File names follow `<interpretation>_<take>_<song>.wav`, for example `whistle_2_Happy.wav`. Audio is 44.1 kHz mono, 16–23 s long.

I used these to test the final model on new data (see the main README). You can run the model on any of them:

```bash
python predict.py data/my_recordings/hum_1_Feeling.wav
```
