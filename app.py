"""Web demo: record or upload a hum or whistle and see which song the model thinks it is.

Run locally with `python app.py`, or deploy as a Hugging Face Space (Gradio SDK).
"""
import os, sys
import numpy as np

os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")
import gradio as gr

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "src"))
from humtosong import HumToSong, SONGS

model = HumToSong.load(os.path.join(os.path.dirname(os.path.abspath(__file__)), "models", "humtosong.joblib"))



def guess(audio):
    if audio is None:
        return {}
    sr, x = audio
    x = np.asarray(x, dtype=np.float32)
    if np.issubdtype(np.asarray(audio[1]).dtype, np.integer):
        x = x / np.iinfo(np.asarray(audio[1]).dtype).max
    if len(x) < sr * 2:
        raise gr.Error("Please record at least a few seconds. The model listens to the first 10 seconds.")
    p = model.predict_proba(x, sr=sr)
    return {s: float(p[i]) for i, s in enumerate(SONGS)}


demo = gr.Interface(
    fn=guess,
    inputs=gr.Audio(sources=["microphone", "upload"], type="numpy", label="Hum or whistle one of the songs (about 10 s)"),
    outputs=gr.Label(num_top_classes=3, label="Top guesses"),
    title="Hum to Song",
    description=("Hum or whistle the start of one of these eight songs and the model will guess which one it is: "
                 + ", ".join(SONGS) + ". It uses the pitch contour only, so any key or octave works. "
                 "On people it has never heard it gets the right song about 45% of the time, and has it in its top three about 74% of the time."),
    flagging_mode="never",
)

if __name__ == "__main__":
    demo.launch()
