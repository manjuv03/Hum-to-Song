"""Recognise a song from a 10-second hum or whistle."""
from .features import SONGS, frame_features, crop, window_vector, dtw_sequence
from .model import HumToSong

__all__ = ["SONGS", "frame_features", "crop", "window_vector", "dtw_sequence", "HumToSong"]
__version__ = "1.0.0"
