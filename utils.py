import numpy as np
import os
from scipy import signal
from scipy.io import wavfile

def wav2Spectrum(audio_file: os.PathLike) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    # Note from the stack overflow post I found this from: this only works for single channel audio, not stereo
    sample_rate, samples = wavfile.read(audio_file)
    freq, times, spectrogram = signal.spectrogram(samples, sample_rate)
    return freq, times, spectrogram

def MSE(x: np.ndarray, y: np.ndarray) -> np.float64:
    assert x.size == y.size, "Dimension mismatch in MSE calculation"
    return np.mean((x-y)**2)
