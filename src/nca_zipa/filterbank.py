"""The 80-band log filterbank ZIPA was fitted on (Kaldi's, with a reflected edge), in numpy alone."""
from __future__ import annotations

import numpy as np

RATE, LENGTH, SHIFT, FFT, BANDS, LOW, HIGH, PRE = 16000, 400, 160, 512, 80, 20.0, 7600.0, 0.97


def _mel(hertz: np.ndarray | float) -> np.ndarray:
    return 1127.0 * np.log(1.0 + np.asarray(hertz, np.float64) / 700.0)


def _banks() -> np.ndarray:
    """Triangles evenly spaced in mel between the lowest and the highest frequency, over the bins of the transform."""
    edges = np.linspace(_mel(LOW), _mel(HIGH), BANDS + 2)
    mels = _mel(np.arange(FFT // 2) * RATE / FFT)
    left, centre, right = edges[:-2, None], edges[1:-1, None], edges[2:, None]
    return np.pad(np.maximum(0.0, np.minimum((mels - left) / (centre - left), (right - mels) / (right - centre))), ((0, 0), (0, 1)))


BANKS = _banks()
WINDOW = (0.5 - 0.5 * np.cos(2 * np.pi * np.arange(LENGTH) / (LENGTH - 1))) ** 0.85


def bands(wave: np.ndarray) -> np.ndarray:
    """A waveform at 16 kHz as frames of 80 log band energies, one every 10 ms and 25 ms long."""
    wave = np.asarray(wave, np.float64)
    frames = (len(wave) + SHIFT // 2) // SHIFT
    before = (LENGTH - SHIFT) // 2
    after = max((frames - 1) * SHIFT + LENGTH - len(wave) - before, 0)
    padded = np.concatenate([wave[before - 1::-1], wave, wave[:-after - 1:-1] if after else wave[:0]])
    cut = np.lib.stride_tricks.sliding_window_view(padded, LENGTH)[::SHIFT][:frames].copy()
    cut -= cut.mean(1, keepdims=True)
    cut = np.concatenate([cut[:, :1] * (1 - PRE), cut[:, 1:] - PRE * cut[:, :-1]], 1) * WINDOW
    power = np.abs(np.fft.rfft(cut, FFT)) ** 2
    return np.log(np.maximum(power @ BANKS.T, np.finfo(np.float32).eps)).astype(np.float32)
