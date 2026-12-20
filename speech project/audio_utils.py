"""
audio_utils.py -- shared audio helpers.

Everything in the processing chain runs natively at 48 kHz with strict 10 ms
(480-sample) hops.  Resampling to 16 kHz happens ONLY inside metrics.py.

Streaming processor interface (implemented by every enhancement mode)
---------------------------------------------------------------------
    name                  : str
    delay_samples         : int    output lags the input by this many samples
    algorithmic_delay_ms  : float  frame buffering + look-ahead, in ms
    reset()               : clear all internal state
    process_frame(frame)  : 480 float32 samples in -> 480 float32 samples out
"""
from __future__ import annotations

import math
import time
from pathlib import Path
from typing import Dict, Iterator, List, Tuple

import numpy as np
from scipy.io import wavfile
from scipy.ndimage import uniform_filter1d
from scipy.signal import resample_poly

SAMPLE_RATE = 48_000          # native processing rate
EVAL_RATE = 16_000            # used only by metrics.py
HOP = 480                     # 10 ms @ 48 kHz
WIN = 960                     # 20 ms analysis window


# --------------------------------------------------------------------------- #
# Safety helpers
# --------------------------------------------------------------------------- #
def assert_finite(x: np.ndarray, name: str = "signal") -> None:
    """Raise if `x` contains NaN or Inf."""
    if not np.all(np.isfinite(x)):
        bad = int(np.size(x) - np.count_nonzero(np.isfinite(x)))
        raise FloatingPointError(f"{name} contains {bad} non-finite value(s) (NaN/Inf)")


# --------------------------------------------------------------------------- #
# I/O  (scipy only -> identical behaviour on Windows and Linux)
# --------------------------------------------------------------------------- #
def to_mono(x: np.ndarray) -> np.ndarray:
    """Average channels. Accepts (n,), (n, ch) or (ch, n)."""
    x = np.asarray(x)
    if x.ndim == 1:
        return x.astype(np.float32, copy=False)
    if x.ndim != 2:
        raise ValueError(f"Unsupported audio shape {x.shape}")
    axis = 0 if (x.shape[0] <= 8 and x.shape[1] > x.shape[0]) else 1
    return x.mean(axis=axis).astype(np.float32)


def load_wav(path) -> Tuple[np.ndarray, int]:
    """Load a WAV file as mono float32 in [-1, 1]. Returns (samples, sample_rate)."""
    sr, data = wavfile.read(str(path))
    if data.dtype == np.int16:
        x = data.astype(np.float32) / 32768.0
    elif data.dtype == np.int32:
        x = data.astype(np.float32) / 2147483648.0
    elif data.dtype == np.uint8:
        x = (data.astype(np.float32) - 128.0) / 128.0
    elif np.issubdtype(data.dtype, np.floating):
        x = data.astype(np.float32)
    else:
        raise ValueError(f"Unsupported WAV dtype {data.dtype} in {path}")
    x = to_mono(x)
    assert_finite(x, f"WAV {path}")
    return x, int(sr)


def save_wav(path, x: np.ndarray, sr: int = SAMPLE_RATE) -> None:
    """Write mono float audio as 16-bit PCM (clipped to [-1, 1])."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    y = np.clip(np.asarray(x, dtype=np.float32), -1.0, 1.0)
    wavfile.write(str(path), int(sr), np.rint(y * 32767.0).astype(np.int16))


def find_pairs(dataset_dir) -> List[Tuple[str, Path, Path]]:
    """
    Find matching (name, clean_path, noisy_path) triples in a VoiceBank-DEMAND
    style folder:   <dir>/clean/*.wav   and   <dir>/noisy/*.wav
    (the official folder names clean_testset_wav / noisy_testset_wav also work).
    """
    root = Path(dataset_dir)
    clean_dir = noisy_dir = None
    for c, n in (("clean", "noisy"), ("clean_testset_wav", "noisy_testset_wav")):
        if (root / c).is_dir() and (root / n).is_dir():
            clean_dir, noisy_dir = root / c, root / n
            break
    if clean_dir is None:
        raise FileNotFoundError(
            f"'{root}' must contain 'clean/' and 'noisy/' sub-folders "
            "(or clean_testset_wav/ and noisy_testset_wav/)."
        )
    pairs = []
    for noisy_path in sorted(noisy_dir.glob("*.wav")):
        clean_path = clean_dir / noisy_path.name
        if clean_path.exists():
            pairs.append((noisy_path.stem, clean_path, noisy_path))
    if not pairs:
        raise FileNotFoundError(f"No matching .wav filenames between {clean_dir} and {noisy_dir}")
    return pairs


# --------------------------------------------------------------------------- #
# Resampling / level
# --------------------------------------------------------------------------- #
def resample(x: np.ndarray, sr_in: int, sr_out: int) -> np.ndarray:
    """Polyphase resampling (float32 in/out)."""
    x = np.asarray(x, dtype=np.float32)
    if sr_in == sr_out:
        return x.copy()
    g = math.gcd(int(sr_in), int(sr_out))
    y = resample_poly(x, int(sr_out) // g, int(sr_in) // g)
    return np.asarray(y, dtype=np.float32)


def peak_normalize(x: np.ndarray, peak: float = 0.9) -> Tuple[np.ndarray, float]:
    """Scale so max|x| == peak. Returns (scaled, gain)."""
    x = np.asarray(x, dtype=np.float32)
    m = float(np.max(np.abs(x))) if x.size else 0.0
    if m < 1e-9:
        return x.copy(), 1.0
    g = peak / m
    return (x * np.float32(g)).astype(np.float32), g


# --------------------------------------------------------------------------- #
# Framing (strict 480-sample hops)
# --------------------------------------------------------------------------- #
def pad_to_hop(x: np.ndarray, hop: int = HOP) -> Tuple[np.ndarray, int]:
    """Zero-pad to a whole number of hops. Returns (padded, n_frames)."""
    x = np.asarray(x, dtype=np.float32)
    n_frames = int(math.ceil(len(x) / hop))
    out = np.zeros(n_frames * hop, dtype=np.float32)
    out[: len(x)] = x
    return out, n_frames


def chunk_frames(x: np.ndarray, hop: int = HOP) -> np.ndarray:
    """(n_frames, hop) array view of the zero-padded signal."""
    padded, n_frames = pad_to_hop(x, hop)
    return padded.reshape(n_frames, hop)


def iter_frames(x: np.ndarray, hop: int = HOP) -> Iterator[np.ndarray]:
    for frame in chunk_frames(x, hop):
        yield frame


class DelayLine:
    """Sample-accurate FIFO delay for block processing (any delay >= 0)."""

    def __init__(self, delay: int):
        self.delay = int(delay)
        self.reset()

    def reset(self) -> None:
        self._buf = np.zeros(self.delay, dtype=np.float32)

    def process(self, frame: np.ndarray) -> np.ndarray:
        if self.delay == 0:
            return frame
        cat = np.concatenate((self._buf, frame))
        n = len(frame)
        self._buf = cat[n:].copy()
        return cat[:n]


# --------------------------------------------------------------------------- #
# Streaming runner (used by the benchmark, the metrics and the tests)
# --------------------------------------------------------------------------- #
def stream_process(processor, x: np.ndarray, check: bool = True) -> Tuple[np.ndarray, np.ndarray]:
    """
    Push `x` through `processor` one 10 ms hop at a time.

    The processor's inherent delay is compensated (leading samples dropped,
    tail flushed with silence) so the result has EXACTLY len(x) samples and is
    time-aligned with the input.

    Returns (enhanced float32 array, per-frame processing times in seconds for
    the real audio frames).  Only `processor.process_frame` is timed -- padding,
    NaN checks and copies are outside the timed region.
    """
    x = np.ascontiguousarray(x, dtype=np.float32)
    n = int(x.shape[0])
    assert_finite(x, "stream_process input")
    processor.reset()

    delay = int(processor.delay_samples)
    n_frames = int(math.ceil(n / HOP))
    n_flush = int(math.ceil(delay / HOP))
    total = n_frames + n_flush
    padded = np.zeros(total * HOP, dtype=np.float32)
    padded[:n] = x
    out = np.zeros_like(padded)
    times = np.zeros(total, dtype=np.float64)
    clock = time.perf_counter

    for i in range(total):
        s = i * HOP
        frame = padded[s:s + HOP]
        t0 = clock()
        o = processor.process_frame(frame)
        t1 = clock()
        times[i] = t1 - t0
        if check and not np.isfinite(o).all():
            raise FloatingPointError(f"{processor.name}: non-finite output at frame {i}")
        out[s:s + HOP] = o

    y = np.clip(out[delay:delay + n], -1.0, 1.0).astype(np.float32)
    if y.shape != x.shape:
        raise AssertionError(f"length mismatch: in={x.shape} out={y.shape}")
    assert_finite(y, f"{processor.name} output")
    return y, times[:n_frames]


# --------------------------------------------------------------------------- #
# Synthetic speech-like signal (verify_env.py, neural delay probe, tests)
# --------------------------------------------------------------------------- #
def synth_speech_like(duration: float, sr: int = SAMPLE_RATE, seed: int = 0,
                      level_dbfs: float = -24.0, start_silence: float = 0.3) -> np.ndarray:
    """
    Harmonic 'speech-like' signal: gliding f0 with vibrato, vowel formants that
    change per syllable, syllabic on/off envelope (~4 Hz) and light aspiration.
    RMS over the active portion is set to `level_dbfs`.
    """
    rng = np.random.default_rng(seed)
    n = int(round(duration * sr))
    t = np.arange(n) / sr
    env = np.zeros(n)
    f1 = np.full(n, 500.0)
    f2 = np.full(n, 1500.0)
    vowels = [(730, 1090), (270, 2290), (300, 870), (530, 1840), (660, 1720)]

    pos = float(start_silence)
    while pos < duration - 0.1:
        dur = rng.uniform(0.16, 0.26)
        gap = rng.uniform(0.04, 0.12)
        i0 = int(pos * sr)
        i1 = min(n, int((pos + dur) * sr))
        if i1 - i0 < 10:
            break
        v = vowels[int(rng.integers(len(vowels)))]
        k = np.arange(i1 - i0)
        env[i0:i1] = np.minimum(1.0, k / (0.02 * sr)) * np.minimum(1.0, (i1 - i0 - k) / (0.04 * sr))
        f1[i0:i1], f2[i0:i1] = v
        pos += dur + gap

    width = max(3, int(0.03 * sr))
    f1 = uniform_filter1d(f1, width)
    f2 = uniform_filter1d(f2, width)
    f0 = 140.0 + 30.0 * np.sin(2 * np.pi * 0.35 * t + rng.uniform(0, 6.28)) + 4.0 * np.sin(2 * np.pi * 5.0 * t)
    phase = 2 * np.pi * np.cumsum(f0) / sr

    sig = np.zeros(n)
    for h in range(1, int(4500 / f0.min()) + 1):
        fh = h * f0
        g = (1.0 / (1.0 + ((fh - f1) / 90.0) ** 2)
             + 0.7 / (1.0 + ((fh - f2) / 130.0) ** 2)
             + 0.3 / (1.0 + ((fh - 2600.0) / 200.0) ** 2)
             + 0.02)
        sig += g * np.sin(h * phase) * (fh < 5000.0)
    asp = rng.standard_normal(n)
    asp = asp - 0.95 * np.concatenate(([0.0], asp[:-1]))      # tilt towards HF
    sig = (sig + 0.15 * asp) * env

    active = env > 0.5
    rms = math.sqrt(float(np.mean(sig[active] ** 2))) if active.any() else 1.0
    sig *= (10 ** (level_dbfs / 20.0)) / max(rms, 1e-9)
    return sig.astype(np.float32)
