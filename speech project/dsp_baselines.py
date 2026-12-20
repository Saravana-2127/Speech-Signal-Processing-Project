"""
dsp_baselines.py -- frame-by-frame STREAMING classical enhancers @ 48 kHz.

* 20 ms sine window (960 samples), 10 ms hop (480 samples), 50 % overlap-add.
* sqrt-Hann (sine) analysis + synthesis windows -> perfect reconstruction.
* Each call to `process_frame` consumes exactly 480 new samples and returns 480
  samples (delayed by one hop = 480 samples).  No global FFT of the file.

Modes
-----
PassthroughProcessor : 'noisy' baseline (identity, zero delay)
SpectralSubtraction  : Berouti over-subtraction (alpha) + spectral floor (beta);
                       noise PSD = initial estimate, then minimum-statistics tracking
AdaptiveWiener       : decision-directed a-priori SNR + MCRA-style online noise
                       PSD tracking (min-statistics gated recursive averaging)
"""
from __future__ import annotations

import numpy as np
from scipy import fft as sfft

from audio_utils import HOP, SAMPLE_RATE, WIN

EPS = np.float32(1e-10)


# --------------------------------------------------------------------------- #
class PassthroughProcessor:
    """Unprocessed baseline."""
    name = "noisy"
    delay_samples = 0
    algorithmic_delay_ms = 0.0

    def reset(self) -> None:
        pass

    def process_frame(self, frame: np.ndarray) -> np.ndarray:
        return np.array(frame, dtype=np.float32, copy=True)


# --------------------------------------------------------------------------- #
class NoiseTracker:
    """
    Online noise-PSD estimator (per FFT bin).

    mode="minstat" : initial average over `init_frames`, then
                     N = bias * min over the last `window_frames` of the
                     recursively smoothed periodogram (Martin-style, sub-window
                     implementation -> O(bins) per frame).
    mode="mcra"    : same minimum tracker used as a speech-presence detector;
                     N is a recursive average of the periodogram whose smoothing
                     factor rises with the speech-presence probability, so the
                     estimate follows non-stationary noise but freezes in speech.
    """

    def __init__(self, n_bins: int, mode: str = "minstat", init_frames: int = 10,
                 smooth: float = 0.9, window_frames: int = 100, sub_len: int = 10,
                 bias: float = 1.7, alpha: float = 0.95, p_smooth: float = 0.2,
                 delta: float = 5.0):
        if mode not in ("minstat", "mcra"):
            raise ValueError("mode must be 'minstat' or 'mcra'")
        self.n_bins, self.mode = int(n_bins), mode
        self.init_frames, self.smooth = int(init_frames), float(smooth)
        self.sub_len = int(sub_len)
        self.n_sub = max(2, int(window_frames) // self.sub_len)
        self.bias, self.alpha = float(bias), float(alpha)
        self.p_smooth, self.delta = float(p_smooth), float(delta)
        self.reset()

    def reset(self) -> None:
        nb = self.n_bins
        self.t = 0
        self._S = np.zeros(nb, np.float32)
        self._cur_min = np.zeros(nb, np.float32)
        self._ring = np.full((self.n_sub, nb), np.inf, np.float32)
        self._ring_pos = 0
        self._sub_count = 0
        self._acc = np.zeros(nb, np.float32)
        self._p = np.zeros(nb, np.float32)
        self.noise = np.full(nb, 1e-10, np.float32)

    def update(self, power: np.ndarray) -> np.ndarray:
        P = power
        a = self.smooth
        if self.t == 0:
            self._S[:] = P
            self._cur_min[:] = P
        else:
            self._S *= a
            self._S += (1.0 - a) * P
            np.minimum(self._cur_min, self._S, out=self._cur_min)

        self._sub_count += 1
        if self._sub_count >= self.sub_len:
            self._ring[self._ring_pos] = self._cur_min
            self._ring_pos = (self._ring_pos + 1) % self.n_sub
            self._cur_min[:] = self._S
            self._sub_count = 0
        smin = np.minimum(self._ring.min(axis=0), self._cur_min)

        if self.t < self.init_frames:
            self._acc += P
            self.noise = self._acc / np.float32(self.t + 1)
        elif self.mode == "minstat":
            self.noise = np.float32(self.bias) * smin
        else:
            present = (self._S > self.delta * smin).astype(np.float32)
            self._p = self.p_smooth * self._p + (1.0 - self.p_smooth) * present
            ad = self.alpha + (1.0 - self.alpha) * self._p
            self.noise = ad * self.noise + (1.0 - ad) * P
        np.maximum(self.noise, 1e-12, out=self.noise)
        self.t += 1
        return self.noise


# --------------------------------------------------------------------------- #
class StreamingSTFTProcessor:
    """Base class: 20 ms sine window, 10 ms hop, overlap-add, one hop of delay."""
    name = "stft"
    delay_samples = HOP                                   # output lags input by 10 ms
    algorithmic_delay_ms = (HOP + HOP) / SAMPLE_RATE * 1000.0   # 10 ms buffering + 10 ms overlap = 20 ms
    n_bins = WIN // 2 + 1

    def __init__(self):
        self.window = np.sin(np.pi * (np.arange(WIN) + 0.5) / WIN).astype(np.float32)
        self._in = np.zeros(WIN, np.float32)
        self._ola = np.zeros(WIN, np.float32)
        self.last_power = np.zeros(self.n_bins, np.float32)
        self.noise_psd = np.full(self.n_bins, 1e-10, np.float32)

    def reset(self) -> None:
        self._in[:] = 0.0
        self._ola[:] = 0.0
        self.last_power[:] = 0.0
        self.noise_psd[:] = 1e-10

    # subclasses return the (complex) output spectrum
    def _process_spectrum(self, spec: np.ndarray, power: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    def process_frame(self, frame: np.ndarray) -> np.ndarray:
        frame = np.asarray(frame, dtype=np.float32)
        if frame.shape != (HOP,):
            raise ValueError(f"{self.name}: expected {HOP} samples, got {frame.shape}")
        self._in[:HOP] = self._in[HOP:]
        self._in[HOP:] = frame
        spec = sfft.rfft(self._in * self.window)
        power = (spec.real * spec.real + spec.imag * spec.imag).astype(np.float32)
        spec_out = self._process_spectrum(spec, power)
        y = (sfft.irfft(spec_out, n=WIN) * self.window).astype(np.float32)
        self._ola += y
        out = self._ola[:HOP].copy()
        self._ola[:HOP] = self._ola[HOP:]
        self._ola[HOP:] = 0.0
        np.clip(out, -1.0, 1.0, out=out)
        return out


class IdentitySTFT(StreamingSTFTProcessor):
    """Unity-gain STFT (used by the tests to prove perfect reconstruction)."""
    name = "identity_stft"

    def _process_spectrum(self, spec, power):
        return spec


# --------------------------------------------------------------------------- #
class SpectralSubtraction(StreamingSTFTProcessor):
    """
    |S|^2 = max(|Y|^2 - alpha * N,  beta * N)       (Berouti et al.)
    alpha : over-subtraction factor     beta : spectral floor (fraction of N)
    """
    name = "spectral_sub"

    def __init__(self, alpha: float = 2.0, beta: float = 0.05, gain_smooth: float = 0.3,
                 init_frames: int = 10, bias: float = 1.7):
        super().__init__()
        self.alpha, self.beta, self.gain_smooth = float(alpha), float(beta), float(gain_smooth)
        self.tracker = NoiseTracker(self.n_bins, mode="minstat", init_frames=init_frames, bias=bias)
        self._g_prev = np.ones(self.n_bins, np.float32)

    def reset(self) -> None:
        super().reset()
        self.tracker.reset()
        self._g_prev[:] = 1.0

    def _process_spectrum(self, spec, power):
        noise = self.tracker.update(power)
        self.last_power = power
        self.noise_psd = noise
        clean_pow = np.maximum(power - self.alpha * noise, self.beta * noise)
        gain = np.sqrt(clean_pow / (power + EPS))
        np.minimum(gain, 1.0, out=gain)
        if self.gain_smooth > 0.0:
            gain = self.gain_smooth * self._g_prev + (1.0 - self.gain_smooth) * gain
        self._g_prev = gain.astype(np.float32)
        return spec * gain


# --------------------------------------------------------------------------- #
class AdaptiveWiener(StreamingSTFTProcessor):
    """
    G = xi / (1 + xi)     with the decision-directed a-priori SNR
    xi = a * |S_prev|^2 / N + (1 - a) * max(gamma - 1, 0),   gamma = |Y|^2 / N
    Noise PSD N is tracked online (MCRA-style) -> follows non-stationary noise.
    """
    name = "wiener"

    def __init__(self, dd_alpha: float = 0.98, xi_min_db: float = -25.0,
                 gain_floor: float = 0.1, init_frames: int = 10, bias: float = 1.7):
        super().__init__()
        self.dd_alpha = float(dd_alpha)
        self.xi_min = float(10 ** (xi_min_db / 10.0))
        self.gain_floor = float(gain_floor)
        self.tracker = NoiseTracker(self.n_bins, mode="mcra", init_frames=init_frames, bias=bias)
        self._prev_clean_pow = np.zeros(self.n_bins, np.float32)
        self.last_gain = np.ones(self.n_bins, np.float32)

    def reset(self) -> None:
        super().reset()
        self.tracker.reset()
        self._prev_clean_pow[:] = 0.0
        self.last_gain[:] = 1.0

    def _process_spectrum(self, spec, power):
        noise = self.tracker.update(power)
        self.last_power = power
        self.noise_psd = noise
        gamma = power / (noise + EPS)
        xi = (self.dd_alpha * self._prev_clean_pow / (noise + EPS)
              + (1.0 - self.dd_alpha) * np.maximum(gamma - 1.0, 0.0))
        np.maximum(xi, self.xi_min, out=xi)
        gain = xi / (1.0 + xi)
        np.maximum(gain, self.gain_floor, out=gain)
        gain = gain.astype(np.float32)
        self._prev_clean_pow = (gain * gain * power).astype(np.float32)
        self.last_gain = gain
        return spec * gain
