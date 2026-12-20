"""
adaptive_switch.py -- Quality-Aware Adaptive Switching Controller (the project's novelty).

Every 10 ms frame is routed between three engines:

    BYPASS  : pass-through (optionally light attenuation of non-speech frames)
    WIENER  : adaptive Wiener filter  (cheap, great on stationary noise)
    RNNOISE : pretrained neural model (best on non-stationary noise, costlier)

Per-frame features (all computed from the Wiener engine's own FFT -> no extra FFT)
    level_db  : frame RMS in dBFS                      -> silence detection
    noise_db  : tracked noise floor in dBFS            -> "environment already quiet"
    snr_db    : speech-band (300-3400 Hz) frame SNR    -> clean-frame bypass + VAD
    vad       : snr_db > threshold, with hangover
    flux      : spectral flux (mean |d dB| of >3.2 kHz band energies, peak-hold
                smoothed) -> noise stationarity, with a Schmitt trigger

Decision (raw target mode)
    silent frame                         -> BYPASS
    non-stationary (flux high)           -> RNNOISE
    quiet environment or SNR >= clean_db -> BYPASS
    otherwise                            -> WIENER

Stability / smoothness
    * hysteresis: a new mode must win `enter_frames[mode]` consecutive frames and the
      current mode must have been held `min_dwell` frames (no flicker);
    * crossfade: mixing weights slew over `crossfade_frames` hops and are interpolated
      per sample with a raised-cosine ramp -> no clicks;
    * quality guardrail: when RNNoise is active during speech and its 100-1000 Hz
      energy falls more than `guard_db` below the Wiener output (over-attenuation of
      speech), a Wiener share lambda is blended back in (smoothed).

All three branches are delay-aligned to D = max(branch delays) samples (480 by default).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Optional

import numpy as np
from scipy import fft as sfft

from audio_utils import HOP, SAMPLE_RATE, WIN, DelayLine
from dsp_baselines import AdaptiveWiener, PassthroughProcessor, SpectralSubtraction

BYPASS, WIENER, RNNOISE = 0, 1, 2
MODE_NAMES = {BYPASS: "bypass", WIENER: "wiener", RNNOISE: "rnnoise"}
MODES = ("noisy", "spectral_sub", "wiener", "rnnoise", "adaptive")


@dataclass
class AdaptiveConfig:
    silence_db: float = -60.0          # frame RMS below this = silence
    quiet_noise_db: float = -55.0      # tracked noise floor below this = nothing to clean
    clean_snr_db: float = 25.0         # frame SNR at/above this = clean enough
    vad_snr_db: float = 4.0            # speech-band SNR above this = speech
    vad_hangover: int = 10             # frames
    flux_hi: float = 6.0               # dB, enter "non-stationary"
    flux_lo: float = 3.0               # dB, leave "non-stationary"
    flux_release: float = 0.9          # peak-hold decay per frame
    rnn_arm_ratio: float = 0.6         # warm RNNoise up once flux > ratio * flux_hi
    enter_frames: Dict[int, int] = field(default_factory=lambda: {BYPASS: 4, WIENER: 4, RNNOISE: 2})
    min_dwell: int = 6                 # frames the current mode is held before leaving
    crossfade_frames: int = 2          # weight slew time (hops)
    light_atten_db: float = 6.0        # bypass attenuation of non-speech frames
    gain_smooth: float = 0.3
    guard_db: float = 6.0              # over-attenuation tolerance (RNNoise vs Wiener, 100-1000 Hz)
    guard_smooth: float = 0.6


_FLUX_EDGES = np.array([0, 8, 16, 24, 32, 48, 64, 80, 96, 128, 160, 192, 224, 256, 320, 384, 448, 481])
_FLUX_FIRST_BAND = 6                   # band 6 starts at 3.2 kHz (50 Hz / bin)
_SPEECH_BINS = slice(6, 68)            # 300 - 3400 Hz
_GUARD_BINS = slice(1, 11)             # 100 - 1000 Hz of a 480-point FFT (100 Hz / bin)


class AdaptiveSwitcher:
    name = "adaptive"

    def __init__(self, config: Optional[AdaptiveConfig] = None, rnn=None):
        self.cfg = config or AdaptiveConfig()
        self.wiener = AdaptiveWiener()
        if rnn is None:
            from neural_baseline import RNNoiseProcessor      # raises an actionable error if missing
            rnn = RNNoiseProcessor()
        self.rnn = rnn
        self.delay_samples = int(max(self.wiener.delay_samples, self.rnn.delay_samples))
        self.algorithmic_delay_ms = (HOP + self.delay_samples) / SAMPLE_RATE * 1000.0
        self._d_bypass = DelayLine(self.delay_samples)
        self._d_wiener = DelayLine(self.delay_samples - self.wiener.delay_samples)
        self._d_rnn = DelayLine(self.delay_samples - int(self.rnn.delay_samples))
        n = np.arange(HOP, dtype=np.float32)
        self._ramp = (0.5 - 0.5 * np.cos(np.pi * (n + 1) / HOP)).astype(np.float32)   # ends at exactly 1.0
        self._lin = ((n + 1) / HOP).astype(np.float32)
        self._Y = np.zeros((3, HOP), np.float32)
        self._guard_edges = _GUARD_BINS
        self.reset()

    # ------------------------------------------------------------------ #
    def reset(self) -> None:
        self.wiener.reset()
        self.rnn.reset()
        for d in (self._d_bypass, self._d_wiener, self._d_rnn):
            d.reset()
        self.mode = BYPASS
        self._dwell = 0
        self._pending = None
        self._pending_count = 0
        self._w = np.array([1.0, 0.0, 0.0], np.float32)
        self._hang = 0
        self._flux_ema = 0.0
        self._nonstat = False
        self._prev_logb: Optional[np.ndarray] = None
        self._lam = 0.0
        self._g_bypass = 1.0
        self.log: Dict[str, list] = {k: [] for k in
                                     ("mode", "raw", "level_db", "noise_db", "snr_db", "flux", "vad", "lam", "rnn_ran")}

    # ------------------------------------------------------------------ #
    def _features(self, frame: np.ndarray):
        P, N = self.wiener.last_power, self.wiener.noise_psd
        level_db = 10.0 * np.log10(float(np.mean(frame * frame)) + 1e-12)
        noise_db = 10.0 * np.log10(float(N.mean()) / (WIN / 2.0) + 1e-12)
        ratio = float(P[_SPEECH_BINS].sum()) / (float(N[_SPEECH_BINS].sum()) + 1e-12)
        snr_db = 10.0 * np.log10(max(ratio - 1.0, 1e-2))
        logb = 10.0 * np.log10(np.add.reduceat(P, _FLUX_EDGES[:-1])[_FLUX_FIRST_BAND:] + 1e-12)
        flux = 0.0 if self._prev_logb is None else float(np.mean(np.abs(logb - self._prev_logb)))
        self._prev_logb = logb
        return level_db, noise_db, snr_db, flux

    def _decide(self, level_db, noise_db, snr_db) -> int:
        c = self.cfg
        if level_db < c.silence_db:
            return BYPASS
        if self._nonstat:
            return RNNOISE
        if noise_db < c.quiet_noise_db or snr_db >= c.clean_snr_db:
            return BYPASS
        return WIENER

    def _update_mode(self, raw: int) -> None:
        c = self.cfg
        self._dwell += 1
        if raw == self.mode:
            self._pending, self._pending_count = None, 0
            return
        if raw == self._pending:
            self._pending_count += 1
        else:
            self._pending, self._pending_count = raw, 1
        if self._pending_count >= c.enter_frames[raw] and self._dwell >= c.min_dwell:
            self.mode, self._dwell = raw, 0
            self._pending, self._pending_count = None, 0

    # ------------------------------------------------------------------ #
    def process_frame(self, frame: np.ndarray) -> np.ndarray:
        c = self.cfg
        frame = np.asarray(frame, dtype=np.float32)
        if frame.shape != (HOP,):
            raise ValueError(f"adaptive: expected {HOP} samples, got {frame.shape}")

        # Wiener always runs: it tracks the noise PSD and supplies the features.
        y_w = self._d_wiener.process(self.wiener.process_frame(frame))
        level_db, noise_db, snr_db, flux = self._features(frame)

        # VAD with hangover
        if snr_db > c.vad_snr_db and level_db > c.silence_db:
            self._hang = c.vad_hangover
        elif self._hang > 0:
            self._hang -= 1
        vad = self._hang > 0

        # Non-stationarity: peak-hold smoothed flux + Schmitt trigger
        self._flux_ema = flux if flux > self._flux_ema else \
            c.flux_release * self._flux_ema + (1.0 - c.flux_release) * flux
        if self._flux_ema > c.flux_hi:
            self._nonstat = True
        elif self._flux_ema < c.flux_lo:
            self._nonstat = False

        raw = self._decide(level_db, noise_db, snr_db)
        self._update_mode(raw)

        # Branch outputs ------------------------------------------------
        armed = self._flux_ema > c.rnn_arm_ratio * c.flux_hi
        need_rnn = raw == RNNOISE or self.mode == RNNOISE or self._w[RNNOISE] > 1e-3 or armed
        if need_rnn:
            y_r = self._d_rnn.process(self.rnn.process_frame(frame))
        else:
            y_r = None
        y_b_raw = self._d_bypass.process(frame)
        g_target = 1.0 if vad else 10.0 ** (-c.light_atten_db / 20.0)
        g_new = self._g_bypass + (1.0 - c.gain_smooth) * (g_target - self._g_bypass)
        y_b = y_b_raw * (self._g_bypass + (g_new - self._g_bypass) * self._lin)
        self._g_bypass = g_new

        # Quality guardrail ---------------------------------------------
        lam_target = 0.0
        if y_r is not None and self.mode == RNNOISE and vad:
            e_r = float(np.sum(np.abs(sfft.rfft(y_r))[_GUARD_BINS] ** 2))
            e_w = float(np.sum(np.abs(sfft.rfft(y_w))[_GUARD_BINS] ** 2))
            r_db = 10.0 * np.log10((e_r + 1e-12) / (e_w + 1e-12))
            if r_db < -c.guard_db:
                lam_target = min(1.0, (-c.guard_db - r_db) / c.guard_db)
        self._lam = c.guard_smooth * self._lam + (1.0 - c.guard_smooth) * lam_target
        if self._lam < 1e-3:
            self._lam = 0.0

        # Mixing weights with slew limiting + raised-cosine per-sample crossfade
        target = np.zeros(3, np.float32)
        if self.mode == RNNOISE:
            target[WIENER], target[RNNOISE] = self._lam, 1.0 - self._lam
        else:
            target[self.mode] = 1.0
        step = 1.0 / max(1, c.crossfade_frames)
        w_new = self._w + np.clip(target - self._w, -step, step)
        w_new = (w_new / w_new.sum()).astype(np.float32)

        self._Y[BYPASS] = y_b
        self._Y[WIENER] = y_w
        self._Y[RNNOISE] = 0.0 if y_r is None else y_r
        if np.array_equal(w_new, self._w):
            out = w_new @ self._Y
        else:
            gains = self._w[:, None] + (w_new - self._w)[:, None] * self._ramp[None, :]
            out = np.sum(gains * self._Y, axis=0)
        self._w = w_new
        out = np.clip(out, -1.0, 1.0).astype(np.float32)

        lg = self.log
        lg["mode"].append(self.mode); lg["raw"].append(raw)
        lg["level_db"].append(level_db); lg["noise_db"].append(noise_db)
        lg["snr_db"].append(snr_db); lg["flux"].append(self._flux_ema)
        lg["vad"].append(bool(vad)); lg["lam"].append(self._lam); lg["rnn_ran"].append(bool(y_r is not None))
        return out

    # ------------------------------------------------------------------ #
    def _shift(self) -> int:
        return int(round(self.delay_samples / HOP))

    def timeline(self, n_samples: int) -> Dict[str, np.ndarray]:
        """
        Per-frame decision log aligned with the OUTPUT signal (the decision for the
        block that is delayed by D samples is shifted back by D/480 frames).
        """
        n_frames = int(np.ceil(n_samples / HOP))
        s = self._shift()
        out = {}
        for k, v in self.log.items():
            a = np.asarray(v)[s:s + n_frames]
            if len(a) < n_frames:
                a = np.concatenate([a, np.repeat(a[-1:], n_frames - len(a))]) if len(a) else np.zeros(n_frames, a.dtype)
            out[k] = a
        return out

    def mode_percentages(self, n_samples: int) -> Dict[str, float]:
        m = self.timeline(n_samples)["mode"]
        total = max(1, len(m))
        return {MODE_NAMES[k]: 100.0 * float(np.sum(m == k)) / total for k in (BYPASS, WIENER, RNNOISE)}


# --------------------------------------------------------------------------- #
def make_processor(mode: str, **kwargs):
    """Factory for the five benchmark modes."""
    if mode == "noisy":
        return PassthroughProcessor()
    if mode == "spectral_sub":
        return SpectralSubtraction(**kwargs)
    if mode == "wiener":
        return AdaptiveWiener(**kwargs)
    if mode == "rnnoise":
        from neural_baseline import RNNoiseProcessor
        return RNNoiseProcessor(**kwargs)
    if mode == "adaptive":
        return AdaptiveSwitcher(**kwargs)
    raise ValueError(f"Unknown mode '{mode}'. Choose from {MODES}")
