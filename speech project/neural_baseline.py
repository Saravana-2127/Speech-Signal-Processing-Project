"""
neural_baseline.py -- robust wrapper around the pretrained RNNoise model (pyrnnoise).

pyrnnoise releases differ in their API.  This wrapper inspects the installed
package at run time and adapts to whichever of these it finds:

    RNNoise.denoise_chunk(int16 array[, partial])  -> generator of (speech_prob, frame)
    RNNoise.process_frame(int16 array | bytes)     -> frame | (speech_prob, frame)
    RNNoise.denoise_frame(...)                     -> same as process_frame

Scaling:  float32 [-1, 1]  ->  int16 (x * 32767)  ->  RNNoise  ->  float32 (/ 32768)
Framing:  exactly 480 samples (10 ms @ 48 kHz) per call.
Delay:    RNNoise overlap-adds 20 ms windows with a 10 ms hop, so its output lags
          the input by one hop (480 samples).  `delay_samples` carries that value
          and can be measured with `measure_delay()`.
"""
from __future__ import annotations

import inspect
from typing import List, Optional

import numpy as np
from scipy import fft as sfft

from audio_utils import HOP, SAMPLE_RATE, synth_speech_like

_API_PREFERENCE = ("denoise_chunk", "process_frame", "denoise_frame", "process_chunk")

_INSTALL_HINT = (
    "Install it with:  pip install pyrnnoise\n"
    "  * If no wheel exists for your platform/Python, install a C compiler and cmake "
    "first (pip install cmake), then retry.\n"
    "  * Then run:  python verify_env.py   (prints the pyrnnoise API that was found)."
)


class RNNoiseUnavailableError(RuntimeError):
    """pyrnnoise is missing or its API is not supported."""


def _import_rnnoise_class():
    try:
        import pyrnnoise  # noqa: F401
    except ImportError as exc:
        raise RNNoiseUnavailableError(f"The 'pyrnnoise' package is not installed ({exc}).\n{_INSTALL_HINT}") from exc
    import pyrnnoise as pkg
    cls = getattr(pkg, "RNNoise", None)
    if cls is None:
        try:
            from pyrnnoise.rnnoise import RNNoise as cls  # type: ignore
        except Exception:
            cls = None
    if cls is None:
        for attr in dir(pkg):
            obj = getattr(pkg, attr)
            if inspect.isclass(obj) and "rnnoise" in attr.lower():
                cls = obj
                break
    if cls is None:
        raise RNNoiseUnavailableError(
            "pyrnnoise is installed but exposes no RNNoise class. "
            f"Public names found: {[a for a in dir(pkg) if not a.startswith('_')]}.\n{_INSTALL_HINT}"
        )
    return cls


def _instantiate(cls, sample_rate: int):
    errors = []
    for args, kwargs in (((), {"sample_rate": sample_rate}), ((sample_rate,), {}), ((), {})):
        try:
            return cls(*args, **kwargs)
        except TypeError as exc:
            errors.append(f"RNNoise(*{args}, **{kwargs}) -> {exc}")
    raise RNNoiseUnavailableError("Could not construct pyrnnoise.RNNoise:\n  " + "\n  ".join(errors))


def describe_api() -> List[str]:
    """Human-readable description of the installed pyrnnoise API (used by verify_env.py)."""
    lines: List[str] = []
    cls = _import_rnnoise_class()
    try:
        from importlib.metadata import version
        lines.append(f"pyrnnoise version : {version('pyrnnoise')}")
    except Exception:
        lines.append("pyrnnoise version : unknown")
    lines.append(f"class             : {cls.__module__}.{cls.__name__}")
    try:
        lines.append(f"__init__          : {inspect.signature(cls.__init__)}")
    except (TypeError, ValueError):
        pass
    for name in sorted(n for n in dir(cls) if not n.startswith("_")):
        member = getattr(cls, name)
        if callable(member):
            try:
                sig = str(inspect.signature(member))
            except (TypeError, ValueError):
                sig = "(...)"
            mark = "  <-- used" if name in _API_PREFERENCE else ""
            lines.append(f"  method {name}{sig}{mark}")
    return lines


class RNNoiseProcessor:
    """Streaming RNNoise: 480 float32 samples in -> 480 float32 samples out."""
    name = "rnnoise"

    def __init__(self, sample_rate: int = SAMPLE_RATE, delay_samples: int = HOP,
                 output_scale: Optional[float] = None):
        if sample_rate != SAMPLE_RATE:
            raise ValueError("RNNoise path runs natively at 48 kHz")
        self.sample_rate = int(sample_rate)
        self.delay_samples = int(delay_samples)
        self.output_scale = output_scale          # only for float outputs; None -> int16-scale assumed
        self._cls = _import_rnnoise_class()
        self._rn = None
        self._fn = None
        self.api = None
        self._params: List[str] = []
        self._shape_idx = 0
        self._use_bytes = False
        self._fifo = np.zeros(0, np.float32)
        self.underruns = 0
        self.last_speech_prob: Optional[float] = None
        self._create()

    # -------------------------------------------------------------------- #
    @property
    def algorithmic_delay_ms(self) -> float:
        """10 ms frame buffering + inherent output lag."""
        return (HOP + self.delay_samples) / self.sample_rate * 1000.0

    def _create(self) -> None:
        self._rn = _instantiate(self._cls, self.sample_rate)
        for name in _API_PREFERENCE:
            fn = getattr(self._rn, name, None)
            if callable(fn):
                self._fn, self.api = fn, name
                try:
                    self._params = list(inspect.signature(fn).parameters)
                except (TypeError, ValueError):
                    self._params = []
                return
        public = [n for n in dir(self._rn) if not n.startswith("_")]
        raise RNNoiseUnavailableError(
            "Installed pyrnnoise has none of the supported frame methods "
            f"{_API_PREFERENCE}. Public attributes found: {public}.\n"
            "Run `python verify_env.py` and adapt RNNoiseProcessor._run_* if your version differs.\n"
            + _INSTALL_HINT
        )

    def reset(self) -> None:
        """Fresh network state (new RNNoise instance)."""
        self._create()
        self._fifo = np.zeros(0, np.float32)
        self.underruns = 0
        self.last_speech_prob = None

    # -------------------------------------------------------------------- #
    def _to_float(self, frame) -> np.ndarray:
        a = np.asarray(frame).reshape(-1)
        if np.issubdtype(a.dtype, np.integer):
            return a.astype(np.float32) / 32768.0
        scale = self.output_scale if self.output_scale is not None else 1.0 / 32768.0
        return a.astype(np.float32) * np.float32(scale)

    def _split(self, item):
        """Return (speech_prob or None, frame) from whatever the API yielded."""
        if isinstance(item, (tuple, list)) and len(item) == 2:
            a, b = item
            if np.size(a) > 1:
                return (None if np.size(b) == 0 else float(np.mean(b))), a
            return (None if np.size(a) == 0 else float(np.mean(a))), b
        return None, item

    def _run_chunk(self, pcm: np.ndarray) -> List[np.ndarray]:
        shapes = (pcm[None, :], pcm)
        last_exc: Optional[Exception] = None
        for k in range(len(shapes)):
            idx = (self._shape_idx + k) % len(shapes)
            try:
                frames = []
                for item in self._fn(shapes[idx]):
                    prob, fr = self._split(item)
                    if prob is not None:
                        self.last_speech_prob = prob
                    frames.append(self._to_float(fr))
                self._shape_idx = idx
                return frames
            except (ValueError, TypeError, AssertionError, IndexError) as exc:
                last_exc = exc
        raise RNNoiseUnavailableError(f"pyrnnoise.{self.api} rejected both (1,480) and (480,) inputs: {last_exc}")

    def _run_frame(self, pcm: np.ndarray) -> List[np.ndarray]:
        attempts = (pcm.tobytes(), pcm) if self._use_bytes else (pcm, pcm.tobytes())
        last_exc: Optional[Exception] = None
        for arg in attempts:
            try:
                res = self._fn(arg)
            except (ValueError, TypeError, AssertionError) as exc:
                last_exc = exc
                continue
            self._use_bytes = isinstance(arg, (bytes, bytearray))
            prob, fr = self._split(res)
            if prob is not None:
                self.last_speech_prob = prob
            if isinstance(fr, (bytes, bytearray)):
                fr = np.frombuffer(fr, dtype=np.int16)
            return [self._to_float(fr)]
        raise RNNoiseUnavailableError(f"pyrnnoise.{self.api} rejected int16 array and bytes input: {last_exc}")

    def process_frame(self, frame: np.ndarray) -> np.ndarray:
        frame = np.asarray(frame, dtype=np.float32)
        if frame.shape != (HOP,):
            raise ValueError(f"rnnoise: expected {HOP} samples, got {frame.shape}")
        pcm = np.rint(np.clip(frame, -1.0, 1.0) * 32767.0).astype(np.int16)
        outs = self._run_chunk(pcm) if self.api in ("denoise_chunk", "process_chunk") else self._run_frame(pcm)
        if outs:
            self._fifo = np.concatenate([self._fifo] + outs)
        if len(self._fifo) >= HOP:
            out, self._fifo = self._fifo[:HOP].copy(), self._fifo[HOP:]
        else:
            out = np.zeros(HOP, np.float32)          # start-up: library still buffering
            self.underruns += 1
        np.clip(out, -1.0, 1.0, out=out)
        return out

    # -------------------------------------------------------------------- #
    def measure_delay(self, seconds: float = 3.0, max_lag: int = 4 * HOP) -> int:
        """
        Estimate the input->output lag (samples) by cross-correlating a synthetic
        voiced signal (+ noise) with RNNoise's output.  Leaves the processor reset.
        """
        rng = np.random.default_rng(7)
        x = synth_speech_like(seconds, seed=3, level_dbfs=-22.0)
        x = x + (10 ** (-32.0 / 20.0)) * rng.standard_normal(len(x)).astype(np.float32)
        x = np.clip(x, -1.0, 1.0).astype(np.float32)
        n_frames = len(x) // HOP
        self.reset()
        y = np.concatenate([self.process_frame(x[i * HOP:(i + 1) * HOP]) for i in range(n_frames)])
        self.reset()
        xs = x[: n_frames * HOP]
        n = 1 << int(np.ceil(np.log2(len(xs) + max_lag)))
        r = sfft.irfft(sfft.rfft(y, n) * np.conj(sfft.rfft(xs, n)), n)
        return int(np.argmax(r[: max_lag + 1]))

    def calibrate_delay(self) -> int:
        """Measure and adopt the real lag (opt-in via run_benchmark --calibrate-rnnoise)."""
        self.delay_samples = self.measure_delay()
        return self.delay_samples
