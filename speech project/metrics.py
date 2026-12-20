"""
metrics.py -- quality, speed and memory metrics plus CSV / Markdown export.

* PESQ (wideband, P.862.2) and STOI are computed at 16 kHz.  The 48 kHz pipeline
  outputs are resampled to 16 kHz HERE (and only here).
* SI-SDR: plain NumPy implementation.
* RTF = processing_time / audio_duration  (only `process_frame` calls are timed).
* Frame latency = mean / p95 / max wall-clock time of one 10 ms frame.
* Algorithmic delay = frame buffering + look-ahead of the algorithm (processor attribute).
* Peak memory: tracemalloc peak (Python + NumPy allocations) and psutil RSS growth
  (also sees native allocations such as the RNNoise model).
"""
from __future__ import annotations

import csv
import gc
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Sequence

import numpy as np

from audio_utils import EVAL_RATE, SAMPLE_RATE, assert_finite, resample, stream_process


# --------------------------------------------------------------------------- #
# Quality metrics
# --------------------------------------------------------------------------- #
def si_sdr(reference: np.ndarray, estimate: np.ndarray, eps: float = 1e-12) -> float:
    """Scale-invariant SDR in dB (Le Roux et al., 2019)."""
    ref = np.asarray(reference, dtype=np.float64)
    est = np.asarray(estimate, dtype=np.float64)
    n = min(len(ref), len(est))
    ref, est = ref[:n], est[:n]
    alpha = float(np.dot(est, ref)) / (float(np.dot(ref, ref)) + eps)
    target = alpha * ref
    noise = est - target
    return float(10.0 * np.log10((np.dot(target, target) + eps) / (np.dot(noise, noise) + eps)))


def snr_db(reference: np.ndarray, estimate: np.ndarray, eps: float = 1e-12) -> float:
    """Plain (scale-sensitive) SNR in dB."""
    ref = np.asarray(reference, dtype=np.float64)
    est = np.asarray(estimate, dtype=np.float64)
    n = min(len(ref), len(est))
    err = est[:n] - ref[:n]
    return float(10.0 * np.log10((np.dot(ref[:n], ref[:n]) + eps) / (np.dot(err, err) + eps)))


def pesq_wb(clean_16k: np.ndarray, enhanced_16k: np.ndarray) -> float:
    """Wideband PESQ at 16 kHz. Returns NaN when PESQ cannot score the pair."""
    try:
        from pesq import pesq
    except ImportError as exc:
        raise ImportError("The 'pesq' package is required for PESQ (see requirements.txt for build-tool notes): "
                          f"{exc}") from exc
    n = min(len(clean_16k), len(enhanced_16k))
    try:
        return float(pesq(EVAL_RATE, np.asarray(clean_16k[:n], np.float64),
                          np.asarray(enhanced_16k[:n], np.float64), "wb"))
    except Exception:                       # e.g. NoUtterancesError on non-speech clips
        return float("nan")


def stoi_16k(clean_16k: np.ndarray, enhanced_16k: np.ndarray) -> float:
    try:
        from pystoi import stoi
    except ImportError as exc:
        raise ImportError(f"The 'pystoi' package is required for STOI: {exc}") from exc
    n = min(len(clean_16k), len(enhanced_16k))
    return float(stoi(np.asarray(clean_16k[:n], np.float64), np.asarray(enhanced_16k[:n], np.float64),
                      EVAL_RATE, extended=False))


def evaluate_pair(clean: np.ndarray, sr_clean: int, enhanced: np.ndarray, sr_enh: int = SAMPLE_RATE) -> Dict[str, float]:
    """
    PESQ / STOI / SI-SDR / SNR of `enhanced` against `clean`.  Both signals are brought to
    16 kHz first (the 48 kHz pipeline output is resampled here, nowhere else).
    """
    c16 = resample(clean, sr_clean, EVAL_RATE)
    e16 = resample(enhanced, sr_enh, EVAL_RATE)
    n = min(len(c16), len(e16))
    c16, e16 = c16[:n], e16[:n]
    assert_finite(c16, "clean@16k")
    assert_finite(e16, "enhanced@16k")
    return {"pesq": pesq_wb(c16, e16), "stoi": stoi_16k(c16, e16),
            "si_sdr": si_sdr(c16, e16), "snr": snr_db(c16, e16)}


# --------------------------------------------------------------------------- #
# Speed / memory
# --------------------------------------------------------------------------- #
def timing_stats(frame_times: np.ndarray, n_samples: int, sr: int = SAMPLE_RATE) -> Dict[str, float]:
    duration = n_samples / sr
    total = float(np.sum(frame_times))
    ms = frame_times * 1000.0
    return {"rtf": total / duration if duration > 0 else float("nan"),
            "frame_latency_ms": float(np.mean(ms)),
            "frame_latency_p95_ms": float(np.percentile(ms, 95)),
            "frame_latency_max_ms": float(np.max(ms)),
            "proc_time_s": total, "duration_s": duration}


def measure_peak_memory(factory: Callable[[], object], x: np.ndarray, max_seconds: float = 5.0) -> Dict[str, float]:
    """
    Build a fresh processor with `factory()` and stream up to `max_seconds` of `x` through
    it under tracemalloc.  Memory of a streaming processor is constant, so a short clip is
    representative.  (tracemalloc slows execution, so this pass is NEVER used for RTF.)
    """
    import tracemalloc
    import psutil
    proc = psutil.Process()
    gc.collect()
    rss0 = proc.memory_info().rss
    tracemalloc.start()
    try:
        processor = factory()
        seg = np.ascontiguousarray(x[: int(max_seconds * SAMPLE_RATE)], dtype=np.float32)
        stream_process(processor, seg)
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    rss1 = proc.memory_info().rss
    return {"peak_mem_mb": peak / 1e6, "rss_delta_mb": max(0.0, (rss1 - rss0) / 1e6)}


# --------------------------------------------------------------------------- #
# Aggregation / export
# --------------------------------------------------------------------------- #
SUMMARY_COLUMNS = [
    ("mode", "Mode"), ("n_files", "Files"), ("pesq", "PESQ"), ("stoi", "STOI"), ("si_sdr", "SI-SDR (dB)"),
    ("d_si_sdr", "dSI-SDR (dB)"), ("rtf", "RTF"), ("frame_latency_ms", "Frame lat. (ms)"),
    ("algorithmic_delay_ms", "Algo delay (ms)"), ("e2e_latency_ms", "E2E lat. (ms)"),
    ("peak_mem_mb", "Peak mem (MB)"), ("rss_delta_mb", "RSS delta (MB)"),
    ("bypass_pct", "Bypass %"), ("wiener_pct", "Wiener %"), ("rnnoise_pct", "RNNoise %"),
]


def summarize(per_file_rows: Sequence[dict], memory_by_mode: Dict[str, Dict[str, float]],
              modes: Iterable[str]) -> List[dict]:
    """Mean over files (NaN-aware) for each mode."""
    out = []
    numeric = ("pesq", "stoi", "si_sdr", "d_si_sdr", "rtf", "frame_latency_ms", "algorithmic_delay_ms",
               "bypass_pct", "wiener_pct", "rnnoise_pct")
    for mode in modes:
        rows = [r for r in per_file_rows if r["mode"] == mode]
        if not rows:
            continue
        s = {"mode": mode, "n_files": len(rows)}
        for k in numeric:
            vals = np.array([r.get(k, np.nan) for r in rows], dtype=float)
            s[k] = float(np.nanmean(vals)) if np.any(np.isfinite(vals)) else float("nan")
        s["e2e_latency_ms"] = s["algorithmic_delay_ms"] + s["frame_latency_ms"]
        mem = memory_by_mode.get(mode, {})
        s["peak_mem_mb"] = mem.get("peak_mem_mb", float("nan"))
        s["rss_delta_mb"] = mem.get("rss_delta_mb", float("nan"))
        out.append(s)
    return out


def _fmt(v) -> str:
    if isinstance(v, (int, np.integer)):
        return str(v)
    if isinstance(v, (float, np.floating)):
        if not np.isfinite(v):
            return "-"
        return f"{v:.4f}" if abs(v) < 1 else f"{v:.3f}"
    return str(v)


def write_csv(path, rows: Sequence[dict], fieldnames: Sequence[str]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(fieldnames), extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: ("" if (isinstance(r.get(k), float) and not np.isfinite(r.get(k))) else r.get(k, ""))
                        for k in fieldnames})


def write_markdown(path, rows: Sequence[dict], columns=SUMMARY_COLUMNS, title: str = "Benchmark summary") -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    keys = [c[0] for c in columns]
    lines = [f"# {title}", "",
             "| " + " | ".join(c[1] for c in columns) + " |",
             "|" + "|".join(["---"] * len(columns)) + "|"]
    for r in rows:
        lines.append("| " + " | ".join(_fmt(r.get(k, "")) for k in keys) + " |")
    lines += ["",
              "*RTF = processing time / audio duration (per-frame `process_frame` calls only, no disk I/O). "
              "E2E latency = algorithmic delay + mean per-frame compute time. "
              "Peak mem = tracemalloc peak (Python/NumPy) on a short clip; RSS delta also sees native allocations.*"]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def read_csv_rows(path) -> List[dict]:
    """Read a CSV written by write_csv, converting numeric fields back to float."""
    rows = []
    with open(path, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            row = {}
            for k, v in r.items():
                try:
                    row[k] = float(v) if v != "" else float("nan")
                except ValueError:
                    row[k] = v
            rows.append(row)
    return rows
