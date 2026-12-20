"""
plot_results.py -- three publication-ready figures (PNG, 200 dpi) in results/plots/:

  1. quality_vs_latency.png : PESQ and STOI vs end-to-end latency (algorithmic delay + compute)
  2. spectrograms.png       : 4-way spectrogram comparison (noisy / wiener / rnnoise / adaptive)
  3. adaptive_timeline.png  : adaptive mode-switching timeline over the waveform

CLI:  python plot_results.py --results-dir results
(run_benchmark.py calls the same functions automatically.)
"""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, Optional, Sequence

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch
from scipy.signal import stft

from audio_utils import HOP, SAMPLE_RATE, load_wav
from metrics import read_csv_rows

MODE_COLORS = {"noisy": "#7f7f7f", "spectral_sub": "#ff7f0e", "wiener": "#1f77b4",
               "rnnoise": "#2ca02c", "adaptive": "#d62728"}
TIMELINE_COLORS = {0: "#bdbdbd", 1: "#6baed6", 2: "#74c476"}
TIMELINE_LABELS = {0: "Bypass / light attenuation", 1: "Adaptive Wiener", 2: "RNNoise"}
DPI = 200


def plot_latency_scatter(summary_rows: Sequence[dict], path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), constrained_layout=True)
    for ax, key, label in ((axes[0], "pesq", "PESQ (wideband, 16 kHz)"), (axes[1], "stoi", "STOI (16 kHz)")):
        for r in summary_rows:
            x, y = r.get("e2e_latency_ms", np.nan), r.get(key, np.nan)
            if not (np.isfinite(x) and np.isfinite(y)):
                continue
            m = r["mode"]
            ax.scatter(x, y, s=130 if m == "adaptive" else 85, color=MODE_COLORS.get(m, "k"),
                       marker="*" if m == "adaptive" else "o", edgecolor="black", linewidth=0.6, zorder=3)
            ax.annotate(m, (x, y), textcoords="offset points", xytext=(7, 6), fontsize=9)
        ax.set_xlabel("End-to-end latency (ms) = algorithmic delay + mean frame compute")
        ax.set_ylabel(label)
        ax.grid(alpha=0.3)
        ax.margins(x=0.15, y=0.15)
    fig.suptitle("Quality vs latency (48 kHz streaming, 10 ms hop)")
    fig.savefig(path, dpi=DPI)
    plt.close(fig)
    return path


def plot_spectrograms(signals: Dict[str, np.ndarray], path, sr: int = SAMPLE_RATE, fmax: float = 8000.0,
                      titles: Optional[Dict[str, str]] = None) -> Path:
    """2x2 spectrogram grid. `signals` needs keys noisy, wiener, rnnoise, adaptive."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    order = ["noisy", "wiener", "rnnoise", "adaptive"]
    missing = [k for k in order if k not in signals]
    if missing:
        raise KeyError(f"plot_spectrograms needs signals {order}; missing {missing}")
    specs = {}
    for k in order:
        f, t, Z = stft(signals[k], fs=sr, nperseg=1024, noverlap=768, boundary=None)
        specs[k] = (f, t, 20 * np.log10(np.abs(Z) + 1e-8))
    vmax = max(s[2].max() for s in specs.values())
    fig, axes = plt.subplots(2, 2, figsize=(12, 7), sharex=True, sharey=True, constrained_layout=True)
    im = None
    for ax, k in zip(axes.ravel(), order):
        f, t, S = specs[k]
        sel = f <= fmax
        im = ax.pcolormesh(t, f[sel] / 1000.0, S[sel], vmin=vmax - 90, vmax=vmax, shading="auto", cmap="magma")
        ax.set_title((titles or {}).get(k, k))
    for ax in axes[1]:
        ax.set_xlabel("Time (s)")
    for ax in axes[:, 0]:
        ax.set_ylabel("Frequency (kHz)")
    fig.colorbar(im, ax=axes, label="Magnitude (dB)", shrink=0.9)
    fig.savefig(path, dpi=DPI)
    plt.close(fig)
    return path


def plot_mode_timeline(noisy: np.ndarray, enhanced: np.ndarray, modes: np.ndarray, path,
                       sr: int = SAMPLE_RATE, hop: int = HOP) -> Path:
    """Waveform (noisy grey, adaptive output blue) with background shaded by the active engine."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    modes = np.asarray(modes).astype(int)
    n = len(noisy)
    t = np.arange(n) / sr
    fig, (ax, ax2) = plt.subplots(2, 1, figsize=(12, 5.5), sharex=True, height_ratios=[3, 1], constrained_layout=True)
    ax.plot(t, noisy, color="#8c8c8c", lw=0.5, label="noisy input")
    ax.plot(t[: len(enhanced)], enhanced, color="#08306b", lw=0.5, label="adaptive output")
    start = 0
    for i in range(1, len(modes) + 1):
        if i == len(modes) or modes[i] != modes[start]:
            t0, t1 = start * hop / sr, min(i * hop, n) / sr
            for a in (ax, ax2):
                a.axvspan(t0, t1, color=TIMELINE_COLORS[int(modes[start])], alpha=0.35, lw=0)
            start = i
    ax.set_ylabel("Amplitude")
    ax.set_title("Adaptive quality-aware switching timeline")
    handles = [Patch(color=TIMELINE_COLORS[k], alpha=0.5, label=TIMELINE_LABELS[k]) for k in (0, 1, 2)]
    h2, l2 = ax.get_legend_handles_labels()
    ax.legend(handles=h2 + handles, loc="upper right", ncol=2, fontsize=8)
    tt = (np.arange(len(modes)) * hop) / sr
    ax2.step(tt, modes, where="post", color="black", lw=1.0)
    ax2.set_yticks([0, 1, 2])
    ax2.set_yticklabels(["Bypass", "Wiener", "RNNoise"])
    ax2.set_ylim(-0.4, 2.4)
    ax2.set_xlabel("Time (s)")
    ax2.set_ylabel("Mode")
    ax2.grid(alpha=0.3)
    fig.savefig(path, dpi=DPI)
    plt.close(fig)
    return path


def generate_all(results_dir, summary_rows: Optional[Sequence[dict]] = None, example: Optional[dict] = None) -> Dict[str, Path]:
    """
    Make the three plots.  `summary_rows` / `example` are taken from disk when omitted:
        results/summary.csv
        results/example.npz   (noisy, wiener, rnnoise, adaptive, modes, name)  written by run_benchmark
    """
    results_dir = Path(results_dir)
    plots = results_dir / "plots"
    out: Dict[str, Path] = {}
    if summary_rows is None:
        csv_path = results_dir / "summary.csv"
        if not csv_path.exists():
            raise FileNotFoundError(f"{csv_path} not found - run run_benchmark.py first")
        summary_rows = read_csv_rows(csv_path)
    out["latency"] = plot_latency_scatter(summary_rows, plots / "quality_vs_latency.png")
    if example is None:
        npz = results_dir / "example.npz"
        if not npz.exists():
            raise FileNotFoundError(f"{npz} not found - run run_benchmark.py first")
        with np.load(npz) as z:
            example = {k: z[k] for k in z.files}
    sigs = {k: example[k] for k in ("noisy", "wiener", "rnnoise", "adaptive")}
    out["spectrograms"] = plot_spectrograms(sigs, plots / "spectrograms.png", titles=example.get("titles"))
    out["timeline"] = plot_mode_timeline(example["noisy"], example["adaptive"], example["modes"],
                                         plots / "adaptive_timeline.png")
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Generate the three result plots from a results directory")
    ap.add_argument("--results-dir", default="results")
    args = ap.parse_args(argv)
    for name, p in generate_all(args.results_dir).items():
        print(f"wrote {p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
