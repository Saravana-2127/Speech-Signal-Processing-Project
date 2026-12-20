"""
test_pipeline.py -- end-to-end verification on SYNTHETIC audio (no dataset download needed).

Run:   python test_pipeline.py        (exit code 0 = all checks passed)

Synthetic scenario (48 kHz, 7.5 s)
    0.0 - 3.0 s  speech-like harmonics + stationary white noise (SNR ~8 dB)     -> expect WIENER
    3.0 - 4.0 s  stationary noise only                                           -> expect WIENER
    4.0 - 6.5 s  speech + noise + typing clicks (non-stationary bursts)          -> expect RNNOISE
    6.5 - 7.5 s  near-silence (-85 dBFS)                                         -> expect BYPASS
"""
from __future__ import annotations

import sys
import tempfile
import traceback
from pathlib import Path

import numpy as np

from audio_utils import (EVAL_RATE, HOP, SAMPLE_RATE, DelayLine, chunk_frames, resample, save_wav,
                         stream_process, synth_speech_like)
from adaptive_switch import BYPASS, MODES, RNNOISE, WIENER, make_processor
from dsp_baselines import IdentitySTFT
from metrics import evaluate_pair, measure_peak_memory, si_sdr, snr_db, timing_stats

SEGMENTS = {"stationary": (0.8, 3.0), "noise_only": (3.2, 4.0), "nonstationary": (4.2, 6.4), "silence": (6.7, 7.5)}
_results = []
_cache = {}


# --------------------------------------------------------------------------- #
def build_scenario(seed: int = 0, sr: int = SAMPLE_RATE):
    rng = np.random.default_rng(seed)
    n = int(7.5 * sr)
    clean = synth_speech_like(7.5, sr=sr, seed=seed + 1, level_dbfs=-24.0)
    clean[int(3.0 * sr):int(4.0 * sr)] = 0.0
    clean[int(6.5 * sr):] = 0.0
    noise = np.zeros(n, np.float32)
    k = int(6.5 * sr)
    noise[:k] = 10 ** (-32 / 20) * rng.standard_normal(k)
    noise[k:] = 10 ** (-85 / 20) * rng.standard_normal(n - k)
    clicks = np.zeros(n, np.float32)
    t = int(4.1 * sr)
    while t < int(6.4 * sr):
        length = int(0.015 * sr)
        kk = np.arange(length)
        clicks[t:t + length] += (0.3 * np.exp(-kk / (0.003 * sr)) * rng.standard_normal(length)).astype(np.float32)
        t += int(rng.uniform(0.08, 0.2) * sr)
    noisy = np.clip(clean + noise + clicks, -0.95, 0.95).astype(np.float32)
    return clean.astype(np.float32), noisy


def scenario():
    if "s" not in _cache:
        _cache["s"] = build_scenario()
    return _cache["s"]


def run_mode(mode):
    """Run a mode once on the scenario and cache (processor, output, frame times)."""
    key = ("run", mode)
    if key not in _cache:
        _, noisy = scenario()
        proc = make_processor(mode)
        y, times = stream_process(proc, noisy)
        _cache[key] = (proc, y, times)
    return _cache[key]


def test(fn):
    def runner():
        try:
            msg = fn()
            _results.append((fn.__name__, True, msg or ""))
        except Exception as exc:                          # noqa: BLE001
            _results.append((fn.__name__, False, f"{type(exc).__name__}: {exc}\n{traceback.format_exc(limit=3)}"))
    runner.__name__ = fn.__name__
    return runner


# --------------------------------------------------------------------------- #
@test
def test_framing_and_alignment():
    x = np.arange(1000, dtype=np.float32) / 1000.0
    frames = chunk_frames(x)
    assert frames.shape == (3, HOP), frames.shape
    assert np.array_equal(frames.reshape(-1)[:1000], x) and not frames.reshape(-1)[1000:].any()
    d = DelayLine(700)
    out = np.concatenate([d.process(f) for f in frames])
    assert np.array_equal(out[700:1000], x[:300]) and not out[:700].any()
    # unity-gain STFT must reconstruct the input exactly (PR + delay compensation)
    sig = synth_speech_like(2.0, seed=4)
    y, _ = stream_process(IdentitySTFT(), sig)
    err = float(np.max(np.abs(y - sig)))
    assert err < 1e-5, f"STFT reconstruction error {err}"
    # odd length (not a multiple of 480) must be preserved exactly
    y2, _ = stream_process(IdentitySTFT(), sig[:48_123])
    assert len(y2) == 48_123
    return f"STFT reconstruction error {err:.1e}"


@test
def test_all_modes_length_finite_clipping_and_improvement():
    clean, noisy = scenario()
    base_sisdr, base_snr = si_sdr(clean, noisy), snr_db(clean, noisy)
    lines = [f"noisy: SI-SDR {base_sisdr:.2f} dB, SNR {base_snr:.2f} dB"]
    noise_only = slice(int(3.2 * SAMPLE_RATE), int(4.0 * SAMPLE_RATE))
    for mode in MODES:
        proc, y, _ = run_mode(mode)
        assert y.shape == noisy.shape, f"{mode}: length {y.shape} != {noisy.shape}"
        assert y.dtype == np.float32, f"{mode}: dtype {y.dtype}"
        assert np.isfinite(y).all(), f"{mode}: NaN/Inf in output"
        assert np.max(np.abs(y)) <= 1.0, f"{mode}: output exceeds [-1, 1]"
        assert not np.any(np.abs(y) >= 0.9999), f"{mode}: clipping distortion"
        s, n = si_sdr(clean, y), snr_db(clean, y)
        lines.append(f"{mode:13s}: SI-SDR {s:6.2f} dB ({s - base_sisdr:+.2f})  SNR {n:6.2f} dB ({n - base_snr:+.2f})")
        if mode == "noisy":
            assert abs(s - base_sisdr) < 1e-6, "noisy mode must be the identity"
        elif mode == "rnnoise":
            # a pretrained model may treat a *synthetic* vowel generator as noise, so accept either
            # a better SI-SDR or at least 6 dB of attenuation of the noise-only segment.
            att = 10 * np.log10(np.mean(noisy[noise_only] ** 2) / (np.mean(y[noise_only] ** 2) + 1e-12))
            assert s > base_sisdr or att >= 6.0, f"rnnoise: no improvement (dSI-SDR {s - base_sisdr:.2f}, noise att {att:.1f} dB)"
            lines[-1] += f"  [noise-only segment attenuated {att:.1f} dB]"
        else:
            assert s > base_sisdr, f"{mode}: SI-SDR did not improve ({s:.2f} <= {base_sisdr:.2f})"
            assert n > base_snr, f"{mode}: SNR did not improve ({n:.2f} <= {base_snr:.2f})"
    return "\n      ".join(lines)


@test
def test_adaptive_switches_modes():
    clean, noisy = scenario()
    proc, y, _ = run_mode("adaptive")
    tl = proc.timeline(len(noisy))
    modes = tl["mode"]
    frac = lambda seg, m: float(np.mean(modes[int(SEGMENTS[seg][0] * 100):int(SEGMENTS[seg][1] * 100)] == m))
    f_sil, f_sta, f_noi, f_non = frac("silence", BYPASS), frac("stationary", WIENER), frac("noise_only", WIENER), frac("nonstationary", RNNOISE)
    assert f_sil >= 0.8, f"silence -> BYPASS only {f_sil:.0%}"
    assert f_sta >= 0.8, f"stationary speech+noise -> WIENER only {f_sta:.0%}"
    assert f_noi >= 0.8, f"stationary noise-only -> WIENER only {f_noi:.0%}"
    assert f_non >= 0.6, f"non-stationary bursts -> RNNOISE only {f_non:.0%}"
    assert len(set(modes.tolist())) == 3, "controller did not use all three modes"
    switches = int(np.sum(np.diff(modes) != 0))
    assert 3 <= switches <= 25, f"{switches} mode switches (hysteresis should prevent flicker)"
    pct = proc.mode_percentages(len(noisy))
    assert abs(sum(pct.values()) - 100.0) < 1e-6
    # crossfading: no click at a mode change -> max sample-to-sample jump stays near the signal's own
    jump_out, jump_in = float(np.max(np.abs(np.diff(y)))), float(np.max(np.abs(np.diff(noisy))))
    assert jump_out <= jump_in + 1e-6, f"discontinuity in adaptive output ({jump_out:.3f} > {jump_in:.3f})"
    return (f"silence->bypass {f_sil:.0%}, stationary->wiener {f_sta:.0%}, noise-only->wiener {f_noi:.0%}, "
            f"bursts->rnnoise {f_non:.0%}; {switches} switches; usage {', '.join(f'{k} {v:.1f}%' for k, v in pct.items())}")


@test
def test_rnnoise_wrapper_delay():
    from neural_baseline import RNNoiseProcessor
    rn = RNNoiseProcessor()
    lag = rn.measure_delay()
    assert 0 <= lag <= 4 * HOP
    return (f"API '{rn.api}', measured lag {lag} samples"
            + ("" if lag == rn.delay_samples else f"  (WARNING: pipeline assumes {rn.delay_samples}; use --calibrate-rnnoise)"))


@test
def test_metrics_and_speed():
    clean, noisy = scenario()
    lines = []
    for mode in MODES:
        proc, y, times = run_mode(mode)
        ts = timing_stats(times, len(noisy))
        assert ts["rtf"] < 1.0, f"{mode}: RTF {ts['rtf']:.3f} >= 1"
        assert ts["frame_latency_ms"] < 10.0, f"{mode}: mean frame latency {ts['frame_latency_ms']:.2f} ms exceeds the 10 ms hop"
        assert proc.algorithmic_delay_ms >= 0
        q = evaluate_pair(clean, SAMPLE_RATE, y, SAMPLE_RATE)
        assert np.isfinite(q["pesq"]) and 1.0 <= q["pesq"] <= 4.7, f"{mode}: PESQ {q['pesq']}"
        assert np.isfinite(q["stoi"]) and 0.0 <= q["stoi"] <= 1.0, f"{mode}: STOI {q['stoi']}"
        assert np.isfinite(q["si_sdr"]), f"{mode}: SI-SDR {q['si_sdr']}"
        mem = measure_peak_memory(lambda m=mode: make_processor(m), noisy, max_seconds=2.0)
        assert mem["peak_mem_mb"] > 0 and np.isfinite(mem["rss_delta_mb"]), f"{mode}: memory {mem}"
        lines.append(f"{mode:13s} PESQ {q['pesq']:.2f} STOI {q['stoi']:.3f} SI-SDR {q['si_sdr']:6.2f} | RTF {ts['rtf']:.4f} "
                     f"| frame {ts['frame_latency_ms']:.3f} ms | algo {proc.algorithmic_delay_ms:.0f} ms "
                     f"| mem {mem['peak_mem_mb']:.2f} MB (RSS +{mem['rss_delta_mb']:.1f})")
    # resampling happens only in metrics: 48 kHz -> 16 kHz gives exactly len/3 samples
    assert len(resample(noisy, SAMPLE_RATE, EVAL_RATE)) == len(noisy) // 3
    return "\n      ".join(lines)


@test
def test_plots_and_benchmark_cli():
    import plot_results
    import run_benchmark
    clean, noisy = scenario()
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        # (a) the three plot functions straight from in-memory results
        sigs = {m: run_mode(m)[1] for m in ("wiener", "rnnoise", "adaptive")}
        sigs["noisy"] = noisy
        proc = run_mode("adaptive")[0]
        rows = [{"mode": m, "pesq": 2.0 + i * 0.3, "stoi": 0.8 + i * 0.03, "e2e_latency_ms": 20.0 * (m != "noisy") + i}
                for i, m in enumerate(MODES)]
        p1 = plot_results.plot_latency_scatter(rows, td / "p" / "a.png")
        p2 = plot_results.plot_spectrograms(sigs, td / "p" / "b.png")
        p3 = plot_results.plot_mode_timeline(noisy, sigs["adaptive"], proc.timeline(len(noisy))["mode"], td / "p" / "c.png")
        for p in (p1, p2, p3):
            assert p.exists() and p.stat().st_size > 5_000, f"plot missing/empty: {p}"

        # (b) full CLI on a tiny VoiceBank-style dataset (16 kHz, clean/ + noisy/)
        (td / "ds" / "clean").mkdir(parents=True)
        (td / "ds" / "noisy").mkdir(parents=True)
        rng = np.random.default_rng(3)
        for i in range(3):
            c = resample(synth_speech_like(3.0, seed=10 + i, level_dbfs=-24.0), SAMPLE_RATE, EVAL_RATE)
            n = np.clip(c + 10 ** (-30 / 20) * rng.standard_normal(len(c)), -0.95, 0.95).astype(np.float32)
            save_wav(td / "ds" / "clean" / f"p{i}.wav", c, EVAL_RATE)
            save_wav(td / "ds" / "noisy" / f"p{i}.wav", n, EVAL_RATE)
        rc = run_benchmark.main(["--dataset-dir", str(td / "ds"), "--max-files", "2", "--out-dir", str(td / "res"),
                                 "--mem-seconds", "2", "--save-audio-files", "1"])
        assert rc == 0
        for name in ("summary.csv", "summary.md", "per_file.csv", "plots/quality_vs_latency.png",
                     "plots/spectrograms.png", "plots/adaptive_timeline.png"):
            f = td / "res" / name
            assert f.exists() and f.stat().st_size > 0, f"missing output {name}"
        assert len((td / "res" / "summary.csv").read_text().strip().splitlines()) == 1 + len(MODES)
        # (c) regenerate plots from disk, then custom-wav mode
        assert len(plot_results.generate_all(td / "res")) == 3
        save_wav(td / "meeting.wav", noisy, SAMPLE_RATE)
        rc = run_benchmark.main(["--custom-wav", str(td / "meeting.wav"), "--out-dir", str(td / "res2"), "--mem-seconds", "2"])
        assert rc == 0 and (td / "res2" / "plots" / "adaptive_timeline.png").exists()
    return "3 plots, dataset CLI (summary.csv/.md, per_file.csv) and custom-wav CLI all OK"


# --------------------------------------------------------------------------- #
def main() -> int:
    print(f"Running end-to-end checks on synthetic audio ({SAMPLE_RATE} Hz, {HOP}-sample hops)\n")
    for t in (test_framing_and_alignment, test_all_modes_length_finite_clipping_and_improvement,
              test_adaptive_switches_modes, test_rnnoise_wrapper_delay, test_metrics_and_speed,
              test_plots_and_benchmark_cli):
        t()
        name, passed, msg = _results[-1]
        print(f"[{'PASS' if passed else 'FAIL'}] {name}")
        if msg:
            print("      " + msg.replace("\n", "\n      ") if not passed else "      " + msg)
    failed = [r for r in _results if not r[1]]
    print(f"\n{len(_results) - len(failed)}/{len(_results)} checks passed, {len(failed)} error(s)")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
