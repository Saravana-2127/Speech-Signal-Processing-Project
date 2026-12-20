"""
run_benchmark.py -- compare noisy / spectral_sub / wiener / rnnoise / adaptive on identical audio.

VoiceBank-DEMAND test set (clean/ + noisy/ with matching file names):
    python run_benchmark.py --dataset-dir /data/voicebank_demand_test --max-files 50
    python run_benchmark.py --dataset-dir /data/voicebank_demand_test              # all 824 files

A single recording (e.g. a meeting clip) -- runs every mode and plots the adaptive switcher:
    python run_benchmark.py --custom-wav meeting.wav
    python run_benchmark.py --custom-wav noisy.wav --clean-wav clean.wav            # + PESQ/STOI/SI-SDR

Outputs (in --out-dir, default results/):
    summary.csv  summary.md  per_file.csv  example.npz
    audio/<mode>/<name>.wav      (first --save-audio-files files)
    timelines/<name>.npz         (adaptive decisions, same files)
    plots/quality_vs_latency.png  plots/spectrograms.png  plots/adaptive_timeline.png
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

from audio_utils import (SAMPLE_RATE, find_pairs, load_wav, peak_normalize, resample,
                         save_wav, stream_process)
from adaptive_switch import MODES, make_processor
from metrics import (SUMMARY_COLUMNS, evaluate_pair, measure_peak_memory, summarize,
                     timing_stats, write_csv, write_markdown)
from neural_baseline import RNNoiseProcessor, RNNoiseUnavailableError

PER_FILE_COLUMNS = ["file", "mode", "pesq", "stoi", "si_sdr", "snr", "d_si_sdr", "rtf", "frame_latency_ms",
                    "frame_latency_p95_ms", "frame_latency_max_ms", "algorithmic_delay_ms",
                    "bypass_pct", "wiener_pct", "rnnoise_pct", "duration_s"]


def parse_args(argv=None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--dataset-dir", help="VoiceBank-DEMAND folder containing clean/ and noisy/")
    src.add_argument("--custom-wav", help="single noisy recording to process")
    ap.add_argument("--clean-wav", help="optional clean reference for --custom-wav")
    ap.add_argument("--max-files", type=int, default=None, help="limit the number of files (default: all)")
    ap.add_argument("--modes", nargs="+", default=list(MODES), choices=MODES)
    ap.add_argument("--out-dir", default="results")
    ap.add_argument("--save-audio-files", type=int, default=5, help="save enhanced WAVs for the first N files")
    ap.add_argument("--mem-seconds", type=float, default=5.0, help="seconds of audio for the memory pass")
    ap.add_argument("--calibrate-rnnoise", action="store_true",
                    help="measure RNNoise's real input->output lag instead of assuming 480 samples")
    ap.add_argument("--no-normalize", action="store_true", help="(--custom-wav) skip peak normalisation to 0.9")
    ap.add_argument("--no-plots", action="store_true")
    return ap.parse_args(argv)


def build_factories(modes: List[str], calibrate: bool) -> Dict[str, callable]:
    delay = None
    if calibrate and ("rnnoise" in modes or "adaptive" in modes):
        delay = RNNoiseProcessor().measure_delay()
        print(f"[rnnoise] measured delay: {delay} samples ({delay / SAMPLE_RATE * 1000:.1f} ms)")
    kw = {} if delay is None else {"delay_samples": delay}
    f: Dict[str, callable] = {}
    for m in modes:
        if m == "rnnoise":
            f[m] = lambda kw=kw: RNNoiseProcessor(**kw)
        elif m == "adaptive":
            f[m] = lambda kw=kw: make_processor("adaptive", rnn=RNNoiseProcessor(**kw))
        else:
            f[m] = lambda m=m: make_processor(m)
    return f


def process_signal(name: str, noisy: np.ndarray, sr_noisy: int, clean: Optional[np.ndarray], sr_clean: int,
                   procs: dict, modes: List[str]):
    """Run every mode on one recording. Returns (rows, outputs, adaptive_timeline|None)."""
    noisy48 = resample(noisy, sr_noisy, SAMPLE_RATE)
    rows, outputs, timeline = [], {}, None
    for m in modes:
        y, times = stream_process(procs[m], noisy48)
        outputs[m] = y
        row = {"file": name, "mode": m, "algorithmic_delay_ms": procs[m].algorithmic_delay_ms}
        row.update(timing_stats(times, len(noisy48)))
        if clean is not None:
            row.update(evaluate_pair(clean, sr_clean, y, SAMPLE_RATE))
        if m == "adaptive":
            row.update({f"{k}_pct": v for k, v in procs[m].mode_percentages(len(noisy48)).items()})
            timeline = procs[m].timeline(len(noisy48))
        rows.append(row)
    if clean is not None:
        base = next(r["si_sdr"] for r in rows if r["mode"] == "noisy")
        for r in rows:
            r["d_si_sdr"] = r["si_sdr"] - base
    return rows, noisy48, outputs, timeline


def print_table(summary: List[dict]) -> None:
    cols = [(k, h) for k, h in SUMMARY_COLUMNS if any(k in r for r in summary)]
    def f(v):
        if isinstance(v, float):
            return "-" if not np.isfinite(v) else (f"{v:.4f}" if abs(v) < 1 else f"{v:.2f}")
        return str(v)
    widths = [max(len(h), *(len(f(r.get(k, ""))) for r in summary)) for k, h in cols]
    print("  ".join(h.ljust(w) for (k, h), w in zip(cols, widths)))
    for r in summary:
        print("  ".join(f(r.get(k, "")).ljust(w) for (k, h), w in zip(cols, widths)))


def main(argv=None) -> int:
    args = parse_args(argv)
    modes = ["noisy"] + [m for m in MODES if m in args.modes and m != "noisy"]
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # ---- inputs -----------------------------------------------------------
    items = []     # (name, noisy_path, clean_path|None)
    if args.dataset_dir:
        pairs = find_pairs(args.dataset_dir)
        if args.max_files and args.max_files > 0:
            pairs = pairs[: args.max_files]
        items = [(n, nz, cl) for n, cl, nz in pairs]
    else:
        p = Path(args.custom_wav)
        items = [(p.stem, p, Path(args.clean_wav) if args.clean_wav else None)]
    print(f"Processing {len(items)} file(s) with modes: {', '.join(modes)}")

    # ---- processors -------------------------------------------------------
    try:
        factories = build_factories(modes, args.calibrate_rnnoise)
        procs = {m: factories[m]() for m in modes}
    except RNNoiseUnavailableError as exc:
        print(f"\nERROR: {exc}", file=sys.stderr)
        return 2

    per_file: List[dict] = []
    memory: Dict[str, Dict[str, float]] = {}
    example = None

    for i, (name, noisy_path, clean_path) in enumerate(items):
        noisy, sr_n = load_wav(noisy_path)
        clean, sr_c = (load_wav(clean_path) if clean_path else (None, SAMPLE_RATE))
        if args.custom_wav and not args.no_normalize:
            peak_in = float(np.max(np.abs(noisy))) if noisy.size else 0.0
            noisy, gain = peak_normalize(noisy, 0.9)
            if clean is not None:
                clean = (clean * np.float32(gain)).astype(np.float32)     # keep the pair consistent
            print(f"[custom] peak-normalised input (peak {peak_in:.3f} -> 0.900, gain x{gain:.2f})")
        if clean is not None and sr_c == sr_n:
            n = min(len(noisy), len(clean))
            noisy, clean = noisy[:n], clean[:n]

        rows, noisy48, outputs, timeline = process_signal(name, noisy, sr_n, clean, sr_c, procs, modes)
        per_file.extend(rows)

        if i == 0:                                                     # memory: once per mode
            for m in modes:
                memory[m] = measure_peak_memory(factories[m], noisy48, args.mem_seconds)
        if i < args.save_audio_files:
            for m, y in outputs.items():
                save_wav(out_dir / "audio" / m / f"{name}.wav", y)
            save_wav(out_dir / "audio" / "input" / f"{name}.wav", noisy48)
            if timeline is not None:
                (out_dir / "timelines").mkdir(exist_ok=True)
                np.savez_compressed(out_dir / "timelines" / f"{name}.npz", **timeline)
        if i == 0 and all(k in outputs for k in ("wiener", "rnnoise", "adaptive")) and timeline is not None:
            example = {"noisy": noisy48, "wiener": outputs["wiener"], "rnnoise": outputs["rnnoise"],
                       "adaptive": outputs["adaptive"], "modes": timeline["mode"], "name": np.array(name)}
            np.savez_compressed(out_dir / "example.npz", **example)
        if (i + 1) % 10 == 0 or i + 1 == len(items):
            print(f"  [{i + 1}/{len(items)}] {name}")

    # ---- export -----------------------------------------------------------
    summary = summarize(per_file, memory, modes)
    write_csv(out_dir / "per_file.csv", per_file, PER_FILE_COLUMNS)
    write_csv(out_dir / "summary.csv", summary, [k for k, _ in SUMMARY_COLUMNS])
    write_markdown(out_dir / "summary.md", summary)
    print()
    print_table(summary)
    print(f"\nWrote {out_dir / 'summary.csv'}, {out_dir / 'summary.md'}, {out_dir / 'per_file.csv'}")

    if not args.no_plots:
        if example is None:
            print("Plots skipped: need the wiener, rnnoise and adaptive modes (all three) to draw them.")
        else:
            import plot_results
            example_plot = dict(example)
            example_plot["titles"] = {"noisy": "Noisy input", "wiener": "Adaptive Wiener",
                                      "rnnoise": "RNNoise", "adaptive": "Adaptive switcher"}
            for k, p in plot_results.generate_all(out_dir, summary, example_plot).items():
                print(f"Wrote {p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
