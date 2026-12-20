"""
verify_env.py -- checks the Python version, imports, PESQ/STOI sanity and the installed
pyrnnoise API.   Usage:  python verify_env.py        (exit code 0 = everything OK)
"""
from __future__ import annotations

import importlib
import sys
from importlib import metadata

import numpy as np

FAILURES = []


def ok(msg):
    print(f"  [ OK ] {msg}")


def warn(msg):
    print(f"  [WARN] {msg}")


def fail(msg):
    print(f"  [FAIL] {msg}")
    FAILURES.append(msg)


def check_python():
    print("Python")
    v = sys.version_info
    (ok if v >= (3, 9) else fail)(f"Python {v.major}.{v.minor}.{v.micro} (need >= 3.9)")


HINTS = {
    "pesq": "pip install pesq   (needs a C/C++ compiler; see requirements.txt: `pip install numpy cython` "
            "then `pip install pesq --no-build-isolation`)",
    "pystoi": "pip install pystoi",
    "pyrnnoise": "pip install pyrnnoise   (needs cmake + C compiler if no wheel is available)",
}


def check_imports():
    print("Imports")
    for mod, dist in (("numpy", "numpy"), ("scipy", "scipy"), ("matplotlib", "matplotlib"), ("psutil", "psutil"),
                      ("pesq", "pesq"), ("pystoi", "pystoi"), ("pyrnnoise", "pyrnnoise")):
        try:
            importlib.import_module(mod)
            try:
                ver = metadata.version(dist)
            except metadata.PackageNotFoundError:
                ver = "?"
            ok(f"{mod} {ver}")
        except Exception as exc:                      # ImportError or a broken native build
            fail(f"cannot import {mod}: {type(exc).__name__}: {exc}\n         -> {HINTS.get(mod, 'pip install ' + dist)}")


def check_metrics():
    print("Metric sanity (synthetic speech-like signal)")
    from audio_utils import EVAL_RATE, SAMPLE_RATE, resample, synth_speech_like
    from metrics import pesq_wb, si_sdr, stoi_16k
    try:
        clean = resample(synth_speech_like(4.0, seed=5, level_dbfs=-24.0), SAMPLE_RATE, EVAL_RATE)
        rng = np.random.default_rng(1)
        noisy = (clean + 10 ** (-30 / 20) * rng.standard_normal(len(clean))).astype(np.float32)
        p_same, p_noisy = pesq_wb(clean, clean), pesq_wb(clean, noisy)
        s_same, s_noisy = stoi_16k(clean, clean), stoi_16k(clean, noisy)
        (ok if p_same > 4.0 else fail)(f"PESQ(clean, clean) = {p_same:.2f}   (expected ~4.64)")
        (ok if np.isfinite(p_noisy) and p_noisy < p_same else fail)(f"PESQ(clean, noisy) = {p_noisy:.2f}   (expected lower)")
        (ok if s_same > 0.99 else fail)(f"STOI(clean, clean) = {s_same:.3f}   (expected ~1.0)")
        (ok if s_noisy < s_same else fail)(f"STOI(clean, noisy) = {s_noisy:.3f}   (expected lower)")
        d = si_sdr(clean, noisy)
        (ok if 0.0 < d < 25.0 else fail)(f"SI-SDR(clean, noisy) = {d:.2f} dB   (expected a few dB above 0)")
    except ImportError as exc:
        fail(f"metric packages unavailable: {exc}")
    except Exception as exc:
        fail(f"metric sanity check crashed: {type(exc).__name__}: {exc}")


def check_rnnoise():
    print("pyrnnoise API")
    from neural_baseline import RNNoiseProcessor, RNNoiseUnavailableError, describe_api
    from audio_utils import HOP, SAMPLE_RATE, stream_process, synth_speech_like
    try:
        for line in describe_api():
            print("   ", line)
        rn = RNNoiseProcessor()
        ok(f"wrapper selected API method '{rn.api}'")
        x = synth_speech_like(2.0, seed=2)
        x = np.clip(x + 0.02 * np.random.default_rng(0).standard_normal(len(x)).astype(np.float32), -1, 1)
        y, t = stream_process(rn, x)
        (ok if y.shape == x.shape and np.isfinite(y).all() else fail)(f"streaming 480-sample frames: shape {y.shape}, finite")
        rms_in, rms_out = float(np.sqrt(np.mean(x ** 2))), float(np.sqrt(np.mean(y ** 2)))
        ratio = rms_out / max(rms_in, 1e-9)
        (ok if 1e-3 < ratio < 10 else fail)(f"output/input RMS ratio {ratio:.3f} (scaling sanity)")
        if rn.underruns:
            warn(f"library buffered {rn.underruns} frame(s) at start-up (handled with zero padding)")
        lag = rn.measure_delay()
        (ok if lag == HOP else warn)(f"measured RNNoise lag = {lag} samples ({lag / SAMPLE_RATE * 1000:.1f} ms); "
                                       f"pipeline assumes {rn.delay_samples}"
                                       + ("" if lag == HOP else "  -> consider run_benchmark.py --calibrate-rnnoise"))
    except RNNoiseUnavailableError as exc:
        fail(f"pyrnnoise unusable: {exc}")
    except Exception as exc:
        fail(f"pyrnnoise check crashed: {type(exc).__name__}: {exc}")


def main() -> int:
    check_python()
    check_imports()
    check_metrics()
    check_rnnoise()
    print()
    if FAILURES:
        print(f"{len(FAILURES)} problem(s) found:")
        for f in FAILURES:
            print(" -", f.splitlines()[0])
        return 1
    print("Environment OK -> next: python test_pipeline.py")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
