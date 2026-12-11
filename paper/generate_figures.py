"""Reproducible benchmark suite and 300 DPI publication figure generator for OmniVibe-Core.

Runs 3 deterministic experiments directly against the installed `omnivibe` package:
  1. 6-scenario pipeline accuracy & gate rejection benchmark (N=300 waveforms).
  2. SNR sweep (0-35 dB, N=500 Monte Carlo trials) for Gate pass rate & Conformal FPR.
  3. Single-window (N=500 samples, 1.0 s @ 500 Hz) latency benchmark (200 timed runs).

Outputs:
  - paper/benchmark_results.json
  - paper/figures/fig1_architecture.{pdf,png}
  - paper/figures/fig2_time_fft_envelope.{pdf,png}
  - paper/figures/fig3_snr_gate_conformal.{pdf,png}
  - paper/figures/fig4_xai_attribution.{pdf,png}
"""

from __future__ import annotations

import json
import math
import platform
import time
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np

from omnivibe import (
    FaultType,
    ISO20816Evaluator,
    ISOZone,
    QualityStatus,
    SignalQualityGate,
    VibrationAnalyzer,
    VibrationSimulator,
    analyze_signal,
    extract_features_26d,
)
from omnivibe.dsp import G_TO_MM_S2

PAPER_DIR = Path(__file__).resolve().parent
FIG_DIR = PAPER_DIR / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

# Okabe-Ito colorblind-safe publication palette
C_BLUE = "#0072B2"
C_VERMILION = "#D55E00"
C_GREEN = "#009E73"
C_ORANGE = "#E69F00"
C_PURPLE = "#CC79A7"
C_SKY = "#56B4E9"
C_DARK = "#222222"
C_GRAY = "#666666"
C_LIGHT = "#F4F6F8"

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["DejaVu Serif", "Times New Roman", "Times"],
    "mathtext.fontset": "cm",
    "font.size": 9.5,
    "axes.titlesize": 10.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.5,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "legend.fontsize": 8.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.28,
    "grid.linestyle": "--",
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
})


def _save_fig(fig: plt.Figure, stem: str) -> None:
    fig.savefig(FIG_DIR / f"{stem}.pdf", format="pdf", bbox_inches="tight")
    fig.savefig(FIG_DIR / f"{stem}.png", format="png", dpi=300, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Experiment 1: 6-Scenario Pipeline Accuracy & Gate Blocking
# ---------------------------------------------------------------------------
def run_experiment_1(n_per_scenario: int = 50) -> dict[str, Any]:
    sim = VibrationSimulator(fs=500.0, duration_s=2.0, rpm=1800.0, seed=42)
    analyzer = VibrationAnalyzer(fs=500.0, rpm=1800.0, conformal_alpha=0.05)
    # Pre-fit baseline once so timing/decisions are consistent across all 300 runs
    _ = analyzer.analyze(sim.generate_normal(seed=999).signal_g)

    expected_map = {
        "normal": FaultType.NORMAL,
        "fault": FaultType.OUTER_RACE,
        "inner_race": FaultType.INNER_RACE,
        "noise": FaultType.NOISE_REJECTED,
        "flatline": FaultType.SENSOR_FAULT,
        "clipped": FaultType.SENSOR_FAULT,
    }

    summary: dict[str, Any] = {}
    total_correct = 0
    total_trials = 0

    for sc, expected_ft in expected_map.items():
        gate_passes = 0
        correct = 0
        snrs: list[float] = []
        vels: list[float] = []
        kurts: list[float] = []
        zones: dict[str, int] = {}

        for i in range(n_per_scenario):
            s = sim.generate(sc, seed=2000 + i)
            rep = analyzer.analyze(s.signal_g)
            if rep.quality.passed:
                gate_passes += 1
            if rep.fault_type == expected_ft:
                correct += 1
            snrs.append(rep.quality.snr_db)
            if rep.dsp is not None:
                vels.append(rep.dsp.velocity_rms_mm_s)
                kurts.append(rep.dsp.kurtosis)
            z = rep.iso.zone.value if rep.iso is not None else "BLOCKED"
            zones[z] = zones.get(z, 0) + 1

        total_correct += correct
        total_trials += n_per_scenario
        summary[sc] = {
            "n_trials": n_per_scenario,
            "expected_fault": expected_ft.value,
            "gate_pass_rate_pct": round(100.0 * gate_passes / n_per_scenario, 2),
            "gate_block_rate_pct": round(100.0 * (n_per_scenario - gate_passes) / n_per_scenario, 2),
            "accuracy_pct": round(100.0 * correct / n_per_scenario, 2),
            "mean_snr_db": round(float(np.mean(snrs)), 2),
            "mean_vel_rms_mm_s": round(float(np.mean(vels)), 3) if vels else None,
            "mean_kurtosis": round(float(np.mean(kurts)), 2) if kurts else None,
            "dominant_zone": max(zones, key=zones.get),
        }

    return {
        "n_per_scenario": n_per_scenario,
        "total_trials": total_trials,
        "overall_accuracy_pct": round(100.0 * total_correct / total_trials, 2),
        "scenarios": summary,
    }


# ---------------------------------------------------------------------------
# Experiment 2: SNR Sweep (0-35 dB, N=500 Monte Carlo trials)
# ---------------------------------------------------------------------------
def run_experiment_2() -> dict[str, Any]:
    fs = 500.0
    duration_s = 2.0
    rpm = 1800.0
    n_samples = int(fs * duration_s)
    t = np.arange(n_samples, dtype=np.float64) / fs
    f_1x = rpm / 60.0

    # Fit conformal detector on clean healthy baseline (SNR ~ 25 dB, matching nominal operation)
    sim = VibrationSimulator(fs=fs, duration_s=duration_s, rpm=rpm, seed=100)
    rng_base = np.random.default_rng(1234)
    # Train on healthy waveforms spanning the full post-gate operating SNR passband (12.0-35.0 dB)
    # so the conformal calibration covers nominal clean sensor variance across all gated levels
    X_normal = []
    for i in range(160):
        target_snr = rng_base.uniform(12.0, 35.0)
        phase = rng_base.uniform(0.0, 2.0 * math.pi)
        clean = (
            0.020 * np.sin(2.0 * math.pi * f_1x * t + phase)
            + 0.004 * np.sin(2.0 * math.pi * (2.0 * f_1x) * t + 0.3)
        )
        sig_power = float(np.mean(clean**2))
        noise_std = math.sqrt(sig_power / (10.0 ** (target_snr / 10.0)))
        noisy = clean + rng_base.normal(0.0, noise_std, size=n_samples)
        X_normal.append(extract_features_26d(noisy, fs=fs, rpm=rpm))

    analyzer = VibrationAnalyzer(fs=fs, rpm=rpm, snr_threshold_db=12.0, conformal_alpha=0.05)
    analyzer.detector.fit(np.vstack(X_normal))
    gate = SignalQualityGate(snr_threshold_db=12.0)

    snr_grid = [0.0, 4.0, 8.0, 10.0, 12.0, 14.0, 18.0, 22.0, 28.0, 35.0]
    trials_per_level = 50  # 10 levels x 50 = 500 Monte Carlo trials
    rng = np.random.default_rng(2026)

    records = []
    for target_snr in snr_grid:
        passed_count = 0
        ungated_fa = 0
        gated_fa = 0
        est_snrs = []

        for _ in range(trials_per_level):
            phase = rng.uniform(0.0, 2.0 * math.pi)
            clean = (
                0.020 * np.sin(2.0 * math.pi * f_1x * t + phase)
                + 0.004 * np.sin(2.0 * math.pi * (2.0 * f_1x) * t + 0.3)
            )
            sig_power = float(np.mean(clean**2))
            noise_std = math.sqrt(sig_power / (10.0 ** (target_snr / 10.0)))
            x = clean + rng.normal(0.0, noise_std, size=n_samples)

            q = gate.evaluate(x, fs=fs)
            est_snrs.append(q.snr_db)
            feats = extract_features_26d(x, fs=fs, rpm=rpm)
            is_anom = bool(analyzer.detector.predict(feats)[0])

            if is_anom:
                ungated_fa += 1
            if q.passed:
                passed_count += 1
                if is_anom:
                    gated_fa += 1

        records.append({
            "target_snr_db": target_snr,
            "mean_estimated_snr_db": round(float(np.mean(est_snrs)), 2),
            "gate_pass_rate": round(passed_count / trials_per_level, 4),
            "gate_block_rate": round(1.0 - passed_count / trials_per_level, 4),
            "ungated_fpr": round(ungated_fa / trials_per_level, 4),
            "gated_fpr": round(gated_fa / trials_per_level, 4),
        })

    # Aggregate statistics
    low_snr_recs = [r for r in records if r["target_snr_db"] < 12.0]
    high_snr_recs = [r for r in records if r["target_snr_db"] >= 14.0]
    return {
        "total_mc_trials": len(snr_grid) * trials_per_level,
        "trials_per_snr_level": trials_per_level,
        "conformal_alpha": 0.05,
        "conformal_threshold": round(analyzer.detector.conformal_threshold, 4),
        "mean_low_snr_block_rate_pct": round(
            100.0 * float(np.mean([r["gate_block_rate"] for r in low_snr_recs])), 2
        ),
        "mean_low_snr_ungated_fpr_pct": round(
            100.0 * float(np.mean([r["ungated_fpr"] for r in low_snr_recs])), 2
        ),
        "mean_low_snr_gated_fpr_pct": round(
            100.0 * float(np.mean([r["gated_fpr"] for r in low_snr_recs])), 2
        ),
        "mean_clean_gated_fpr_pct": round(
            100.0 * float(np.mean([r["gated_fpr"] for r in high_snr_recs])), 2
        ),
        "sweep": records,
    }


# ---------------------------------------------------------------------------
# Experiment 3: Single-Window (N=500, 1.0 s @ 500 Hz) Latency Benchmark
# ---------------------------------------------------------------------------
def run_experiment_3(n_runs: int = 200) -> dict[str, Any]:
    sim = VibrationSimulator(fs=500.0, duration_s=1.0, rpm=1800.0, seed=42)
    sig = sim.generate_outer_race_fault(seed=42).signal_g
    assert sig.size == 500

    analyzer = VibrationAnalyzer(fs=500.0, rpm=1800.0)
    # Warm-up (fits baseline and warms JIT/caches)
    for _ in range(10):
        analyzer.analyze(sig)

    t_gate, t_dsp, t_iso, t_ai, t_bom, t_total = [], [], [], [], [], []
    for _ in range(n_runs):
        t0 = time.perf_counter()
        q = analyzer.gate.evaluate(sig, fs=500.0)
        t1 = time.perf_counter()
        dsp = analyze_signal(sig, fs=500.0, rpm=1800.0)
        t2 = time.perf_counter()
        iso = analyzer.iso_evaluator.evaluate(dsp.velocity_rms_mm_s)
        t3 = time.perf_counter()
        ai = analyzer.detector.explain(dsp.features_26d, top_k=3)
        t4 = time.perf_counter()
        ft = analyzer._classify_fault(dsp, iso, ai)
        _ = analyzer.bom_generator.generate(ft, asset_id="MOTOR-DE-01", iso_zone=f"Zone {iso.zone.value}")
        t5 = time.perf_counter()

        t_gate.append((t1 - t0) * 1000.0)
        t_dsp.append((t2 - t1) * 1000.0)
        t_iso.append((t3 - t2) * 1000.0)
        t_ai.append((t4 - t3) * 1000.0)
        t_bom.append((t5 - t4) * 1000.0)
        t_total.append((t5 - t0) * 1000.0)

    def _stats(arr: list[float]) -> dict[str, float]:
        a = np.asarray(arr, dtype=np.float64)
        return {
            "mean_ms": round(float(np.mean(a)), 3),
            "std_ms": round(float(np.std(a)), 3),
            "p95_ms": round(float(np.percentile(a, 95)), 3),
            "p99_ms": round(float(np.percentile(a, 99)), 3),
        }

    total_mean = float(np.mean(t_total))
    return {
        "window_samples": 500,
        "window_duration_ms": 1000.0,
        "n_runs": n_runs,
        "platform": platform.platform(),
        "python_version": platform.python_version(),
        "stages": {
            "stage1_gate": _stats(t_gate),
            "stage2_dsp_26d": _stats(t_dsp),
            "stage3_iso20816": _stats(t_iso),
            "stage4_ai_conformal_xai": _stats(t_ai),
            "stage5_offline_bom": _stats(t_bom),
            "end_to_end": _stats(t_total),
        },
        "realtime_headroom_ratio": round(1000.0 / max(total_mean, 1e-6), 1),
        "cpu_duty_cycle_pct": round(100.0 * total_mean / 1000.0, 2),
    }


# ---------------------------------------------------------------------------
# Figure 1: End-to-End 5-Stage Architecture Diagram
# ---------------------------------------------------------------------------
def plot_fig1_architecture() -> None:
    fig, ax = plt.subplots(figsize=(10.0, 3.6))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 3.6)
    ax.axis("off")

    def draw_box(x: float, y: float, w: float, h: float, title: str, body: str, color: str, fill: str, title_pad: float = 0.22, body_shift: float = -0.14) -> None:
        rect = mpatches.FancyBboxPatch(
            (x, y), w, h,
            boxstyle="round,pad=0.06,rounding_size=0.10",
            linewidth=1.5, edgecolor=color, facecolor=fill,
        )
        ax.add_patch(rect)
        ax.text(x + w / 2, y + h - title_pad, title, ha="center", va="top",
                fontsize=8.4, fontweight="bold", color=color)
        ax.text(x + w / 2, y + h / 2 + body_shift, body, ha="center", va="center",
                fontsize=7.2, color=C_DARK, linespacing=1.32)

    # Input Node
    draw_box(0.10, 1.45, 1.25, 1.45, "Input Signal",
             "$x[n]\\;(g)$\n$f_s = 500\\,\\mathrm{Hz}$\n$N = 500-1000$\nZero-API Local",
             C_DARK, "#EDF2F7")

    # Stage 1: Gate
    draw_box(1.72, 1.45, 1.55, 1.45, "Stage 1: Gate",
             "NaN / Inf Check\nFlatline ($\\sigma<10^{-5}g$)\nADC Clip ($\\pm 3.95g$)\n$\\mathrm{SNR} \\geq 12.0\\,\\mathrm{dB}$",
             C_BLUE, "#EBF5FB")

    # Rejection branch below Stage 1 (generous height, zero overlap)
    draw_box(1.72, 0.08, 1.55, 0.96, "Pre-Gate Reject",
             "SENSOR_FAULT /\nNOISE_REJECTED\n(False Alarm Blocked)",
             C_VERMILION, "#FDEDEC", title_pad=0.11, body_shift=-0.12)

    # Stage 2: DSP
    draw_box(3.74, 1.45, 1.72, 1.45, "Stage 2: DSP & 26D",
             "Hann Single-Sided FFT\nHilbert Envelope $|z(t)|$\nISO Vel. RMS (mm/s)\n26D Physics Features",
             C_BLUE, "#EBF5FB")

    # Stage 3: ISO 20816-3 (top right-mid)
    draw_box(5.86, 2.05, 1.76, 1.22, "Stage 3: ISO 20816-3",
             "Group 1/2 $\\times$ Rigid/Flex\nVelocity RMS Mapping\nZone A / B / C / D\nSeverity Classification",
             C_GREEN, "#E8F8F5", title_pad=0.16, body_shift=-0.13)

    # Stage 4: Conformal AI & XAI (bottom right-mid)
    draw_box(5.86, 0.32, 1.76, 1.38, "Stage 4: AI & XAI",
             "Isolation Forest (200)\n+ Mahalanobis Dist.\nSplit Conformal ($\\alpha=0.05$)\nTop-3 Physical XAI",
             C_PURPLE, "#F5EEF8", title_pad=0.18, body_shift=-0.13)

    # Stage 5: Offline BOM
    draw_box(8.04, 1.18, 1.84, 1.65, "Stage 5: Offline BOM",
             "Static SKF Catalog\n(Zero-LLM Hallucination)\nPart No. & Grease (g)\nLOTO Checklist\nJSON / Text / PDF",
             C_ORANGE, "#FEF9E7")

    arrow_kw = dict(arrowstyle="-|>,head_length=0.5,head_width=0.28", lw=1.4, color=C_DARK)
    ax.annotate("", xy=(1.70, 2.18), xytext=(1.38, 2.18), arrowprops=arrow_kw)
    ax.annotate("", xy=(3.72, 2.18), xytext=(3.30, 2.18), arrowprops=arrow_kw)
    ax.text(3.51, 2.34, "Pass", ha="center", fontsize=7.2, color=C_GREEN, fontweight="bold")

    # Fail arrow down
    ax.annotate("", xy=(2.50, 1.07), xytext=(2.50, 1.43),
                arrowprops=dict(arrowstyle="-|>,head_length=0.5,head_width=0.28", lw=1.4, color=C_VERMILION))
    ax.text(2.58, 1.24, "Fail", ha="left", fontsize=7.2, color=C_VERMILION, fontweight="bold")

    # Fork from Stage 2 to Stage 3 & Stage 4
    ax.annotate("", xy=(5.84, 2.62), xytext=(5.49, 2.30), arrowprops=arrow_kw)
    ax.annotate("", xy=(5.84, 1.02), xytext=(5.49, 1.98), arrowprops=arrow_kw)

    # Merge Stage 3 & Stage 4 to Stage 5
    ax.annotate("", xy=(8.02, 2.28), xytext=(7.65, 2.62), arrowprops=arrow_kw)
    ax.annotate("", xy=(8.02, 1.72), xytext=(7.65, 1.02), arrowprops=arrow_kw)

    ax.text(5.0, 3.48,
            "OmniVibe-Core: Deterministic Zero-API 5-Stage PHM Architecture",
            ha="center", va="center", fontsize=11.0, fontweight="bold", color=C_DARK)

    _save_fig(fig, "fig1_architecture")


# ---------------------------------------------------------------------------
# Figure 2: 3-Panel Normal vs Outer-Race Fault (Time, FFT Velocity, Envelope)
# ---------------------------------------------------------------------------
def plot_fig2_time_fft_envelope() -> None:
    sim = VibrationSimulator(fs=500.0, duration_s=2.0, rpm=1800.0, seed=42)
    s_norm = sim.generate_normal(seed=42)
    s_fault = sim.generate_outer_race_fault(fault_freq_hz=120.0, seed=42)

    d_norm = analyze_signal(s_norm.signal_g, fs=500.0, rpm=1800.0)
    d_fault = analyze_signal(s_fault.signal_g, fs=500.0, rpm=1800.0)
    iso_eval = ISO20816Evaluator()
    iso_norm = iso_eval.evaluate(d_norm.velocity_rms_mm_s)
    iso_fault = iso_eval.evaluate(d_fault.velocity_rms_mm_s)

    fig, axes = plt.subplots(3, 1, figsize=(8.2, 7.6), gridspec_kw={"hspace": 0.42})

    # (a) Time-domain waveform (first 0.25 s for crisp impact visibility)
    ax = axes[0]
    mask_t = s_norm.time_s <= 0.25
    ax.plot(s_fault.time_s[mask_t], s_fault.signal_g[mask_t], color=C_VERMILION, lw=1.0, alpha=0.9,
            label=f"Outer-Race Fault (RMS={d_fault.rms_g:.3f} g, Kurtosis={d_fault.kurtosis:.2f})")
    ax.plot(s_norm.time_s[mask_t], s_norm.signal_g[mask_t], color=C_BLUE, lw=1.2,
            label=f"Normal 30 Hz (RMS={d_norm.rms_g:.3f} g, Kurtosis={d_norm.kurtosis:.2f})")
    ax.set_title("(a) Time-Domain Acceleration Waveform (0.00–0.25 s Window)")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Acceleration (g)")
    ax.legend(loc="upper right", frameon=True, facecolor="white", framealpha=0.92)

    # (b) Single-sided FFT Velocity Spectrum + ISO 20816-3 Zone comparison
    ax = axes[1]
    f_mask = d_fault.fft_freqs_hz >= 10.0
    freqs = d_fault.fft_freqs_hz[f_mask]
    vel_fault = (d_fault.fft_amplitudes_g[f_mask] * G_TO_MM_S2) / (2.0 * math.pi * freqs * math.sqrt(2.0))
    vel_norm = (d_norm.fft_amplitudes_g[f_mask] * G_TO_MM_S2) / (2.0 * math.pi * freqs * math.sqrt(2.0))

    ax.plot(freqs, vel_fault, color=C_VERMILION, lw=1.1,
            label=f"Fault Broadband Vel. = {d_fault.velocity_rms_mm_s:.2f} mm/s (ISO Zone {iso_fault.zone.value})")
    ax.plot(freqs, vel_norm, color=C_BLUE, lw=1.2,
            label=f"Normal Broadband Vel. = {d_norm.velocity_rms_mm_s:.2f} mm/s (ISO Zone {iso_norm.zone.value})")
    ax.axhline(1.4, color=C_GREEN, ls=":", lw=1.1, label="ISO Group 2 Rigid: A/B (1.4 mm/s)")
    ax.axhline(4.5, color=C_ORANGE, ls="--", lw=1.1, label="ISO Group 2 Rigid: C/D (4.5 mm/s)")
    peak_v = float(np.max(vel_fault))
    ax.annotate("120.0 Hz Fault Peak", xy=(120.0, peak_v),
                xytext=(146.0, peak_v * 0.72),
                arrowprops=dict(arrowstyle="->", color=C_VERMILION, lw=1.1),
                fontsize=8.5, fontweight="bold", color=C_VERMILION)
    ax.set_xlim(10, 250)
    ax.set_ylim(0, peak_v * 1.48)
    ax.set_title("(b) Single-Sided Hann FFT Velocity Spectrum & ISO 20816-3 Thresholds")
    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel("Velocity RMS (mm/s)")
    ax.legend(loc="upper right", frameon=True, facecolor="white", framealpha=0.92, ncol=2)

    # (c) Hilbert Analytic Envelope Spectrum
    ax = axes[2]
    em = (d_fault.envelope_freqs_hz >= 2.0) & (d_fault.envelope_freqs_hz <= 200.0)
    ef = d_fault.envelope_freqs_hz[em]
    ea_f = d_fault.envelope_amplitudes[em]
    ea_n = d_norm.envelope_amplitudes[em]

    ax.plot(ef, ea_f, color=C_VERMILION, lw=1.15, label="Outer-Race Fault Hilbert Envelope FFT")
    ax.plot(ef, ea_n, color=C_BLUE, lw=1.15, label="Normal Hilbert Envelope FFT")
    ax.axvline(30.0, color=C_GRAY, ls=":", lw=1.0, alpha=0.8)
    ax.axvline(120.0, color=C_VERMILION, ls="--", lw=1.0, alpha=0.7)
    ax.text(32.5, float(np.max(ea_f)) * 0.88, "1X Mod. (30 Hz)", fontsize=8.0, color=C_DARK)
    ax.text(122.5, float(np.max(ea_f)) * 0.52, "Fault Carrier / 4X (120 Hz)", fontsize=8.0, color=C_VERMILION)
    ax.set_xlim(2, 200)
    ax.set_title("(c) Hilbert Transform Analytic Envelope Spectrum ($\\mathcal{F}\\{|x(t) + j\\mathcal{H}\\{x(t)\\}|\\}$)")
    ax.set_xlabel("Modulation Frequency (Hz)")
    ax.set_ylabel("Envelope Amplitude (g)")
    ax.legend(loc="upper right", frameon=True, facecolor="white", framealpha=0.92)

    _save_fig(fig, "fig2_time_fft_envelope")


# ---------------------------------------------------------------------------
# Figure 3: SNR Gate Pass/Block Curve & Conformal FPR Comparison
# ---------------------------------------------------------------------------
def plot_fig3_snr_gate_conformal(exp2: dict[str, Any]) -> None:
    sweep = exp2["sweep"]
    snrs = [r["target_snr_db"] for r in sweep]
    pass_rates = [r["gate_pass_rate"] * 100.0 for r in sweep]
    block_rates = [r["gate_block_rate"] * 100.0 for r in sweep]
    ungated_fpr = [r["ungated_fpr"] * 100.0 for r in sweep]
    gated_fpr = [r["gated_fpr"] * 100.0 for r in sweep]

    fig, axes = plt.subplots(1, 2, figsize=(10.0, 3.9), gridspec_kw={"wspace": 0.32})

    # (a) Gate Pass / Rejection curve
    ax = axes[0]
    ax.plot(snrs, pass_rates, marker="o", color=C_BLUE, lw=1.8, markersize=5, label="Gate Pass Rate (%)")
    ax.plot(snrs, block_rates, marker="s", color=C_VERMILION, lw=1.8, markersize=5, ls="--", label="Gate Rejection Rate (%)")
    ax.axvline(12.0, color=C_DARK, ls=":", lw=1.3, label="SNR Gate Threshold (12.0 dB)")
    ax.axvspan(0, 12.0, color=C_VERMILION, alpha=0.07)
    ax.set_title("(a) SNR 12 dB Quality Gate Response", fontsize=10.0)
    ax.set_xlabel("Input Signal-to-Noise Ratio (dB)")
    ax.set_ylabel("Percentage of Trials (%)")
    ax.set_xlim(-0.5, 35.5)
    ax.set_ylim(-5, 108)
    ax.legend(loc="center right", frameon=True, facecolor="white", framealpha=0.92)

    # (b) Conformal FPR with vs. without gate
    ax = axes[1]
    ax.plot(snrs, ungated_fpr, marker="^", color=C_VERMILION, lw=1.8, markersize=5.5,
            label="Without SNR Gate (Ungated FPR)")
    ax.plot(snrs, gated_fpr, marker="o", color=C_GREEN, lw=1.8, markersize=5.5,
            label="With 12 dB Gate + Conformal ($\\alpha=0.05$)")
    ax.axhline(5.0, color=C_DARK, ls="--", lw=1.2, label="Conformal Upper Bound ($\\alpha = 5.0\\%$)")
    ax.axvline(12.0, color=C_GRAY, ls=":", lw=1.1)
    ax.set_title("(b) FPR Suppression ($N=500$ MC Trials)", fontsize=10.0)
    ax.set_xlabel("Input Signal-to-Noise Ratio (dB)")
    ax.set_ylabel("Empirical False Positive Rate (%)")
    ax.set_xlim(-0.5, 35.5)
    ax.set_ylim(-4, 108)
    ax.legend(loc="upper right", frameon=True, facecolor="white", framealpha=0.92)

    _save_fig(fig, "fig3_snr_gate_conformal")


# ---------------------------------------------------------------------------
# Figure 4: Top-5 Physical XAI Attribution & Conformal Score Comparison
# ---------------------------------------------------------------------------
def plot_fig4_xai_attribution() -> dict[str, Any]:
    sim = VibrationSimulator(fs=500.0, duration_s=2.0, rpm=1800.0, seed=42)
    analyzer = VibrationAnalyzer(fs=500.0, rpm=1800.0, conformal_alpha=0.05)

    r_norm = analyzer.analyze(sim.generate_normal(seed=999).signal_g)
    r_outer = analyzer.analyze(sim.generate_outer_race_fault(seed=42).signal_g)
    r_inner = analyzer.analyze(sim.generate_inner_race_fault(seed=42).signal_g)

    assert r_outer.dsp is not None and r_inner.dsp is not None and r_norm.anomaly is not None
    xai_outer = analyzer.detector.explain(r_outer.dsp.features_26d, top_k=5)
    xai_inner = analyzer.detector.explain(r_inner.dsp.features_26d, top_k=5)

    fig, axes = plt.subplots(1, 3, figsize=(11.2, 3.7), gridspec_kw={"wspace": 0.54, "width_ratios": [1.18, 1.18, 1.05]})

    # Panel 1: Outer-race Top-5
    ax = axes[0]
    names_o = [c.name for c in xai_outer.top_contributors][::-1]
    shares_o = [c.share_pct for c in xai_outer.top_contributors][::-1]
    bars = ax.barh(names_o, shares_o, color=C_VERMILION, alpha=0.88, height=0.58)
    for b, val in zip(bars, shares_o):
        ax.text(val + 0.4, b.get_y() + b.get_height() / 2, f"{val:.1f}%", va="center", fontsize=8.0)
    ax.set_xlim(0, max(shares_o) * 1.28)
    ax.set_title("(a) Outer-Race Fault\nTop-5 XAI Features")
    ax.set_xlabel("Attribution Share (%)")

    # Panel 2: Inner-race Top-5
    ax = axes[1]
    names_i = [c.name for c in xai_inner.top_contributors][::-1]
    shares_i = [c.share_pct for c in xai_inner.top_contributors][::-1]
    bars = ax.barh(names_i, shares_i, color=C_BLUE, alpha=0.88, height=0.58)
    for b, val in zip(bars, shares_i):
        ax.text(val + 0.4, b.get_y() + b.get_height() / 2, f"{val:.1f}%", va="center", fontsize=8.0)
    ax.set_xlim(0, max(shares_i) * 1.28)
    ax.set_title("(b) Inner-Race Fault\nTop-5 XAI Features")
    ax.set_xlabel("Attribution Share (%)")

    # Panel 3: Conformal Score vs Threshold (log scale)
    ax = axes[2]
    labels = ["Normal\n(30 Hz)", "Outer\n(120 Hz)", "Inner\n(162.8 Hz)"]
    scores = [
        max(r_norm.anomaly.anomaly_score, 0.1),
        max(xai_outer.anomaly_score, 0.1),
        max(xai_inner.anomaly_score, 0.1),
    ]
    thr = xai_outer.conformal_threshold
    colors = [C_GREEN, C_VERMILION, C_BLUE]
    x_pos = np.arange(len(labels))
    bars = ax.bar(x_pos, scores, color=colors, width=0.55, alpha=0.88)
    ax.axhline(thr, color=C_DARK, ls="--", lw=1.3, label=f"Conformal $\\hat{{q}}_{{0.95}}={thr:.2f}$")
    ax.set_yscale("log")
    ax.set_ylim(0.3, max(scores) * 6.0)
    ax.set_xticks(x_pos)
    ax.set_xticklabels(labels, fontsize=8.0)
    ax.set_ylabel("Ensemble Anomaly Score (log)")
    ax.set_title("(c) Conformal Decision\nBoundary ($\\alpha=0.05$)")
    ax.legend(loc="upper left", frameon=True, facecolor="white", fontsize=7.5)

    _save_fig(fig, "fig4_xai_attribution")

    return {
        "conformal_threshold": round(thr, 4),
        "normal_score": round(r_norm.anomaly.anomaly_score, 4),
        "outer_race_score": round(xai_outer.anomaly_score, 2),
        "inner_race_score": round(xai_inner.anomaly_score, 2),
        "outer_top5": [c.to_dict() for c in xai_outer.top_contributors],
        "inner_top5": [c.to_dict() for c in xai_inner.top_contributors],
    }


def main() -> None:
    print("[1/4] Running Experiment 1 (6-scenario accuracy & gate blocking, N=300)...")
    exp1 = run_experiment_1(n_per_scenario=50)
    print(f"      Overall accuracy: {exp1['overall_accuracy_pct']}%")

    print("[2/4] Running Experiment 2 (SNR 0-35 dB Monte Carlo sweep, N=500)...")
    exp2 = run_experiment_2()
    print(
        f"      Low-SNR (<12 dB) block rate: {exp2['mean_low_snr_block_rate_pct']}% | "
        f"Ungated FPR: {exp2['mean_low_snr_ungated_fpr_pct']}% -> Gated FPR: {exp2['mean_low_snr_gated_fpr_pct']}%"
    )

    print("[3/4] Running Experiment 3 (Single-window N=500 latency benchmark, 200 runs)...")
    exp3 = run_experiment_3(n_runs=200)
    e2e = exp3["stages"]["end_to_end"]
    print(
        f"      End-to-end mean latency: {e2e['mean_ms']} ms (p95={e2e['p95_ms']} ms) | "
        f"Headroom: {exp3['realtime_headroom_ratio']}x"
    )

    print("[4/4] Generating 4 publication figures (300 DPI PNG + vector PDF)...")
    plot_fig1_architecture()
    plot_fig2_time_fft_envelope()
    plot_fig3_snr_gate_conformal(exp2)
    xai_summary = plot_fig4_xai_attribution()

    results = {
        "experiment_1": exp1,
        "experiment_2": exp2,
        "experiment_3": exp3,
        "xai_summary": xai_summary,
    }
    out_json = PAPER_DIR / "benchmark_results.json"
    out_json.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"[DONE] Saved benchmarks to {out_json} and 4 figures to {FIG_DIR}")


if __name__ == "__main__":
    main()
