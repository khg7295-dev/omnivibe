# OmniVibe Core (`omnivibe-core`)

Deterministic, **Zero-API / Zero-Web / Zero-Secret** industrial vibration signal processing, ISO 20816-3 severity evaluation, and Conformal Prediction anomaly detection library for Prognostics and Health Management (PHM).

> **한국어 요약:** `omnivibe-core`는 외부 LLM API, 웹 대시보드, 비밀키(`.env`) 없이 `numpy`, `scipy`, `scikit-learn`만으로 100% 로컬 오프라인 환경에서 동작하는 산업용 진동 예지보전(PHM) 코어 엔진입니다. `pip install -e .` 직후 Python API 및 `omnivibe-diag` CLI로 즉시 검증할 수 있습니다.

---

## Architecture

```text
Raw Acceleration Waveform x[n] (g, 500 Hz)
          │
          ▼
┌──────────────────────────────────────────────────────────────────────┐
│ [1] SignalQualityGate (gate.py)                                      │
│     • NaN/Inf integrity  • Flatline (std < 1e-5 g)                   │
│     • ADC Clipping (±4g) • Spectral SNR >= 12.0 dB                   │
└───────────────────────────────┬──────────────────────────────────────┘
                 (Pass)         │         (Fail -> SENSOR_FAULT / NOISE_REJECTED)
                                ▼
┌──────────────────────────────────────────────────────────────────────┐
│ [2] Deterministic DSP Engine (dsp.py)                                │
│     • DC-removed Hann Single-Sided FFT (500 Hz)                      │
│     • Hilbert Analytic Envelope Demodulation                         │
│     • ISO 20816-3 Velocity RMS Integration (10 Hz .. Nyquist, mm/s)  │
│     • 26D Physics-Informed Feature Vector (Time/FFT/Env/BPFO..FTF)   │
└───────────────┬───────────────────────────────┬──────────────────────┘
                ▼                               ▼
┌───────────────────────────────┐ ┌────────────────────────────────────┐
│ [3] ISO20816Evaluator         │ │ [4] AnomalyDetector (detector.py)  │
│     (iso20816.py)             │ │     • Isolation Forest (200 trees) │
│     • Group 1/2 × Rigid/Flex  │ │     • Regularized Mahalanobis Dist │
│     • Zone A / B / C / D      │ │     • Split Conformal (alpha=0.05) │
│                               │ │     • XAI Top-3 Physical Features  │
└───────────────┬───────────────┘ └─────────────────┬──────────────────┘
                └─────────────────┬─────────────────┘
                                  ▼
┌──────────────────────────────────────────────────────────────────────┐
│ [5] Offline BOMGenerator (bom.py)                                    │
│     • Static SKF Bearing / Equipment Master Catalog (Zero-API)       │
│     • Part Numbers, Grease (g), Tools, LOTO Checklist, Optional PDF  │
└──────────────────────────────────────────────────────────────────────┘
```

---

## Installation

```bash
pip install -e .

# Optional PDF work-order export support (ReportLab)
pip install -e ".[pdf]"

# Development & test dependencies
pip install -e ".[dev]"
```

---

## 5-Line Python Quickstart

```python
from omnivibe import VibrationAnalyzer, VibrationSimulator

sig = VibrationSimulator(fs=500.0, rpm=1800.0, seed=42).generate("fault")
report = VibrationAnalyzer(fs=500.0, rpm=1800.0).analyze(sig.signal_g)
print(report.iso.standard_ref, "|", report.fault_type.value)
print(report.work_order.to_text())
```

Or run directly from the terminal without any hardware or `.mat` files:

```bash
omnivibe-diag --demo fault
omnivibe-diag --demo normal --json
```

---

## Mathematical Background

### 1. Pre-Diagnostic SNR Quality Gate (`gate.py`)
For a Hann-windowed one-sided power spectrum $P[k] = |\mathcal{F}\{w[n](x[n]-\bar{x})\}|^2$ ($k \ge 1$), white Gaussian noise power per bin follows an exponential distribution with $\operatorname{median}(P) = \mu_{\text{noise}} \ln 2$. The broadband noise floor is robustly estimated as:

$$\hat{P}_{\text{noise}} = \frac{\operatorname{median}_{k \ge 1}(P[k])}{\ln 2} \cdot M, \qquad \text{SNR}_{\text{dB}} = 10 \log_{10}\!\left(\frac{\max(\sum P[k] - \hat{P}_{\text{noise}},\, 0)}{\hat{P}_{\text{noise}}}\right)$$

Waveforms failing $\text{SNR}_{\text{dB}} < 12.0\text{ dB}$, flatline ($\sigma < 10^{-5}\text{ g}$), NaN/Inf, or ADC saturation are rejected before downstream ML inference.

### 2. Hilbert Envelope & 26D Physics-Informed Features (`dsp.py`)
The analytic signal $z(t) = x(t) + j\,\mathcal{H}\{x(t)\}$ yields the demodulated envelope $e(t) = |z(t)|$, exposing bearing characteristic impact frequencies (e.g., SKF 6205: $N_b=9$, $B_d=7.94\text{ mm}$, $P_d=39.04\text{ mm}$):

$$\text{BPFO} = \frac{N_b}{2} f_r \left(1 - \frac{B_d}{P_d}\cos\theta\right), \qquad \text{BPFI} = \frac{N_b}{2} f_r \left(1 + \frac{B_d}{P_d}\cos\theta\right)$$

Acceleration ($g$) is converted to ISO 20816-3 broadband velocity RMS ($\text{mm/s}$) over $[10\text{ Hz},\, \min(1000\text{ Hz}, f_s/2)]$:

$$v_{\text{RMS}} = \sqrt{\frac{1}{2} \sum_{f} \left(\frac{A_{\text{peak}}(f)\cdot 9806.65}{2\pi f}\right)^2}$$

### 3. ISO 20816-3:2022 Severity Zones (`iso20816.py`)

| Machine Class | Foundation | Zone A (mm/s) | Zone B (mm/s) | Zone C (mm/s) | Zone D (mm/s) |
|---|---|---:|---:|---:|---:|
| Group 2 (15–300 kW) | Rigid | $\le 1.4$ | $1.4\text{–}2.8$ | $2.8\text{–}4.5$ | $> 4.5$ |
| Group 2 (15–300 kW) | Flexible | $\le 2.3$ | $2.3\text{–}4.5$ | $4.5\text{–}7.1$ | $> 7.1$ |
| Group 1 (>300 kW) | Rigid | $\le 2.3$ | $2.3\text{–}4.5$ | $4.5\text{–}7.1$ | $> 7.1$ |
| Group 1 (>300 kW) | Flexible | $\le 3.5$ | $3.5\text{–}7.1$ | $7.1\text{–}11.0$ | $> 11.0$ |

### 4. Split Conformal Prediction False-Alarm Control (`detector.py`)
Given z-normalized ensemble anomaly scores $s(x) = 0.5\,z_{\text{Mahalanobis}}(x) + 0.5\,z_{\text{IF}}(x)$ calibrated on $n_{\text{cal}}$ held-out healthy waveforms, the finite-sample conformal quantile:

$$\hat{q}_{1-\alpha} = \operatorname{Quantile}\!\left(\{s_i\}_{i=1}^{n_{\text{cal}}},\; \frac{\lceil (n_{\text{cal}}+1)(1-\alpha) \rceil}{n_{\text{cal}}}\right)$$

provides a distribution-free false-alarm upper bound $\mathbb{P}(\text{false alarm} \mid H_0) \le \alpha$ ($\alpha = 0.05$).

---

## Verification & CLI Output Example

Run the full test suite:

```bash
pytest
```

Sample output of `omnivibe-diag --demo fault`:

```text
========================================================================
  OmniVibe Core Diagnostics | Asset: MOTOR-DE-01
========================================================================
  Input Source  : Synthetic [fault] — Outer-race bearing fault (120.0 Hz impact modulation, ISO Zone C-D, elevated kurtosis & crest factor).
  [1] Quality Gate : PASS (passed=True, SNR=34.84 dB)
  [2] DSP Engine   : Fs=500.0 Hz | RPM=1800.0 | N=1000
      Peak Freq    : 120.00 Hz (Amp=0.5748 g)
      Time KPIs    : RMS=0.4656 g | Crest=2.50 | Kurtosis=3.41
      Velocity RMS : 6.948 mm/s
  [3] ISO 20816-3  : Zone D (CRITICAL) [GROUP_2/RIGID]
  [4] AI & XAI     : Anomaly=True | Score=30765.456 (Conformal Thr=6.059, alpha=0.05)
      XAI Top-3    : rms_g (13.4%), envelope_rms (13.4%), fft_peak_10 (11.9%)
  [5] Offline BOM  : OUTER_RACE | Priority: P1 - URGENT
      Parts BOM    : SKF 6205-2RSH (1 EA), SKF LGMT 2/0.4 (15 g), TC 25x52x7 (1 EA)
========================================================================
```

---

## Technical Preprint & Quantitative Benchmarks

A Zenodo/arXiv-ready technical preprint with full mathematical derivations, reproducible benchmarks, and 300 DPI publication figures is included in `paper/`:

- **Preprint PDF:** [paper/omnivibe_preprint.pdf](paper/omnivibe_preprint.pdf) (6 pages, visually verified)
- **LaTeX Source & BibTeX:** [paper/omnivibe_preprint.tex](paper/omnivibe_preprint.tex) | [paper/references.bib](paper/references.bib)
- **Reproducible Benchmark & Figure Script:** [paper/generate_figures.py](paper/generate_figures.py) → [paper/benchmark_results.json](paper/benchmark_results.json)
- **300 DPI Figures (Vector PDF + PNG):**
  - [Fig. 1: End-to-End 5-Stage PHM Architecture](paper/figures/fig1_architecture.png)
  - [Fig. 2: Normal vs. Outer-Race Fault Time / FFT Velocity / Hilbert Envelope](paper/figures/fig2_time_fft_envelope.png)
  - [Fig. 3: SNR 12 dB Gate Response & Conformal FPR Suppression (N=500 MC)](paper/figures/fig3_snr_gate_conformal.png)
  - [Fig. 4: Top-5 Physical XAI Feature Attribution & Conformal Decision Boundary](paper/figures/fig4_xai_attribution.png)

| Benchmark | Protocol | Measured Result |
|---|---|---|
| Six-Scenario End-to-End Accuracy | $N=300$ waveforms (6 scenarios $\times$ 50 seeds) | **99.33%** (100% fault recall & sensor-fault blocking) |
| Sub-12 dB Noise Interception | $N=500$ Monte Carlo SNR sweep ($0\text{–}35\text{ dB}$) | **100.0%** blocked; FPR reduced **100.0% → 0.0%** |
| Clean Passband Conformal FPR | $14\text{–}35\text{ dB}$ gated passband ($\alpha=0.05$) | **1.2%** mean FPR ($0.0\%$ at $\ge 18\text{ dB}$, $\le 5.0\%$) |
| Single-Window Latency | $N=500$ samples ($1.0\text{ s}$ @ $500\text{ Hz}$, 200 runs) | **14.94 ms** mean (`P95=21.71 ms`, **66.9×** headroom) |

---

## Citation

If you use `omnivibe-core` in academic research or industrial PHM benchmarking, please cite:

```bibtex
@misc{kim2026omnivibecore,
  author       = {Kim, Hyeongi},
  title        = {{OmniVibe-Core}: A Deterministic, Zero-API Framework for Real-Time Vibration Diagnostics Combining SNR Quality Gating, Envelope Spectrum Analysis, ISO 20816-3 Evaluation, and Conformal Anomaly Detection},
  year         = {2026},
  publisher    = {Zenodo},
  version      = {v1.0.0},
  url          = {https://github.com/khg7295-dev/omnivibe-core}
}
```

---

## Threats to Validity & Limitations

- **Sampling Bandwidth:** At the default $f_s = 500\text{ Hz}$ (Nyquist $250\text{ Hz}$), fundamental bearing fault frequencies (BPFO/BPFI/BSF/FTF at 1800 RPM) are fully observable, while high-frequency structural resonances ($> 250\text{ Hz}$) require higher-rate DAQ (e.g., $f_s \ge 12\text{ kHz}$, supported via the `fs` parameter).
- **Synthetic Auto-Baseline:** When `VibrationAnalyzer` is invoked without calling `fit_baseline()`, it bootstraps a synthetic healthy baseline for immediate evaluation. Production deployments should always call `analyzer.fit_baseline(site_healthy_waveforms)`.

---

## Author & License

- **Author:** Hyeongi Kim (`khg7295-dev`), Department of Mechanical Engineering, Smart Manufacturing Convergence, National Changwon University
- **License:** MIT License (see [LICENSE](LICENSE))
